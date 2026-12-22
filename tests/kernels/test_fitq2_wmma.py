"""Wave32 FitQ2 kernels against Stage A bytes and FP64 unrotated weights."""

import math

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.fitq2 import LinearFITQ2, forward_fitq2_batch
from exllamav3.modules.quant.fitq2_spec import FITQ2_CODES
from exllamav3.util.backend import gfx_arch


@pytest.fixture(autouse=True)
def rdna4(device, monkeypatch):
    if not torch.version.hip or gfx_arch(device) != "gfx1201":
        pytest.skip("Requires the R9700")
    assert ext.HAS_FITQ2_ROCM_WMMA
    torch.manual_seed(142)
    monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "1")
    monkeypatch.setenv("EXL3_FITQ2_MODE", "int8")


def words(device, shape):
    return torch.randint(-(1 << 31), 1 << 31, shape, dtype=torch.int32, device=device)


def matrix(device, name, n=384, k=512, signs=None, rotate=True, **kwargs):
    code = FITQ2_CODES[name]
    if code.words:
        src = words(device, (k // 16, n // 16, code.words))
    else:
        src = torch.randint(256, (n, k), dtype=torch.uint8, device=device)
    scale = (0.5 + torch.rand(n, device=device)) / math.sqrt(k)
    if not code.words:
        scale /= 74
    if rotate:
        signs = words(device, (k // 32,)) if signs is None else signs
        out = words(device, (n // 32,)).view(torch.uint32)
    else:
        out = None
    rot = 128 if rotate else 1
    return LinearFITQ2(src, scale, signs, out, name, rot_in=rot, rot_out=rot, out_dtype=torch.float32, **kwargs)


def stage_a(a):
    q = a.s_row.new_empty((a.in_features // 16, a.out_features // 16, 256), dtype=torch.uint8)
    ext.fitq2_decode_tiles(a.streams_or_q, q, a.code.code_id)
    return q


def unrotate(w, signs):
    if not signs.numel():
        return w
    h = torch.ones((1, 1), dtype=torch.float64, device=w.device)
    while len(h) < 128:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    shifts = torch.arange(32, device=w.device)
    bits = (signs.view(torch.int32)[:, None] >> shifts) & 1
    return (w.reshape(-1, 128) @ h).view(w.shape) * (1 - 2 * bits.flatten()) / math.sqrt(128)


def reference(a, x):
    n, k = a.out_features, a.in_features
    q = stage_a(a).view(k // 16, n // 16, 16, 16).permute(1, 2, 0, 3).reshape(n, k)
    w = (q.double() - a.code.centre) * a.unit * a.s_row[:, None]
    w = unrotate(unrotate(w, a.sign_in).T, a.out_signs)
    return x.double() @ w


def relative(y, ref):
    return ((y.double() - ref).norm() / ref.double().norm()).item()


@pytest.mark.parametrize("name", FITQ2_CODES)
def test_slice(device, name):
    a = matrix(device, name)
    expected = stage_a(a)
    for start, width in [(0, 24), (3, 5), (23, 1)]:
        out = torch.empty_like(expected[:, :width], memory_format=torch.contiguous_format)
        ext.fitq2_decode_u8_slice(a.streams_or_q, out, a.code.code_id, start * 16)
        assert torch.equal(out, expected[:, start:start + width])


@pytest.mark.parametrize("name", FITQ2_CODES)
@pytest.mark.parametrize("m", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("split", [False, True])
def test_decode(device, monkeypatch, name, m, split):
    monkeypatch.setenv("EXL3_FITQ2_A16_MIN_BITS", "0" if split else "9")
    a = matrix(device, name)
    x = torch.randn(m, a.in_features, device=device)
    err = relative(a(x), reference(a, x))
    print("decode", name, m, split, 20 * math.log10(err))
    assert err < (10 ** (-85 / 20) if split else 0.012)


@pytest.mark.parametrize("m", [2, 3, 7, 17, 33, 48, 49, 63])
def test_fused(device, m):
    x = torch.randn(m, 1024, dtype=torch.half, device=device)
    signs = words(device, (32,))
    group = [matrix(device, name, 128 * (i + 1), 1024, signs)
             for i, name in enumerate(("fq1p25", "fq1p75", "fq2", "fq6"))]
    outputs = forward_fitq2_batch(group, x)
    repeated = forward_fitq2_batch(group, x)
    for a, y, z in zip(group, outputs, repeated):
        assert torch.equal(y, z)
        assert relative(y, reference(a, x)) < (1e-4 if a.code.bits >= 5 else 0.012)


@pytest.mark.parametrize("name", ["fq6", "fq4", "fq3p5", "fq2", "fq1p25", "plain8"])
@pytest.mark.parametrize("m", [256, 2048])
@pytest.mark.parametrize("outliers", [False, True])
def test_prefill(device, monkeypatch, name, m, outliers):
    a = matrix(device, name)
    x = torch.randn(m, a.in_features, device=device)
    hb = None
    if outliers:
        hb = torch.tensor([0, 2], dtype=torch.int32, device=device)
        x.view(m, 4, 128)[:, ::2] *= 32
    monkeypatch.setenv("EXL3_FITQ2_SLICE_BYTES", str(256 * a.in_features))
    err = relative(a(x, hb_idx=hb), reference(a, x))
    print("prefill", name, m, outliers, 20 * math.log10(err))
    assert err < (0.001 if outliers else 0.012)


@pytest.mark.parametrize("m", [1, 16, 64, 512])
@pytest.mark.parametrize("name", ["fq6", "fq3p5", "plain8"])
def test_reference_and_strict(device, monkeypatch, name, m):
    a = matrix(device, name, bias=torch.randn(384, device=device))
    a.out_dtype = torch.half
    x = torch.randn(1, m, a.in_features, dtype=torch.half, device=device)
    monkeypatch.setenv("EXL3_FITQ2_MODE", "auto")
    actual = a(x)
    monkeypatch.setenv("EXL3_FITQ2_MODE", "a16")
    monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "0")
    ref = a(x)
    assert a.dispatch_counts == {"int8": 1, "a16": 1}
    err = relative(actual, ref)
    logp = ref.double().log_softmax(-1)
    logq = actual.double().log_softmax(-1)
    kl = (logp.exp() * (logp - logq)).sum(-1).mean().item()
    print("a16", name, m, 20 * math.log10(err), "projection_kl", kl)
    assert kl < 1e-3
    assert actual.shape == ref.shape == (1, m, 384)
    assert err < (0.002 if m <= 64 and a.code.bits >= 5 else 0.012)


@pytest.mark.parametrize("m", [1, 65, 129])
def test_no_rotation_and_tail(device, m):
    a = matrix(device, "fq6", rotate=False, unit=0.03125)
    x = torch.randn(m, a.in_features, device=device)
    x[0, :128] = 0
    assert relative(a(x), reference(a, x)) < (1e-4 if m == 1 else 0.012)


def test_invalid(device, monkeypatch):
    a = matrix(device, "fq6")
    x = torch.randn(129, 512, device=device)
    monkeypatch.setenv("EXL3_FITQ2_MODE", "a16")
    with pytest.raises(RuntimeError, match="STRICT_INT8"):
        a(x[:1])
    monkeypatch.setenv("EXL3_FITQ2_MODE", "auto")
    with pytest.raises(ValueError, match="share input signs"):
        forward_fitq2_batch([a, matrix(device, "fq2")], x)
    # Identical packed signs in uint32 vs int32 fuse cleanly; half() preserves FP32 s_row; unaligned plain8 copies.
    b = LinearFITQ2(a.streams_or_q, a.s_row.clone(), a.sign_in.view(torch.uint32).clone(), a.out_signs, a.code, out_dtype=a.out_dtype)
    y_a, y_b = forward_fitq2_batch([a, b], x[:2])
    assert torch.equal(y_a, y_b)
    orig_s = b.s_row.clone()
    b.half()
    assert b.s_row.dtype == torch.float32 and torch.equal(b.s_row, orig_s)
    assert torch.equal(b(x[:2]), y_b)
    raw = torch.randint(0, 256, (128 * 128 + 3,), dtype=torch.uint8, device=device)[3:].view(128, 128)
    p8 = LinearFITQ2(raw, torch.ones(128, device=device), a.sign_in[:4], a.out_signs[:4], "plain8")
    assert p8.streams_or_q.data_ptr() % 16 == 0 and p8(x[:2, :128]).shape == (2, 128)
    with pytest.raises(RuntimeError, match="slice"):
        ext.fitq2_decode_u8_slice(a.streams_or_q, stage_a(a), a.code.code_id, 16)
    monkeypatch.setenv("EXL3_FITQ2_SLICE_BYTES", "1")
    with pytest.raises(ValueError, match="budget"):
        a(x)


def test_planes_and_sums(device):
    x = torch.randn(5, 384, device=device)
    x[0] = 0
    hi, lo, q8 = [torch.empty_like(x, dtype=d) for d in (torch.int8, torch.uint8, torch.int8)]
    sx, cb16, cb8 = x.new_empty((3, 5, 3))
    ext.fitq2_rot_quant_decode(x, x.new_empty(0), hi, lo, q8, sx, cb16, cb8)
    q16 = (hi.int() * 256 + lo).view(5, 3, 128)
    assert torch.equal((q16 + 128) >> 8, q8.view_as(q16))
    assert torch.equal(cb16, sx * q16.sum(-1))
    assert torch.equal(cb8, sx * 256 * q8.view_as(q16).sum(-1))
    assert torch.all((q16 * sx[..., None] - x.view_as(q16)).abs() <= 0.51 * sx[..., None])


def test_default_slab_bound(device, monkeypatch):
    monkeypatch.delenv("EXL3_FITQ2_SLICE_BYTES", raising=False)
    a = matrix(device, "fq6", 5120, 6656)
    x = torch.randn(65, a.in_features, device=device)
    calls = []
    decode = ext.fitq2_decode_u8_slice

    def track(src, slab, marker, start):
        calls.append((start, slab.numel()))
        return decode(src, slab, marker, start)

    monkeypatch.setattr(ext, "fitq2_decode_u8_slice", track)
    y = a(x)
    assert len(calls) == 2 and max(size for _, size in calls) <= 32 << 20
    assert sum(size for _, size in calls) == a.out_features * a.in_features
    calls.clear()
    monkeypatch.setenv("EXL3_FITQ2_SLICE_BYTES", str(64 << 20))
    assert torch.equal(y, a(x))
    assert max(size for _, size in calls) <= 32 << 20
    monkeypatch.setenv("EXL3_FITQ2_SLICE_BYTES", str(1024 * a.in_features))
    assert torch.equal(y, a(x))


@pytest.mark.parametrize("m", [1, 4, 33, 64])
def test_shared_inputs_across_many_blocks(device, m):
    # More output blocks than groups, including group boundaries inside blocks.
    a = matrix(device, "fq6", 38400, 384)
    x = torch.randn(m, a.in_features, device=device)
    y = a(x)
    assert torch.equal(y, a(x))
    assert relative(y, reference(a, x)) < 1e-4


def test_high_plane_layout(device):
    x = torch.randn(67, 512, device=device)
    x[:, 128:256] *= 32
    hb = torch.tensor([1], dtype=torch.int32, device=device)
    low = x.new_empty((5, 32, 256), dtype=torch.int8)
    high = torch.empty_like(low)
    sx, cs = x.new_empty((2, len(x)))
    ext.fitq2_rot_quant_tile_i8(x, x.new_empty(0), low, sx, cs, high, hb)

    def untile(t):
        return t.view(5, 32, 16, 16).transpose(1, 2).reshape(80, 512).int()

    h = untile(high)
    q = untile(low) + h * 128
    assert not h[:, :128].any() and not h[:, 256:].any()
    assert not q[len(x):].any()
    assert torch.equal(cs, q[:len(x)].sum(-1))
    assert torch.all((q[:len(x)] * sx[:, None] - x).abs() <= 0.51 * sx[:, None])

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


def test_gemv_plan_parity(device):
    k = 512
    shared = words(device, (k // 32,))
    mats = [
        matrix(device, "fq6", 384, k, shared),
        matrix(device, "fq4p5", 256, k, shared),
        matrix(device, "fq3p5", 512, k, shared),
    ]
    dtypes = [torch.half, torch.float32, torch.half]
    x = torch.randn(4, k, device=device, dtype=torch.half)
    # Run via forward_fitq2_batch (uses Fitq2GemvPlan) and compare against explicit fitq2_gemv_wmma.
    plan_outs = forward_fitq2_batch(mats, x, out_dtypes=dtypes)
    hi, lo, q8 = [torch.empty_like(x, dtype=d) for d in (torch.int8, torch.uint8, torch.int8)]
    sx, cb16, cb8 = x.new_empty((3, 4, k // 128), dtype=torch.float32)
    ext.fitq2_rot_quant_decode(x, shared, hi, lo, q8, sx, cb16, cb8)
    direct_outs = [x.new_empty((4, m.out_features), dtype=dt) for m, dt in zip(mats, dtypes)]
    ext.fitq2_gemv_wmma(
        [m.streams_or_q for m in mats], [m.s_row for m in mats], [m.out_signs for m in mats],
        [m.code.code_id for m in mats], [m.unit for m in mats], hi, lo, q8, sx, cb16, cb8, direct_outs,
        [m.code.bits >= 5.0 for m in mats], None, None,
    )
    for py_o, dir_o in zip(plan_outs, direct_outs):
        assert torch.equal(py_o, dir_o)


def _build_tbl(linears, k, n, thresh=5.0):
    return ext.fitq2_build_expert_table(
        [m.streams_or_q for m in linears], [m.s_row for m in linears], [m.out_signs for m in linears],
        [m.code.code_id for m in linears], [m.unit for m in linears], [m.code.bits >= thresh for m in linears],
        k, n,
    )


def _act_ref(g, u, act_type):
    if act_type == 0:
        return torch.nn.functional.silu(g.float()) * u.float()
    if act_type == 1:
        return torch.nn.functional.gelu(g.float(), approximate="tanh") * u.float()
    return torch.square(torch.relu(g.float())) * u.float()


@pytest.mark.parametrize("bsz,act_type,gated", [(1, 0, True), (4, 1, True), (16, 2, True), (3, 0, False)])
def test_moe_decode_parity(device, bsz, act_type, gated):
    e_cnt, top_k, k_in, interm = 8, 4, 512, 256
    sgn_gu = words(device, (k_in // 32,))
    sgn_dn = words(device, (interm // 32,))
    gates = [matrix(device, "fq3p5", interm, k_in, sgn_gu) for _ in range(e_cnt)] if gated else []
    ups = [matrix(device, "fq3p5", interm, k_in, sgn_gu) for _ in range(e_cnt)]
    downs = [matrix(device, "fq4p5", k_in, interm, sgn_dn) for _ in range(e_cnt)]
    g_tbl = _build_tbl(gates, k_in, interm, 4.0) if gated else None
    u_tbl = _build_tbl(ups, k_in, interm, 4.0)
    d_tbl = _build_tbl(downs, interm, k_in, 4.0)

    x = torch.randn(bsz, k_in, device=device, dtype=torch.half)
    sel = torch.stack([torch.randperm(e_cnt, device=device)[:top_k] for _ in range(bsz)]).long()
    rw = torch.softmax(torch.randn(bsz, top_k, device=device), dim=-1).half()
    out = torch.empty((bsz, k_in), dtype=torch.float32, device=device)
    ext.fitq2_moe_decode(x, sel, rw, g_tbl, u_tbl, d_tbl, sgn_gu, sgn_dn, out,
                         e_cnt, k_in, interm, k_in, act_type, 0.0)

    ref = torch.zeros((bsz, k_in), dtype=torch.float64, device=device)
    for b in range(bsz):
        xb = x[b:b + 1]
        for j in range(top_k):
            e = int(sel[b, j].item())
            u = reference(ups[e], xb)
            if gated:
                g = reference(gates[e], xb)
                a = _act_ref(g, u, act_type).half()
            else:
                a = torch.nn.functional.silu(u.float()).half()
            d = reference(downs[e], a)
            ref[b] += d[0] * rw[b, j].double()
    assert relative(out, ref) < 1.5e-2


def test_moe_prefill_parity(device):
    e_cnt, top_k, m, k_in, interm = 6, 3, 129, 512, 256
    sgn_gu = words(device, (k_in // 32,))
    sgn_dn = words(device, (interm // 32,))
    gates = [matrix(device, "fq3p5", interm, k_in, sgn_gu) for _ in range(e_cnt)]
    ups = [matrix(device, "fq3p5", interm, k_in, sgn_gu) for _ in range(e_cnt)]
    downs = [matrix(device, "fq4p5", k_in, interm, sgn_dn) for _ in range(e_cnt)]
    g_tbl = _build_tbl(gates, k_in, interm, 4.0)
    u_tbl = _build_tbl(ups, k_in, interm, 4.0)
    d_tbl = _build_tbl(downs, interm, k_in, 4.0)

    x = torch.randn(m, k_in, device=device, dtype=torch.half)
    # Bias routing toward expert 0 so it exceeds 64 rows (multi-tile) and leave expert 5 empty.
    sel = torch.randint(0, e_cnt - 1, (m, top_k), device=device, dtype=torch.long)
    sel[:, 0] = 0
    rw = torch.softmax(torch.randn(m, top_k, device=device), dim=-1).half()

    tok_flat = torch.arange(m, device=device, dtype=torch.long).repeat_interleave(top_k)
    exp_sorted, order = sel.reshape(-1).sort()
    tok_sorted = tok_flat[order]
    w_sorted = rw.reshape(-1)[order]
    inv_order = torch.empty_like(order).scatter_(0, order, torch.arange(m * top_k, device=device))
    bounds = torch.searchsorted(exp_sorted, torch.arange(e_cnt + 1, device=device, dtype=exp_sorted.dtype))

    out = torch.empty((m, k_in), dtype=torch.float32, device=device)
    ext.fitq2_moe_prefill(x, tok_sorted, w_sorted, inv_order, bounds,
                          g_tbl, u_tbl, d_tbl, sgn_gu, sgn_dn, out,
                          e_cnt, top_k, k_in, interm, k_in, 0, 0.0)

    ref = torch.zeros((m, k_in), dtype=torch.float64, device=device)
    for e in range(e_cnt):
        mask = sel == e
        if not mask.any():
            continue
        rows, picks = mask.nonzero(as_tuple=True)
        xe = x[rows]
        a = _act_ref(reference(gates[e], xe), reference(ups[e], xe), 0).half()
        d = reference(downs[e], a) * rw[rows, picks].double().unsqueeze(1)
        ref.index_add_(0, rows, d)
    assert relative(out, ref) < 1.5e-2


@pytest.mark.parametrize("use_gate", [False, True])
def test_shared_mlp_decode_parity(device, use_gate):
    bsz, k_in, interm = 4, 512, 256
    sgn_gu = words(device, (k_in // 32,))
    sgn_dn = words(device, (interm // 32,))
    g = matrix(device, "fq6", interm, k_in, sgn_gu)
    u = matrix(device, "fq6", interm, k_in, sgn_gu)
    d = matrix(device, "fq6", k_in, interm, sgn_dn)
    g_tbl = _build_tbl([g], k_in, interm, 5.0)
    u_tbl = _build_tbl([u], k_in, interm, 5.0)
    d_tbl = _build_tbl([d], interm, k_in, 5.0)

    x = torch.randn(bsz, k_in, device=device, dtype=torch.half)
    base = torch.randn(bsz, k_in, device=device, dtype=torch.float32)
    out = base.clone()
    gate_w = (torch.randn(k_in, 1, device=device, dtype=torch.half) / math.sqrt(k_in)) if use_gate else None
    ext.fitq2_shared_mlp_decode(x, g_tbl, u_tbl, d_tbl, sgn_gu, sgn_dn, gate_w, out,
                                k_in, interm, k_in, 0, 0.0)

    a = _act_ref(reference(g, x), reference(u, x), 0).half()
    y_ref = reference(d, a)
    if use_gate:
        scale = torch.sigmoid((x.float() @ gate_w.float())).double()
        y_ref = y_ref * scale
    ref = base.double() + y_ref
    assert relative(out, ref) < 1.5e-3


@pytest.mark.parametrize("bsz,use_gate", [(1, True), (4, True), (2, False)])
def test_moe_decode_fused_shared_parity(device, bsz, use_gate):
    e_cnt, top_k, k_in, interm = 8, 4, 512, 256
    sgn_gu = words(device, (k_in // 32,))
    sgn_dn = words(device, (interm // 32,))
    sgn_sh_gu = words(device, (k_in // 32,))
    sgn_sh_dn = words(device, (interm // 32,))
    gates = [matrix(device, "fq3p5", interm, k_in, sgn_gu) for _ in range(e_cnt)]
    ups = [matrix(device, "fq3p5", interm, k_in, sgn_gu) for _ in range(e_cnt)]
    downs = [matrix(device, "fq4p5", k_in, interm, sgn_dn) for _ in range(e_cnt)]
    sh_g = matrix(device, "fq6", interm, k_in, sgn_sh_gu)
    sh_u = matrix(device, "fq6", interm, k_in, sgn_sh_gu)
    sh_d = matrix(device, "fq6", k_in, interm, sgn_sh_dn)

    g_tbl = _build_tbl(gates, k_in, interm, 4.0)
    u_tbl = _build_tbl(ups, k_in, interm, 4.0)
    d_tbl = _build_tbl(downs, interm, k_in, 4.0)
    sh_g_tbl = _build_tbl([sh_g], k_in, interm, 5.0)
    sh_u_tbl = _build_tbl([sh_u], k_in, interm, 5.0)
    sh_d_tbl = _build_tbl([sh_d], interm, k_in, 5.0)

    x = torch.randn(bsz, k_in, device=device, dtype=torch.half)
    sel = torch.stack([torch.randperm(e_cnt, device=device)[:top_k] for _ in range(bsz)]).long()
    rw = torch.softmax(torch.randn(bsz, top_k, device=device), dim=-1).half()
    gate_w = (torch.randn(k_in, 1, device=device, dtype=torch.half) / math.sqrt(k_in)) if use_gate else None
    out = torch.empty((bsz, k_in), dtype=torch.float32, device=device)
    ext.fitq2_moe_decode(
        x, sel, rw, g_tbl, u_tbl, d_tbl, sgn_gu, sgn_dn, out,
        e_cnt, k_in, interm, k_in, 0, 0.0,
        sh_g_tbl, sh_u_tbl, sh_d_tbl, sgn_sh_gu, sgn_sh_dn, gate_w,
    )

    ref = torch.zeros((bsz, k_in), dtype=torch.float64, device=device)
    for b in range(bsz):
        xb = x[b:b + 1]
        for j in range(top_k):
            e = int(sel[b, j].item())
            a = _act_ref(reference(gates[e], xb), reference(ups[e], xb), 0).half()
            ref[b] += reference(downs[e], a)[0] * rw[b, j].double()
        sa = _act_ref(reference(sh_g, xb), reference(sh_u, xb), 0).half()
        sd = reference(sh_d, sa)[0]
        if use_gate:
            sd = sd * torch.sigmoid((xb.float() @ gate_w.float())).double()[0, 0]
        ref[b] += sd
    assert relative(out, ref) < 1.5e-2


def test_reconstruct_columns_parity(device):
    a = matrix(device, "fq6", 512, 384)
    cols = torch.tensor([0, 7, 127, 128, 255, 384, 511, 13], dtype=torch.long, device=device)
    w_cols = torch.empty((a.in_features, len(cols)), dtype=torch.half, device=device)
    a.reconstruct_columns(cols, w_cols)
    x = torch.randn(4, a.in_features, device=device, dtype=torch.half)
    y_ref = reference(a, x)[:, cols]
    y_sub = x.float() @ w_cols.float()
    assert relative(y_sub, y_ref) < 2e-3


@pytest.mark.parametrize("R", [2, 4, 8, 12, 16])
@pytest.mark.parametrize("fold,use_post", [(False, True), (True, True), (False, False)])
def test_gr_mix_rocm_wmma_parity(device, R, fold, use_post):
    H, D, LR = 4, 512, 64
    M = LR + (H if use_post else 0)
    streams = torch.randn(R, H, D, device=device, dtype=torch.float32) * 0.5
    w_raw = torch.randn(H * D, device=device, dtype=torch.half) * 0.1
    w_h = (w_raw.float() + 1.0).half().contiguous()
    fn = (torch.randn(M, H * D, device=device, dtype=torch.half) / math.sqrt(H * D)).contiguous()
    up = (torch.randn(H * D, LR, device=device, dtype=torch.half) / math.sqrt(LR)).contiguous()
    upx = up.view(H, D // 4, 4, LR).permute(0, 1, 3, 2).contiguous()
    eps = 1e-6

    s_ref = streams.clone()
    y_prev = (torch.randn(R, D, device=device, dtype=torch.half) * 0.3) if fold else None
    post_prev = (torch.rand(R, H, device=device, dtype=torch.float32) * 2.0) if fold else None
    if fold:
        s_ref = s_ref + post_prev.unsqueeze(-1) * y_prev.float().unsqueeze(-2)

    normed = s_ref * torch.rsqrt(s_ref.pow(2).mean(-1, keepdim=True) + eps) * w_h.float().view(H, D)
    flat = normed.flatten(-2)
    t = torch.nn.functional.silu((flat @ fn[:LR].float().T) / H)
    g = t @ up.float().T
    mixed_ref = (torch.sigmoid(g).view(R, H, D) * normed).mean(dim=-2)
    post_ref = (2.0 * torch.sigmoid((flat @ fn[LR:].float().T) / H)) if use_post else None

    s_test = streams.clone()
    dots = torch.empty((R, M + 1, H), dtype=torch.float32, device=device)
    post_out = torch.empty((R, H), dtype=torch.float32, device=device) if use_post else None
    mixed_out = torch.empty((R, D), dtype=torch.half, device=device)
    ext.gr_mix(s_test, None, fn, upx, w_h, eps, dots, post_out, mixed_out, y_prev, post_prev)

    assert relative(mixed_out, mixed_ref.double()) < 5e-3
    if use_post:
        assert relative(post_out, post_ref.double()) < 5e-3
    if fold:
        assert relative(s_test, s_ref.double()) < 1e-5


@pytest.mark.parametrize("m", [1, 4, 8, 16])
@pytest.mark.parametrize("k,n", [(2048, 2048), (6144, 2048), (2048, 6144)])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.half])
def test_hgemm_skinny_wmma_parity(device, m, k, n, out_dtype):
    a = torch.randn(m, k, device=device, dtype=torch.half) * 0.25
    b = (torch.randn(k, n, device=device, dtype=torch.half) / math.sqrt(k))
    c = torch.empty((m, n), device=device, dtype=out_dtype)
    ext.hgemm(a, b, c)
    ref = a.double() @ b.double()
    assert relative(c, ref) < (2e-3 if out_dtype == torch.half else 1e-3)


def test_gdn_zero_copy_verify_parity(device):
    bsz, seqlen, dim, ksz = 1, 8, 512, 4
    nv = 32
    # 1. Strided b/a slice parity in gated_delta_net_fused_op_2
    ba = torch.randn(bsz, seqlen, 2 * nv, device=device, dtype=torch.float32)
    dt_bias = torch.randn(nv, device=device, dtype=torch.bfloat16)
    a_log = torch.randn(nv, device=device, dtype=torch.float32) * 0.2
    beta_c = torch.empty((bsz, seqlen, nv), device=device, dtype=torch.bfloat16)
    g_c = torch.empty((bsz, seqlen, nv), device=device, dtype=torch.float32)
    beta_s = torch.empty_like(beta_c)
    g_s = torch.empty_like(g_c)
    ext.gated_delta_net_fused_op_2(ba[:, :, :nv].contiguous(), ba[:, :, nv:].contiguous(), dt_bias, a_log, beta_c, g_c, 1.0)
    ext.gated_delta_net_fused_op_2(ba[:, :, :nv], ba[:, :, nv:], dt_bias, a_log, beta_s, g_s, 1.0)
    assert torch.equal(beta_c, beta_s)
    assert torch.equal(g_c, g_s)

    # 2. Token-major FP16 input into cuda_causal_conv1d_update vs channel-major BF16
    qkv_h = torch.randn(bsz, seqlen, dim, device=device, dtype=torch.half)
    qkv_cm = qkv_h.transpose(1, 2).to(torch.bfloat16).contiguous()
    w = torch.randn(dim, ksz, device=device, dtype=torch.bfloat16) * 0.25
    st0 = torch.randn(2, dim, ksz + 16, device=device, dtype=torch.bfloat16)
    slots = torch.tensor([1], device=device, dtype=torch.int32)
    st_cm, st_tm = st0.clone(), st0.clone()
    out_cm = torch.empty((bsz, seqlen, dim), device=device, dtype=torch.bfloat16)
    out_tm = torch.empty_like(out_cm)
    ext.cuda_causal_conv1d_update(qkv_cm, st_cm, slots, w, None, out_cm, True, True, False, None, False)
    ext.cuda_causal_conv1d_update(qkv_h, st_tm, slots, w, None, out_tm, True, True, False, None, True)
    assert relative(out_tm.float(), out_cm.float().double()) < 1e-2
    assert relative(st_tm[1].float(), st_cm[1].float().double()) < 1e-2


def test_ple_decode_save_history_parity(device):
    H, D, S, ple_dim, ksz, dil = 4, 256, 8, 256, 4, 3
    win = (ksz - 1) * dil
    state_cols = win + 16
    hc = H * D
    streams0 = torch.randn(1, S, H, D, device=device, dtype=torch.float32) * 0.5
    emb = torch.randn(1, S, ple_dim, device=device, dtype=torch.half) * 0.25
    key_w = torch.randn(ple_dim, hc, device=device, dtype=torch.half) / math.sqrt(ple_dim)
    val_w = torch.randn(ple_dim, D, device=device, dtype=torch.half) / math.sqrt(ple_dim)
    nk_w = torch.randn(hc, device=device, dtype=torch.half) * 0.1
    nq_w = torch.randn(hc, device=device, dtype=torch.half) * 0.1
    nc_w = torch.randn(hc, device=device, dtype=torch.half) * 0.1
    conv_w = torch.randn(hc, 1, ksz, device=device, dtype=torch.half) * 0.2
    cs0 = torch.randn(hc, state_cols, device=device, dtype=torch.half) * 0.2

    # Reference: sequential no-history step-by-step vs save_history=True single pass
    s_ref = streams0.clone()
    cs_ref = cs0.clone()
    key_buf = torch.empty((S, hc), device=device, dtype=torch.half)
    val_buf = torch.empty((S, D), device=device, dtype=torch.half)
    ext.ple_forward_streams_decode(
        s_ref, emb, key_w, val_w, nk_w, nq_w, nc_w, conv_w, cs_ref,
        key_buf, val_buf, 1e-6, 1.0, 1.0 / math.sqrt(D), dil, 1.0, False,
    )

    s_hist = streams0.clone()
    cs_hist = cs0.clone()
    ext.ple_forward_streams_decode(
        s_hist, emb, key_w, val_w, nk_w, nq_w, nc_w, conv_w, cs_hist,
        key_buf, val_buf, 1e-6, 1.0, 1.0 / math.sqrt(D), dil, 1.0, True,
    )

    assert relative(s_hist, s_ref.double()) < 1e-4
    # Rewind 0 tokens: trailing win columns of cs_hist must match cs_ref[:, :win]
    assert torch.equal(cs_hist[:, -win:], cs_ref[:, :win])
    # Rewind S tokens: prefix before the S new tokens must match original cs0[:, :win]
    assert torch.equal(cs_hist[:, state_cols - S - win:state_cols - S], cs0[:, :win])

"""Independent scalar FITQ 2.0-dev oracle and GPTQModel decoder vectors."""

import base64
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader.fitq2_manifest import load_fitq2_manifest, weights_sha256
from exllamav3.modules.quant.fitq2_spec import (
    FITQ2_CODES, decode_tiles_cpu, pack_signs, reconstruct_rotated_cpu,
    reconstruct_unrotated_cpu, resolve_fitq2_code, unpack_signs, validate_s_row,
)

# Independent parameters: marker, values/step, bits/step, window, value function,
# fine width, coarse multiplier, fine multiplier, twice centre, binary32 unit.
ORACLE = {
    "fq0p5":  (20050, 16, 8, 32, "lin", 0, 1, 0, 3, 0x3F40BFF2),
    "fq0p75": (20075, 16, 12, 32, "tern", 0, 1, 0, 2, 0x3FA43882),
    "fq1":    (20100, 8, 8, 32, "u4", 0, 1, 0, 15, 0x3E56958A),
    "fq1p25": (20125, 8, 10, 32, "q2", 0, 1, 0, 30, 0x3E18AD25),
    "fq1p5":  (20150, 8, 12, 32, "q2", 0, 1, 0, 30, 0x3E19EED5),
    "fq1p75": (20175, 4, 7, 32, "q2", 0, 1, 0, 30, 0x3E24ED9B),
    "fq2":    (2020, 4, 8, 32, "q3", 0, 1, 0, 45, 0x3E004030),
    "fq2p5":  (10325, 4, 10, 32, "q3", 0, 1, 0, 45, 0x3E05617A),
    "fq3":    (2030, 4, 8, 32, "q2", 1, 1, 8, 38, 0x3E18A01C),
    "fq3p5":  (10235, 4, 6, 24, "q2", 2, 1, 4, 42, 0x3E14F4B8),
    "fq4":    (4, 4, 8, 32, "q3", 2, 1, 4, 57, 0x3DF62ACF),
    "fq4p5":  (10345, 4, 10, 32, "q3", 2, 1, 4, 57, 0x3DFCE181),
    "fq5":    (1035, 4, 8, 32, "q3", 3, 4, 7, 229, 0x3D073D59),
    "fq5p5":  (10355, 4, 6, 24, "q3", 4, 3, 4, 195, 0x3D1DDC2B),
    "fq6":    (1046, 4, 8, 32, "q4", 4, 3, 4, 240, 0x3D116618),
    "plain8": (8, 0, 0, 0, "raw", 0, 1, 0, 256, 0x3F800000),
}


def _scalar_tile(words, code):
    _, v, step, width, mode, f, sc, delta, _, _ = ORACLE[code]
    size = 256 // v * step
    ring = "".join(f"{w:032b}" for w in words[:size // 32])
    result = []
    for t in range(256 // v):
        x = 0
        for bit in range((t + 1) * step - width, (t + 1) * step):
            x = x * 2 + int(ring[bit % size])
        a = x * (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)[t % 4]
        b = x * (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)[t % 4]
        for j in range(v):
            lane, group = j % 4, j // 4
            u, w = (a >> (8 * lane)) & 255, (b >> (8 * lane)) & 255
            if v == 16:
                pair = (u >> (2 * group)) & 3
                coarse = pair if mode == "lin" else pair.bit_count()
            elif mode == "u4":
                coarse = (u >> (4 * group)) & 15
            else:
                z = w if group else u
                coarse = z % 16 + z // 16
                if mode in ("q3", "q4"):
                    coarse += w % 16
                if mode == "q4":
                    coarse += w // 16
            fine = 0
            for i in range(f):
                if f == 3:
                    # Bit numbers within each lane's three concatenated bytes.
                    pos = 24 * (t // 8) + ((0, 1, 2), (3, 4, 5), (8, 9, 10), (11, 12, 13),
                                          (16, 17, 18), (19, 20, 21), (6, 7, 14), (15, 22, 23))[t % 8][i]
                else:
                    pos = f * t + i
                word = int(words[size // 32 + pos // 8])
                fine += ((word >> (8 * lane + pos % 8)) & 1) << i
            result.append(sc * coarse + delta * fine)
    return result


def _oracle(x, s, code, override=0.0):
    *_, twice_centre, unit_bits = ORACLE[code]
    unit = np.float32(override or struct.unpack(">f", struct.pack(">I", unit_bits))[0])
    tk, tn = (x.shape[1] // 16, x.shape[0] // 16) if code == "plain8" else x.shape[:2]
    q = np.empty((tk, tn, 256), dtype=np.uint8)
    rot = np.empty((tn * 16, tk * 16), dtype=np.float32)
    for i, j in np.ndindex(tk, tn):
        if code == "plain8":
            q[i, j] = x[j*16:j*16+16, i*16:i*16+16].ravel()
        else:
            q[i, j] = _scalar_tile(x[i, j].view("<u4"), code)
        for p, value in enumerate(q[i, j]):
            n, k = j * 16 + p // 16, i * 16 + p % 16
            centered = np.float32(int(value) - twice_centre / 2)
            rot[n, k] = np.float32(np.float32(centered * unit) * np.float32(s[n]))
    return q, rot


@pytest.fixture(params=[pytest.param("cpu", marks=pytest.mark.nogpu), "gpu"])
def backend(request, device):
    return torch.device("cpu") if request.param == "cpu" else device


def _check(backend, x, s, code, q, rot, override=0.0):
    marker = ORACLE[code][0]
    tx, ts = torch.from_numpy(x.copy()), torch.from_numpy(s.copy())
    expected = torch.from_numpy(rot.copy())
    assert torch.equal(decode_tiles_cpu(tx, code), torch.from_numpy(q.copy()))
    ref = reconstruct_rotated_cpu(tx, ts, marker, unit_override=override)
    assert torch.equal(ref.view(torch.int32), expected.view(torch.int32))
    tx, ts = tx.to(backend), ts.to(backend)
    out = torch.empty(q.shape, dtype=torch.uint8, device=backend)
    ext.fitq2_decode_tiles(tx, out, marker)
    assert torch.equal(out.cpu(), torch.from_numpy(q.copy()))
    for func, dtype, bits in ((ext.fitq2_reconstruct_rotated, torch.float32, torch.int32),
                              (ext.fitq2_reconstruct_rotated_fp16, torch.float16, torch.int16)):
        out = torch.empty(rot.shape, dtype=dtype, device=backend)
        if override:
            func(tx, ts, out, marker, unit_override=override)
        else:
            func(tx, ts, out, marker)
        want = expected if dtype == torch.float32 else torch.from_numpy(rot.astype(np.float16))
        assert torch.equal(out.cpu().view(bits), want.view(bits))


@pytest.mark.parametrize("code", ORACLE)
def test_scalar_oracle(backend, code):
    marker, v, step, _, _, f, *_ = ORACLE[code]
    assert resolve_fitq2_code(marker) is FITQ2_CODES[code]
    rng = np.random.default_rng(marker)
    if v:
        x = rng.integers(2**32, size=(2, 3, 8 * step // v + 8 * f), dtype=np.uint32)
        x[0, 0], x[0, 1] = 0, 0xffffffff
        views = (x, x.view(np.int32), x.view(np.int16))
    else:
        x = rng.integers(256, size=(48, 32), dtype=np.uint8)
        x[0] = 128
        views = (x,)
    scales = rng.uniform(.002, 2, 48).astype(np.float32)
    scales[16:19] = np.finfo(np.float32).tiny
    q, rot = _oracle(x, scales, code)
    for view in views:
        _check(backend, view, scales, code, q, rot)
    legacy = scales.astype(np.float16)
    legacy[16:19] = 2**-24
    override = 0.073291 if v else 0.0
    _check(backend, views[-1], legacy, code, *_oracle(x, legacy, code, override), override)


GOLDENS = Path(os.environ.get("FITQ2_GOLDEN_DIR", "/home/jrmint/.local/src/fitq2-refs/GPTQModel/tests/data/fitq"))
GOLDEN_NAMES = ("fq2", "fq3", "q2k3p5", "q3k2p5", "q3k4p5", "q3k5", "q3k5p5", "q4k6", "combined")


def _bytes(record, key, dtype):
    return np.frombuffer(base64.b64decode(record[key + "_b64"], validate=True), dtype=dtype)


@pytest.mark.skipif(not GOLDENS.is_dir(), reason="Set FITQ2_GOLDEN_DIR to GPTQModel/tests/data/fitq")
@pytest.mark.parametrize("name", GOLDEN_NAMES)
def test_golden(backend, name):
    filename = "mc_fitq_golden.json" if name == "combined" else f"mc_fitq_{name}_golden.json"
    data = json.loads((GOLDENS / filename).read_bytes())
    d = data["decode"]
    if name != "combined":
        code = resolve_fitq2_code(data["marker"])
        assert (code.internal_name, code.centre, code.unit_bits) == (
            data["code"], data["centre"], int(data["unit_f32_hex"], 16))
        x = _bytes(d, "trellis_i16", "<i2").reshape(d["shape"])
        tk, tn = x.shape[:2]
        q = _bytes(d, "q_u8", "u1").reshape(tk, tn, 256)
        s = _bytes(d, "srow_f32", "<f4")
        # GPTQModel's EXL3 writer records [K,N], FITQ stores [N,K].
        rot = _bytes(d, "rotated_f32", "<f4").reshape(tk * 16, tn * 16).T
        _check(backend, x, s, code.name, q, rot)
        return

    # The combined file stores just q for fq4 and centered integers for plain8.
    x = _bytes(d["fitq_t4"], "tile_int16", "<i2").reshape(1, 1, 64)
    s = np.ones(16, dtype=np.float32)
    q = _bytes(d["fitq_t4"], "q_u8", "u1").reshape(1, 1, 256)
    _check(backend, x, s, "fq4", q, _oracle(x, s, "fq4")[1])
    u = _bytes(d["fitq_plain8"], "q_u8", "u1").reshape(16, 16)
    centered = _bytes(d["fitq_plain8"], "q_i16", "<i2").reshape(16, 16)
    _check(backend, u, s, "plain8", u.reshape(1, 1, 256), centered.astype(np.float32))
    for section, method in (("plain8", "round"), ("plain8", "ldlq"), ("plain8_tiny", "ldlq")):
        row = data[section]
        u = _bytes(row, method + "_u8", "u1").reshape(data["plain8"]["shape"])
        s = _bytes(row, method + "_s_f32", "<f4")
        rot = _bytes(row, method + "_q_f32", "<f4").reshape(u.shape)
        _check(backend, u, s, "plain8", _oracle(u, s, "plain8")[0], rot)


def test_tiny_products(backend):
    # The project's device flags enable flush-to-zero. Exercise a subnormal
    # final weight, and a subnormal intermediate scaled back into normal range.
    rng = np.random.default_rng(404)
    x = rng.integers(2**32, size=(1, 1, 32), dtype=np.uint32)
    for unit, scale in ((0.125, 2**-126), (2**-132, 2**30)):
        s = np.full(16, scale, dtype=np.float32)
        _check(backend, x, s, "fq4", *_oracle(x, s, "fq4", unit), unit)
    u = np.arange(256, dtype=np.uint8).reshape(16, 16)
    s = np.full(16, 2**-126, dtype=np.float32)
    _check(backend, u, s, "plain8", *_oracle(u, s, "plain8"))


def test_invalid_native_inputs(backend):
    x = torch.zeros((2, 1, 16), device=backend, dtype=torch.int32)
    q = torch.empty((2, 1, 256), device=backend, dtype=torch.uint8)
    s = torch.ones(16, device=backend)
    out = torch.empty((16, 32), device=backend)
    for streams, dst, marker in ((x, q, 123), (x, q, 4), (x, q[0], 2020), (x.float(), q, 2020),
                                 (x, q.float(), 2020), (q.reshape(16, 32)[:, :-1].contiguous(), q, 8)):
        with pytest.raises(RuntimeError):
            ext.fitq2_decode_tiles(streams, dst, marker)
    for scale, dst in ((s[:-1], out), (s.double(), out), (s, out.half()), (s, out.T), (s, out[:-1])):
        with pytest.raises(RuntimeError):
            ext.fitq2_reconstruct_rotated(x, scale, dst, 2020)
    with pytest.raises(RuntimeError):
        ext.fitq2_reconstruct_rotated(x, s, out, 2020, float("nan"))
    with pytest.raises(RuntimeError):
        ext.fitq2_reconstruct_rotated(q.reshape(16, 32), s, out, 8, 0.5)
    with pytest.raises(ValueError):
        reconstruct_rotated_cpu(np.zeros((16, 32), dtype=np.uint8), np.ones(16, dtype=np.float32), "plain8", unit_override=0.5)


@pytest.mark.nogpu
def test_signs_and_scales():
    signs = np.ones(35)
    signs[[1, 31, 32]] = -1
    packed = pack_signs(signs)
    assert packed.tolist() == [0x80000002, 1]
    np.testing.assert_array_equal(unpack_signs(packed.view(np.int32), 35), signs)
    packed[-1] |= 8
    with pytest.raises(ValueError):
        unpack_signs(packed, 35)
    with pytest.raises(ValueError):
        pack_signs(np.zeros(16))
    for value in (0, -1, 2**-127, np.nan, np.inf):
        with pytest.raises(ValueError):
            validate_s_row(np.array([value], np.float32), 1)
    tiny = np.array([2**-24], np.float16)
    with pytest.raises(ValueError):
        validate_s_row(tiny, 1)
    assert validate_s_row(tiny, 1, allow_fp16=True)[0] == 2**-24


@pytest.mark.nogpu
@pytest.mark.parametrize("block", (128, 256))
def test_unrotation(block):
    rng = np.random.default_rng(block)
    n, k = block, 2 * block
    x = rng.integers(256, size=(n, k), dtype=np.uint8)
    s = rng.uniform(.001, 1, n).astype(np.float32)
    si, so = rng.choice([-1, 1], k), rng.choice([-1, 1], n)
    got = reconstruct_unrotated_cpu(x, s, "plain8", sign_in=pack_signs(si), out_signs=pack_signs(so),
                                    rot_in=block, rot_out=block)
    # Recursively construct the Sylvester transform. A dense BLAS product
    # changes the summation order at binary32 rounding boundaries.
    def sylvester(a):
        if a.shape[-1] == 1:
            return a
        left, right = map(sylvester, np.split(a, 2, axis=-1))
        return np.concatenate((left + right, left - right), axis=-1)

    rot = ((x.astype(np.float32) - 128) * s[:, None]).astype(np.float64)
    rows = sylvester(rot.reshape(n, 2, block)).reshape(n, k) / np.sqrt(block) * si
    want = sylvester(rows.T).T / np.sqrt(block) * so[:, None]
    np.testing.assert_array_equal(got.view(np.int32), want.astype(np.float32).view(np.int32))
    with pytest.raises(ValueError):
        reconstruct_unrotated_cpu(x, s, "plain8", rot_in=64, sign_in=pack_signs(si), rot_out=1)


def _records(width):
    return {
        "L0.in.q": dict(kind="signs", layer=0, role="signs", shape=[width], n=width,
                         block=width, shard=0, parts={"bits": "L0.in.q.signs"}),
        "model.layers.0.self_attn.q_proj.weight": dict(
            kind="packed", layer=0, role="attn", shape=[width, width], code="fq0p5",
            effort="1x", unit=0.7529288530349731, rot_in=width, rot_out=1, sign_in="L0.in.q",
            tile_order="input_major", shard=0, parts={"streams": "s0", "s_row": "r0"}),
    }


@pytest.mark.nogpu
def test_normative_hash():
    # The FORMAT_2_DEV.md hash vector uses 16-wide blocks only to exercise canonicalization.
    records = _records(16)
    hashes = dict(zip(records, ("11" * 32, "22" * 32)))
    expected = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
    assert weights_sha256(hashes, records) == expected
    for i, record in enumerate(records.values()):
        record.update(shard=2*i+1, parts={k: f"other.{k}" for k in record["parts"]})
    assert weights_sha256(hashes, records) == expected


def _write_manifest(path, records, *, bad_hash=False, shards="default", required_features=None):
    hashes = {name: "ab" * 32 for name in records}
    meta = dict(signature="0" * 64, tensor_sha256=hashes,
                weights_sha256="0" * 64 if bad_hash else weights_sha256(hashes, records))
    if shards == "default":
        meta["shards"] = [dict(file="model.safetensors", bytes=4096, data_offset=256, sha256="cd" * 32, group="core")]
    elif shards is not None:
        meta["shards"] = shards
    if required_features is not None:
        meta["required_features"] = required_features
    data = dict(format="FITQ", version=2, tile_order="input_major", meta=meta, tensors=records)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw.replace(b'"signature":"' + b"0"*64,
                                 b'"signature":"' + hashlib.sha256(raw).hexdigest().encode()))


@pytest.mark.nogpu
def test_manifest(tmp_path):
    records = _records(128)
    common = dict(layer=0, role="native", shape=[128, 128], shard=0)
    records["p"] = dict(**common, kind="plain8", rot_in=128, rot_out=128, sign_in="L0.in.q",
                        parts=dict(u8="p.q", s_row="p.s", out_signs="p.o"))
    records["i"] = dict(**common, kind="int8row", parts=dict(u8="i.q", scale="i.s"))
    records["r"] = dict(**common, kind="packedrow", code="fq4", effort="1x", unit=0.25,
                        parts=dict(streams="r.q", scale="r.s"))
    records["x"] = dict(**common, kind="exact", dtype="BF16", parts=dict(data="x"))
    path = tmp_path / "fitq_manifest.json"
    _write_manifest(path, records)
    manifest = load_fitq2_manifest(tmp_path)
    assert manifest.tensors["p"].sign_in == "L0.in.q" and len(manifest.tensors) == 6
    path.write_bytes(path.read_bytes().replace(b"p.q", b"p.z"))
    with pytest.raises(ValueError, match="signature"):
        load_fitq2_manifest(path)
    assert load_fitq2_manifest(path, verify_signature=False).tensors["p"].parts["u8"] == "p.z"
    _write_manifest(path, records, bad_hash=True)
    with pytest.raises(ValueError, match="weights_sha256"):
        load_fitq2_manifest(path)
    for record in records.values():
        record["parts"]["extra"] = "unused"
        _write_manifest(path, records)
        with pytest.raises(ValueError, match="parts"):
            load_fitq2_manifest(path)
        del record["parts"]["extra"]
    _write_manifest(path, records, required_features=[])
    assert len(load_fitq2_manifest(path).tensors) == 6
    _write_manifest(path, records, required_features=["future_v3"])
    with pytest.raises(ValueError, match="required_features"):
        load_fitq2_manifest(path)
    for bad_shards in (None, [], [None], [dict(file="", bytes=4096, data_offset=256, sha256="cd" * 32, group="core")]):
        _write_manifest(path, records, shards=bad_shards)
        with pytest.raises(ValueError, match="shard"):
            load_fitq2_manifest(path)
    records["x"]["shard"] = 1
    _write_manifest(path, records)
    with pytest.raises(ValueError, match="unknown shard"):
        load_fitq2_manifest(path)


@pytest.mark.nogpu
@pytest.mark.parametrize("change", [
    {"code": v} for v in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8")
] + [
    {"rot_in": 1}, {"rot_in": 64}, {"rot_in": 192}, {"rot_out": 128}, {"sign_in": None},
    {"sign_in": "missing"}, {"shape": [128, 256]}, {"tile_order": "output_major"},
    {"rot_in": 256, "shape": [128, 256]}, {"shape": [127, 128]},
])
def test_bad_records(tmp_path, change):
    records = _records(128)
    records["model.layers.0.self_attn.q_proj.weight"].update(change)
    path = tmp_path / "fitq_manifest.json"
    _write_manifest(path, records)
    with pytest.raises(ValueError):
        load_fitq2_manifest(path)
    if change.get("code", "").startswith("t"):
        with pytest.raises(ValueError):
            resolve_fitq2_code(change["code"])


@pytest.mark.nogpu
@pytest.mark.parametrize("old,new", [
    (b'"format":"FITQ"', b'"format":"fitq"'),
    (b'"version":2', b'"version":1'),
    (b'"version":2', b'"version":1,"version":2'),
    (b'"tile_order":"input_major"', b'"tile_order":"output_major"'),
])
def test_bad_header(tmp_path, old, new):
    path = tmp_path / "fitq_manifest.json"
    _write_manifest(path, _records(128))
    path.write_bytes(path.read_bytes().replace(old, new))
    with pytest.raises(ValueError):
        load_fitq2_manifest(path, verify_signature=False)

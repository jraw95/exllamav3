"""FITQ 2.0-dev codes and CPU reference in native [output, input] orientation."""

from dataclasses import dataclass
import math
import struct

import numpy as np
import torch


@dataclass(frozen=True)
class Fitq2CodeSpec:
    name: str
    internal_name: str
    code_id: int
    bits: float
    V: int
    L: int
    kS: int
    f_bits: int
    coarse_fam: str
    sc: int
    delta: int
    centre: float
    unit_bits: int | None

    @property
    def coarse_words(self) -> int:
        return 8 * self.kS // self.V if self.V else 0

    @property
    def words(self) -> int:
        return self.coarse_words + 8 * self.f_bits

    @property
    def unit_f32(self) -> float | None:
        if self.unit_bits is None:
            return None
        return struct.unpack(">f", struct.pack(">I", self.unit_bits))[0]


# The marker is independent of the rate. plain8 has no trellis or unit.
FITQ2_CODES: dict[str, Fitq2CodeSpec] = {c.name: c for c in (
    Fitq2CodeSpec("fq0p5", "fitq_fq0p5", 20050, .5, 16, 32, 8, 0, "v16_lin", 1, 0, 1.5, 0x3F40BFF2),
    Fitq2CodeSpec("fq0p75", "fitq_fq0p75", 20075, .75, 16, 32, 12, 0, "v16_tern", 1, 0, 1, 0x3FA43882),
    Fitq2CodeSpec("fq1", "fitq_fq1", 20100, 1, 8, 32, 8, 0, "u4_v8", 1, 0, 7.5, 0x3E56958A),
    Fitq2CodeSpec("fq1p25", "fitq_fq1p25", 20125, 1.25, 8, 32, 10, 0, "q2", 1, 0, 15, 0x3E18AD25),
    Fitq2CodeSpec("fq1p5", "fitq_fq1p5", 20150, 1.5, 8, 32, 12, 0, "q2", 1, 0, 15, 0x3E19EED5),
    Fitq2CodeSpec("fq1p75", "fitq_fq1p75", 20175, 1.75, 4, 32, 7, 0, "q2", 1, 0, 15, 0x3E24ED9B),
    Fitq2CodeSpec("fq2", "fitq_fq2", 2020, 2, 4, 32, 8, 0, "q3", 1, 0, 22.5, 0x3E004030),
    Fitq2CodeSpec("fq2p5", "fitq_q3k2p5", 10325, 2.5, 4, 32, 10, 0, "q3", 1, 0, 22.5, 0x3E05617A),
    Fitq2CodeSpec("fq3", "fitq_fq3", 2030, 3, 4, 32, 8, 1, "q2", 1, 8, 19, 0x3E18A01C),
    Fitq2CodeSpec("fq3p5", "fitq_q2k3p5", 10235, 3.5, 4, 24, 6, 2, "q2", 1, 4, 21, 0x3E14F4B8),
    Fitq2CodeSpec("fq4", "fitq_t4", 4, 4, 4, 32, 8, 2, "q3", 1, 4, 28.5, 0x3DF62ACF),
    Fitq2CodeSpec("fq4p5", "fitq_q3k4p5", 10345, 4.5, 4, 32, 10, 2, "q3", 1, 4, 28.5, 0x3DFCE181),
    Fitq2CodeSpec("fq5", "fitq_q3k5", 1035, 5, 4, 32, 8, 3, "q3", 4, 7, 114.5, 0x3D073D59),
    Fitq2CodeSpec("fq5p5", "fitq_q3k5p5", 10355, 5.5, 4, 24, 6, 4, "q3", 3, 4, 97.5, 0x3D1DDC2B),
    Fitq2CodeSpec("fq6", "fitq_q4k6", 1046, 6, 4, 32, 8, 4, "q4", 3, 4, 120, 0x3D116618),
    Fitq2CodeSpec("plain8", "fitq_plain8", 8, 8, 0, 0, 0, 0, "plain8", 1, 0, 128, None),
)}
FITQ2_CODES_BY_ID: dict[int, Fitq2CodeSpec] = {c.code_id: c for c in FITQ2_CODES.values()}


def resolve_fitq2_code(code_or_id: str | int) -> Fitq2CodeSpec:
    if isinstance(code_or_id, str) and code_or_id in FITQ2_CODES:
        return FITQ2_CODES[code_or_id]
    if type(code_or_id) is int and code_or_id in FITQ2_CODES_BY_ID:
        return FITQ2_CODES_BY_ID[code_or_id]
    raise ValueError(f"Unknown FITQ 2.0 code or marker {code_or_id!r}")


def _array(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _result(x, like):
    x = np.ascontiguousarray(x)
    return torch.from_numpy(x) if isinstance(like, torch.Tensor) else x


def pack_signs(signs) -> np.ndarray:
    x = _array(signs)
    if x.ndim != 1 or not x.size or not np.all((x == 1) | (x == -1)):
        raise ValueError("Expected a nonempty vector of signs (+1 or -1)")
    return np.packbits(np.pad(x == -1, (0, -x.size % 32)), bitorder="little").view("<u4")


def unpack_signs(words, n: int) -> np.ndarray:
    w = np.ascontiguousarray(_array(words))
    if n <= 0 or w.dtype not in (np.int32, np.uint32) or w.shape != ((n + 31) // 32,):
        raise ValueError("Invalid packed sign words")
    bits = np.unpackbits(w.view(np.uint8), bitorder="little")
    if bits[n:].any():
        raise ValueError("Nonzero unused high bits in signs")
    return 1.0 - 2.0 * bits[:n]


def validate_s_row(s_row, n: int, *, allow_fp16: bool = False) -> np.ndarray:
    x = _array(s_row)
    if x.shape != (n,) or n <= 0:
        raise ValueError(f"Expected s_row of length {n}")
    if x.dtype == np.float32:
        valid = x >= np.finfo(np.float32).tiny
    elif allow_fp16 and x.dtype == np.float16:
        valid = x > 0
    else:
        raise ValueError("Invalid s_row dtype")
    if not (valid & np.isfinite(x)).all():
        raise ValueError("Expected positive finite normal FP32 or positive finite legacy FP16 s_row")
    return x.astype(np.float32, copy=False)


_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)


def _coarse(words, c):
    t = np.arange(256 // c.V, dtype=np.uint32)
    end = (t + 1) * c.kS
    w = (end - 1) // 32
    ring = words[..., :c.coarse_words].astype(np.uint64)
    pair = (np.roll(ring, 1, axis=-1) << 32) | ring
    x = ((pair[..., w] >> (32 * (w + 1) - end)) & ((1 << c.L) - 1)).astype(np.uint32)
    shifts = np.arange(4, dtype=np.uint32) * 8
    a = ((x * _K0[t % 4])[..., None] >> shifts) & 255
    if c.V == 16:
        if c.coarse_fam == "v16_tern":
            a -= (a >> 1) & 0x55
        return np.concatenate([(a >> shift) & 3 for shift in range(0, 8, 2)], axis=-1)
    if c.coarse_fam == "u4_v8":
        return np.concatenate((a & 15, a >> 4), axis=-1)
    b = ((x * _K1[t % 4])[..., None] >> shifts) & 255
    q = (a & 15) + (a >> 4)
    if c.V == 8:
        return np.concatenate((q, (b & 15) + (b >> 4)), axis=-1)
    if c.coarse_fam in ("q3", "q4"):
        q += b & 15
    if c.coarse_fam == "q4":
        q += b >> 4
    return q


def _fine(words, bits):
    lanes = words.view(np.uint8).reshape(*words.shape[:2], -1, 4)
    if bits == 3:
        # Three bytes per lane hold six low triples, then two split triples.
        a, b, d = np.moveaxis(lanes.reshape(*lanes.shape[:2], 8, 3, 4), -2, 0)
        steps = [(u >> shift) & 7 for u in (a, b, d) for shift in (0, 3)]
        steps.extend([(a >> 6) | ((b >> 4) & 4), (b >> 7) | ((d >> 5) & 6)])
    else:
        steps = [(lanes >> i) & ((1 << bits) - 1) for i in range(0, 8, bits)]
    return np.stack(steps, axis=-2).reshape(*words.shape[:2], 64, 4)


def decode_tiles_cpu(streams, code):
    """Return uint8 [K/16, N/16, 256]. plain8 stores the raw bytes in [N, K]."""
    c = resolve_fitq2_code(code)
    x = np.ascontiguousarray(_array(streams))
    if not x.size:
        raise ValueError("Empty FITQ input")
    if c.name == "plain8":
        if x.ndim != 2 or x.dtype != np.uint8 or any(d % 16 for d in x.shape):
            raise ValueError("Expected 16-aligned plain8 uint8 [N, K]")
        n, k = x.shape
        q = x.reshape(n // 16, 16, k // 16, 16).transpose(2, 0, 1, 3)
    else:
        if x.ndim != 3 or x.dtype not in (np.uint32, np.int32, np.int16) or x.shape[2] * x.itemsize != 4 * c.words:
            raise ValueError(f"Invalid {c.name} streams, expected {c.words} words per tile")
        words = x.view("<u4")
        q = c.sc * _coarse(words, c)
        if c.f_bits:
            q += c.delta * _fine(words[..., c.coarse_words:], c.f_bits)
    return _result(q.reshape(*q.shape[:2], 256).astype(np.uint8), streams)


def reconstruct_rotated_cpu(streams_or_q, s_row, code, *, unit_override=0.0):
    c = resolve_fitq2_code(code)
    q = _array(decode_tiles_cpu(streams_or_q, code))
    tk, tn = q.shape[:2]
    s = validate_s_row(s_row, tn * 16, allow_fp16=True)
    if c.name == "plain8":
        if unit_override != 0.0:
            raise ValueError("plain8 does not accept unit_override")
        rows = q.reshape(tk, tn, 16, 16).transpose(1, 2, 0, 3).reshape(tn * 16, tk * 16)
        return _result((rows.astype(np.float32) - np.float32(c.centre)) * s[:, None], streams_or_q)
    unit = np.float32(unit_override or c.unit_f32)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Invalid FITQ unit")
    rows = q.reshape(tk, tn, 16, 16).transpose(1, 2, 0, 3).reshape(tn * 16, tk * 16)
    return _result(((rows.astype(np.float32) - np.float32(c.centre)) * unit) * s[:, None], streams_or_q)


def validate_rotation(block, length, has_signs):
    if type(block) is not int or (block == 1) != (not has_signs) or (
        block != 1 and (block < 128 or block & (block - 1) or length % block)
    ):
        raise ValueError(f"Invalid rotation block {block!r} for length {length} and signs={has_signs}")


def _unrotate_axis(x, block, signs):
    validate_rotation(block, x.shape[-1], signs is not None)
    if block == 1:
        return x
    y = x
    h = 1
    while h < block:
        a, b = np.moveaxis(y.reshape(-1, 2, h), 1, 0)
        y = np.stack((a + b, a - b), axis=1)
        h *= 2
    return (y.reshape(x.shape) / math.sqrt(block)) * unpack_signs(signs, x.shape[-1])


def reconstruct_unrotated_cpu(streams_or_q, s_row, code, *, sign_in=None, out_signs=None,
                               rot_in=128, rot_out=128, unit_override=0.0):
    rotated = reconstruct_rotated_cpu(streams_or_q, s_row, code, unit_override=unit_override)
    x = _unrotate_axis(_array(rotated).astype(np.float64), rot_in, sign_in)
    x = _unrotate_axis(x.T, rot_out, out_signs).T
    return _result(x.astype(np.float32), streams_or_q)

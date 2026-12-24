"""FITQ 2.0-dev codes and layout specifications."""

from dataclasses import dataclass
import struct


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


def validate_rotation(block, length, has_signs):
    if type(block) is not int or (block == 1) != (not has_signs) or (
        block != 1 and (block < 128 or block & (block - 1) or length % block)
    ):
        raise ValueError(f"Invalid rotation block {block!r} for length {length} and signs={has_signs}")

"""Read FITQ 2.0-dev manifests. Shard content verification belongs to the tensor loader."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from types import MappingProxyType
from typing import Any, Mapping

from ..modules.quant.fitq2_spec import FITQ2_CODES, validate_rotation


_PARTS = {
    "packed": {"streams", "s_row"},
    "plain8": {"u8", "s_row"},
    "int8row": {"u8", "scale"},
    "packedrow": {"streams", "scale"},
    "exact": {"data"},
    "signs": {"bits"},
}
_EXACT_DTYPES = set("BOOL U8 I8 U16 I16 U32 I32 U64 I64 F16 BF16 F32 F64 F8_E4M3 F8_E5M2".split())
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _text(x):
    return isinstance(x, str) and bool(x)


def _digest(x):
    return _text(x) and _DIGEST.fullmatch(x) is not None


def _unit_hex(unit, *, exact=False):
    _require(type(unit) in (float, int) and 0 < unit <= 3.4028234663852886e38, "Invalid FITQ unit")
    packed = struct.pack(">f", unit)
    if exact:
        _require(struct.unpack(">f", packed)[0] == unit, "Expected exact FP32 unit")
    return packed.hex()


def weights_sha256(tensor_sha256: Mapping[str, str], tensors: Mapping[str, Mapping[str, Any]]) -> str:
    """Hash the logical records independently of shard placement and part names."""
    logical = {}
    for name, rec in tensors.items():
        fields = {k: v for k, v in rec.items() if k not in ("parts", "shard")}
        if "unit" in fields:
            fields["unit"] = _unit_hex(fields["unit"])
        logical[name] = fields
    payload = {"tensor_sha256": dict(tensor_sha256), "tensors": logical}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def verify_manifest_signature(raw_bytes: bytes, data: Mapping[str, Any]) -> None:
    """The signature covers the original bytes with just the signature digits zeroed."""
    signature = data["meta"].get("signature")
    _require(_digest(signature), "Missing or malformed FITQ manifest signature")
    token = b'"signature":"' + signature.encode("ascii") + b'"'
    _require(raw_bytes.count(token) == 1, "Ambiguous or missing signature field")
    zeroed = raw_bytes.replace(token, b'"signature":"' + b"0" * 64 + b'"')
    _require(hashlib.sha256(zeroed).hexdigest() == signature, "FITQ manifest signature mismatch")


@dataclass(frozen=True)
class Fitq2TensorRecord:
    name: str
    kind: str
    shape: tuple[int, ...]
    parts: Mapping[str, str]
    shard: int
    layer: int
    role: str
    code: str | None = None
    unit: float | None = None
    effort: str | None = None
    tile_order: str | None = None
    rot_in: int | None = None
    rot_out: int | None = None
    sign_in: str | None = None
    n: int | None = None
    block: int | None = None
    dtype: str | None = None

    @classmethod
    def parse(cls, name, rec):
        _require(_text(name) and isinstance(rec, dict), "Invalid FITQ tensor record")
        kind, shape, parts = rec.get("kind"), rec.get("shape"), rec.get("parts")
        _require(_text(kind) and kind in _PARTS, f"{name}: unknown kind")
        _require(isinstance(shape, list) and all(type(d) is int and d > 0 for d in shape), f"{name}: invalid shape")
        _require(isinstance(parts, dict) and all(_text(v) for v in parts.values()), f"{name}: invalid parts")
        _require(type(rec.get("shard")) is int and rec["shard"] >= 0, f"{name}: invalid shard")
        _require(type(rec.get("layer")) is int and _text(rec.get("role")), f"{name}: invalid layer or role")
        allowed = {"kind", "shape", "parts", "shard", "layer", "role"}
        expected = _PARTS[kind].copy()
        if kind == "exact":
            allowed.add("dtype")
            _require(_text(rec.get("dtype")) and rec["dtype"] in _EXACT_DTYPES, f"{name}: invalid dtype")
        elif kind == "signs":
            allowed.update(("n", "block"))
            _require(type(rec.get("n")) is int and shape == [rec["n"]], f"{name}: invalid signs length")
            validate_rotation(rec.get("block"), shape[0], True)
        else:
            _require(len(shape) == 2, f"{name}: expected matrix")
            n, k = shape
            if kind in ("packed", "packedrow"):
                allowed.update(("code", "unit", "effort"))
                code = rec.get("code")
                _require(_text(code) and code in FITQ2_CODES and code != "plain8", f"{name}: invalid packed code")
                _unit_hex(rec.get("unit"), exact=True)
                _require(_text(rec.get("effort")), f"{name}: invalid effort")
            if kind == "packedrow":
                _require(k % 32 == 0, f"{name}: invalid packedrow width")
            if kind == "packed":
                allowed.add("tile_order")
                _require(rec.get("tile_order") == "input_major", f"{name}: invalid tile_order")
            if kind in ("packed", "plain8"):
                allowed.update(("rot_in", "rot_out", "sign_in"))
                _require(n % 16 == k % 16 == 0, f"{name}: unaligned dimensions")
                key = rec.get("sign_in")
                _require(key is None or _text(key), f"{name}: invalid sign_in")
                validate_rotation(rec.get("rot_in"), k, key is not None)
                validate_rotation(rec.get("rot_out"), n, "out_signs" in parts)
                if rec["rot_out"] > 1:
                    expected.add("out_signs")
        _require(set(parts) == expected, f"{name}: expected parts {sorted(expected)}")
        _require(not rec.keys() - allowed, f"{name}: unexpected fields {rec.keys() - allowed}")
        return cls(name=name, **{**rec, "shape": tuple(shape), "parts": MappingProxyType(parts)})


@dataclass(frozen=True)
class Fitq2Manifest:
    format: str
    version: int
    tile_order: str
    meta: Mapping[str, Any]
    tensors: Mapping[str, Fitq2TensorRecord]


def _unique_object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate JSON key in FITQ manifest")
    return result


def _finite_float(value):
    x = float(value)
    _require(math.isfinite(x), "Nonfinite JSON number in FITQ manifest")
    return x


def load_fitq2_manifest(path, *, verify_signature: bool = True) -> Fitq2Manifest:
    path = Path(path)
    raw = (path / "fitq_manifest.json" if path.is_dir() else path).read_bytes()
    data = json.loads(raw.decode("ascii"), object_pairs_hook=_unique_object,
                      parse_float=_finite_float, parse_constant=_finite_float)
    _require(isinstance(data, dict) and data.get("format") == "FITQ" and type(data.get("version")) is int
             and data["version"] == 2 and data.get("tile_order") == "input_major", "Invalid FITQ 2.0 header")
    meta, tensors = data.get("meta"), data.get("tensors")
    _require(isinstance(meta, dict) and isinstance(tensors, dict) and tensors, "Missing FITQ metadata or tensors")
    if "required_features" in meta:
        req_feats = meta["required_features"]
        _require(isinstance(req_feats, list) and not req_feats,
                 f"Unsupported FITQ required_features: {req_feats!r}")
    shards = meta.get("shards")
    _require(isinstance(shards, list) and bool(shards), "Missing or empty FITQ meta.shards")
    shard_files = set()
    for i, entry in enumerate(shards):
        _require(isinstance(entry, dict), f"Invalid FITQ shard entry at index {i}")
        fname = entry.get("file")
        nbytes, doff = entry.get("bytes"), entry.get("data_offset")
        _require(_text(fname) and fname not in shard_files, f"Invalid or duplicate FITQ shard file at index {i}")
        _require(type(nbytes) is int and nbytes > 0 and type(doff) is int and 0 < doff <= nbytes,
                 f"Invalid FITQ shard byte range at index {i}")
        _require(_digest(entry.get("sha256")), f"Invalid FITQ shard sha256 at index {i}")
        _require(_text(entry.get("group")), f"Invalid FITQ shard group at index {i}")
        shard_files.add(fname)
    if verify_signature:
        verify_manifest_signature(raw, data)
    records = {name: Fitq2TensorRecord.parse(name, rec) for name, rec in tensors.items()}
    parts = set()
    for name, record in records.items():
        if record.sign_in is not None:
            signs = records.get(record.sign_in)
            _require(signs is not None and signs.kind == "signs" and signs.n == record.shape[1]
                     and signs.block == record.rot_in, f"{name}: missing or incompatible sign_in")
        _require(record.shard < len(shards), f"{name}: unknown shard {record.shard}")
        for part in record.parts.values():
            _require(part not in parts, f"{name}: duplicate part {part}")
            parts.add(part)
    hashes = meta.get("tensor_sha256")
    _require(isinstance(hashes, dict) and hashes.keys() == tensors.keys() and all(map(_digest, hashes.values())),
             "Missing or invalid tensor_sha256")
    _require(meta.get("weights_sha256") == weights_sha256(hashes, tensors), "FITQ weights_sha256 mismatch")
    return Fitq2Manifest(data["format"], data["version"], data["tile_order"],
                         MappingProxyType(meta), MappingProxyType(records))

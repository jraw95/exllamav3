"""End-to-end FitQ 2.0 loader, Linear, GatedMLP, and BlockSparseMLP verification."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader import SafetensorsCollection
from exllamav3.loader.fitq2_manifest import weights_sha256
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.linear import Linear
from exllamav3.modules.mlp import GatedMLP
from exllamav3.modules.quant.fitq2 import forward_fitq2_batch, forward_fitq2_routed_decode
from exllamav3.modules.quant.fitq2_spec import resolve_fitq2_code
from exllamav3.util.backend import gfx_arch


_ST_DTYPE = {
    torch.uint8: "U8",
    torch.int32: "I32",
    torch.uint32: "U32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> tuple[int, int, str]:
    header = {}
    chunks = []
    offset = 0
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        raw = bytes(t.view(torch.uint8).numpy().tobytes())
        header[name] = {
            "dtype": _ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    data_offset = 8 + len(hdr_bytes)
    payload = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    path.write_bytes(payload)
    return len(payload), data_offset, hashlib.sha256(payload).hexdigest()


def _sign_manifest(data: dict) -> bytes:
    data["meta"]["signature"] = "0" * 64
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    sig = hashlib.sha256(raw).hexdigest()
    return raw.replace(b'"signature":"' + b"0" * 64 + b'"', b'"signature":"' + sig.encode("ascii") + b'"')


def _make_packed_parts(g: torch.Generator, code_name: str, n: int, k: int, *,
                       s_row_dtype: torch.dtype = torch.float32):
    spec = resolve_fitq2_code(code_name)
    if spec.words:
        streams = torch.randint(-2**31, 2**31, (k // 16, n // 16, spec.words), generator=g, dtype=torch.int32)
        raw_tensor = streams.view(torch.uint32)
    else:
        raw_tensor = torch.randint(0, 256, (n, k), generator=g, dtype=torch.uint8)
    s_row = (torch.rand(n, generator=g, dtype=torch.float32) * 0.15 + 0.05).to(s_row_dtype)
    out_signs = torch.randint(-2**31, 2**31, (n // 32,), generator=g, dtype=torch.int32).view(torch.uint32)
    return raw_tensor, s_row, out_signs, spec


def _build_synthetic_checkpoint(tmp_path: Path, *, num_experts: int = 4, hidden: int = 256, interm: int = 128):
    g = torch.Generator().manual_seed(2026)
    st_tensors: dict[str, torch.Tensor] = {}
    manifest_tensors: dict[str, dict] = {}
    tensor_hashes: dict[str, str] = {}

    def add_signs(name: str, length: int):
        part = f"{name}.signs"
        words = torch.randint(-2**31, 2**31, (length // 32,), generator=g, dtype=torch.int32).view(torch.uint32)
        st_tensors[part] = words
        manifest_tensors[name] = {
            "kind": "signs",
            "shape": [length],
            "n": length,
            "block": 128,
            "layer": 0,
            "role": "signs",
            "shard": 0,
            "parts": {"bits": part},
        }
        tensor_hashes[name] = hashlib.sha256(words.view(torch.uint8).numpy().tobytes()).hexdigest()

    def add_quant(key: str, code_name: str, n: int, k: int, sign_in: str, *,
                  s_row_dtype: torch.dtype = torch.float32):
        wname = f"{key}.weight"
        raw, s_row, out_signs, spec = _make_packed_parts(g, code_name, n, k, s_row_dtype=s_row_dtype)
        h = hashlib.sha256()
        if spec.words:
            p_main = f"{wname}.streams"
            st_tensors[p_main] = raw
            parts = {"streams": p_main, "s_row": f"{wname}.s_row", "out_signs": f"{wname}.out_signs"}
            rec = {
                "kind": "packed",
                "code": spec.name,
                "unit": spec.unit_f32,
                "effort": "default",
                "tile_order": "input_major",
                "shape": [n, k],
                "rot_in": 128,
                "rot_out": 128,
                "sign_in": sign_in,
                "layer": 0,
                "role": "core",
                "shard": 0,
                "parts": parts,
            }
        else:
            p_main = f"{wname}.u8"
            st_tensors[p_main] = raw
            parts = {"u8": p_main, "s_row": f"{wname}.s_row", "out_signs": f"{wname}.out_signs"}
            rec = {
                "kind": "plain8",
                "shape": [n, k],
                "rot_in": 128,
                "rot_out": 128,
                "sign_in": sign_in,
                "layer": 0,
                "role": "core",
                "shard": 0,
                "parts": parts,
            }
        st_tensors[parts["s_row"]] = s_row
        st_tensors[parts["out_signs"]] = out_signs
        for t in (raw, s_row, out_signs):
            h.update(t.view(torch.uint8).numpy().tobytes())
        manifest_tensors[wname] = rec
        tensor_hashes[wname] = h.hexdigest()

    add_signs("L0.in.core.k256", hidden)
    add_signs("L0.in.core.k128", interm)
    add_signs("L0.in.experts.k256", hidden)
    add_signs("L0.in.experts.k128", interm)

    # Standalone plain8 and F16-s_row test linears
    add_quant("plain_proj", "plain8", hidden, hidden, "L0.in.core.k256")
    add_quant("f16s_proj", "fq6", hidden, hidden, "L0.in.core.k256", s_row_dtype=torch.float16)

    # Shared GatedMLP (fq6)
    add_quant("mlp.gate_proj", "fq6", interm, hidden, "L0.in.core.k256")
    add_quant("mlp.up_proj", "fq6", interm, hidden, "L0.in.core.k256")
    add_quant("mlp.down_proj", "fq6", hidden, interm, "L0.in.core.k128")

    # BlockSparseMLP (Qwen4 code mix: fq3p5 gate/up + fq4p5 down + exact BF16 router)
    router_w = (torch.randn((num_experts, hidden), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    st_tensors["moe.gate.weight"] = router_w
    manifest_tensors["moe.gate.weight"] = {
        "kind": "exact",
        "dtype": "BF16",
        "shape": [num_experts, hidden],
        "layer": 0,
        "role": "native",
        "shard": 0,
        "parts": {"data": "moe.gate.weight"},
    }
    tensor_hashes["moe.gate.weight"] = hashlib.sha256(router_w.view(torch.uint8).numpy().tobytes()).hexdigest()

    for e in range(num_experts):
        add_quant(f"moe.experts.{e}.gate_proj", "fq3p5", interm, hidden, "L0.in.experts.k256")
        add_quant(f"moe.experts.{e}.up_proj", "fq3p5", interm, hidden, "L0.in.experts.k256")
        add_quant(f"moe.experts.{e}.down_proj", "fq4p5", hidden, interm, "L0.in.experts.k128")

    shard_name = "model-00001-of-00001.safetensors"
    nbytes, data_offset, shard_sha = _write_safetensors(tmp_path / shard_name, st_tensors)
    manifest = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "model": "synthetic-fitq2-test",
            "shards": [{
                "file": shard_name,
                "group": "core",
                "bytes": nbytes,
                "data_offset": data_offset,
                "sha256": shard_sha,
            }],
            "tensor_sha256": tensor_hashes,
            "weights_sha256": weights_sha256(tensor_hashes, manifest_tensors),
        },
        "tensors": manifest_tensors,
    }
    (tmp_path / "fitq_manifest.json").write_bytes(_sign_manifest(manifest))
    return tmp_path


def _dummy_config(stc: SafetensorsCollection):
    infer_params = SimpleNamespace(
        no_reconstruct=False, packed_fp16_source=False, use_mgemm=lambda *a, **k: False,
        ngram_lock=False, ngram_stream_from_disk=False, ngram_cache_mb=0,
    )
    return SimpleNamespace(stc=stc, infer_params=infer_params)


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.double() - b.double()).norm().item() / b.double().norm().clamp_min(1e-12).item()


@pytest.mark.nogpu
def test_fitq2_manifest_and_u32_safetensors_cpu(tmp_path):
    ckpt = _build_synthetic_checkpoint(tmp_path)
    stc = SafetensorsCollection(str(ckpt), load_method="python")
    try:
        assert stc.fitq2_manifest is not None
        rec = stc.get_fitq2_record("mlp.gate_proj")
        assert rec is not None and rec.code == "fq6" and rec.shape == (128, 256)
        cfg = _dummy_config(stc)
        lin = Linear(cfg, "mlp.gate_proj", 256, 128, out_dtype=torch.half)
        assert lin.is_fitq2_storage(lin.key)
        assert lin.quant_format_id() == "fitq2"
        # Packed fq6 128x256 is ~24 KiB + metadata, far below FP16 64 KiB
        assert lin.storage_size() < 2 * 256 * 128
        lin.load(torch.device("cpu"))
        assert lin.quant_type == "fitq2"
        assert lin.inner.s_row.dtype == torch.float32
        assert lin.inner.storage_bytes() == lin._storage_size
        # Shared sign_in returns identical tensor object across linears
        lin_up = Linear(cfg, "mlp.up_proj", 256, 128, out_dtype=torch.half)
        lin_up.load(torch.device("cpu"))
        assert lin.inner.sign_in.data_ptr() == lin_up.inner.sign_in.data_ptr()
        # F16 s_row promotes cleanly to FP32
        lin_f16s = Linear(cfg, "f16s_proj", 256, 256, out_dtype=torch.half)
        lin_f16s.load(torch.device("cpu"))
        assert lin_f16s.inner.s_row.dtype == torch.float32
        # plain8 loads cleanly
        lin_p8 = Linear(cfg, "plain_proj", 256, 256, out_dtype=torch.half)
        lin_p8.load(torch.device("cpu"))
        assert lin_p8.inner.code.name == "plain8"
    finally:
        stc.close()


@pytest.fixture
def gpu_device():
    if not (torch.cuda.is_available() and getattr(ext, "HAS_FITQ2_ROCM_WMMA", False)
            and gfx_arch(torch.device("cuda:0")).startswith("gfx12")):
        pytest.skip("gfx12 ROCm WMMA required")
    return torch.device("cuda:0")


def test_fitq2_deferred_load_and_gated_mlp_gpu(tmp_path, gpu_device, monkeypatch):
    ckpt = _build_synthetic_checkpoint(tmp_path)
    stc = SafetensorsCollection(str(ckpt))
    try:
        cfg = _dummy_config(stc)
        mlp = GatedMLP(
            cfg, "mlp", hidden_size=256, intermediate_size=128,
            key_up="up_proj", key_gate="gate_proj", key_down="down_proj",
            interm_dtype=torch.half, out_dtype=torch.float,
        )
        lin_f16s = Linear(cfg, "f16s_proj", 256, 256, out_dtype=torch.half)
        stc.begin_deferred_load()
        mlp.load(gpu_device)
        lin_f16s.load(gpu_device)
        stc.end_deferred_load()

        assert mlp.gates[0].quant_type == "fitq2"
        assert mlp.gates[0].inner.sign_in.data_ptr() == mlp.ups[0].inner.sign_in.data_ptr()
        assert lin_f16s.inner.s_row.dtype == torch.float32
        assert torch.isfinite(lin_f16s.inner.s_row).all()

        torch.manual_seed(11)
        for m in (1, 16, 129):
            x = torch.randn(1, m, 256, dtype=torch.half, device=gpu_device)
            monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "1")
            monkeypatch.setenv("EXL3_FITQ2_MODE", "int8")
            y_int8 = mlp.forward(x, {})
            monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "0")
            monkeypatch.setenv("EXL3_FITQ2_MODE", "a16")
            y_a16 = mlp.forward(x, {})
            err = _relative(y_int8, y_a16)
            assert err < (0.002 if m <= 64 else 0.02), f"GatedMLP m={m} err={err}"
            assert y_int8.dtype == torch.float
        assert mlp.gates[0].inner.dispatch_counts["int8"] == 3
        assert mlp.ups[0].inner.dispatch_counts["int8"] == 3
        assert mlp.downs[0].inner.dispatch_counts["int8"] == 3
    finally:
        stc.close()


def test_fitq2_block_sparse_mlp_gpu(tmp_path, gpu_device, monkeypatch):
    ckpt = _build_synthetic_checkpoint(tmp_path, num_experts=4, hidden=256, interm=128)
    stc = SafetensorsCollection(str(ckpt))
    try:
        cfg = _dummy_config(stc)
        moe = BlockSparseMLP(
            cfg, "moe", hidden_size=256, intermediate_size=128,
            num_experts=4, num_experts_per_tok=2,
            key_up="experts.{expert_idx}.up_proj",
            key_gate="experts.{expert_idx}.gate_proj",
            key_down="experts.{expert_idx}.down_proj",
            key_routing_gate="gate",
            router_dtype=torch.float,
            interm_dtype=torch.half,
            out_dtype=torch.float,
        )
        stc.begin_deferred_load()
        moe.load(gpu_device)
        stc.end_deferred_load()

        assert moe.is_fitq2 is True
        assert moe.is_quantized is False
        assert moe.gates[0].inner.sign_in.data_ptr() == moe.ups[3].inner.sign_in.data_ptr()
        assert moe.downs[0].inner.sign_in.data_ptr() == moe.downs[3].inner.sign_in.data_ptr()

        torch.manual_seed(29)
        for m in (1, 8, 129):
            x = torch.randn(1, m, 256, dtype=torch.half, device=gpu_device)
            monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "1")
            monkeypatch.setenv("EXL3_FITQ2_MODE", "int8")
            y_int8 = moe.forward(x, {})
            monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "0")
            monkeypatch.setenv("EXL3_FITQ2_MODE", "a16")
            y_a16 = moe.forward(x, {})
            err = _relative(y_int8, y_a16)
            assert y_int8.shape == y_a16.shape == (1, m, 256)
            assert y_int8.dtype == torch.float
            assert err < 0.025, f"BlockSparseMLP m={m} err={err}"

        # Also verify forward_fitq2_routed_decode directly matches individual forwards
        a = torch.randn(4, 128, dtype=torch.half, device=gpu_device)
        monkeypatch.setenv("EXL3_FITQ2_STRICT_INT8", "1")
        monkeypatch.setenv("EXL3_FITQ2_MODE", "int8")
        routed = forward_fitq2_routed_decode([d.inner for d in moe.downs], a, out_dtype=torch.float)
        indiv = torch.cat([d.inner(a[i:i + 1], out_dtype=torch.float) for i, d in enumerate(moe.downs)], dim=0)
        assert torch.equal(routed, indiv)
    finally:
        stc.close()


@pytest.mark.nogpu
def test_ngram_embedding_fp8_weight_scale_cpu(tmp_path):
    """Qwen4 FP8 PLE tables carry a scalar weight_scale tensor that must scale decoded rows."""
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    raw_f8 = torch.full((8, 16), 100.0, dtype=torch.float32).to(torch.float8_e4m3fn)
    ws = torch.tensor([0.005], dtype=torch.bfloat16)
    st_tensors = {
        "ple.ngram_embedding.weight": raw_f8,
        "ple.ngram_embedding.weight_scale": ws,
        "ple.ngram_heads_offsets": torch.tensor([0, 4], dtype=torch.int64),
        "ple.ngram_heads_vocab_sizes": torch.tensor([4, 4], dtype=torch.int64),
        "ple.layer_multipliers": torch.tensor([1, 3], dtype=torch.int64),
    }
    header = {}
    chunks = []
    off = 0
    dt_map = {torch.float8_e4m3fn: "F8_E4M3", torch.bfloat16: "BF16", torch.int64: "I64"}
    for name in sorted(st_tensors):
        t = st_tensors[name].contiguous()
        raw = bytes(t.view(torch.uint8).numpy().tobytes())
        header[name] = {"dtype": dt_map[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(chunks))

    stc = SafetensorsCollection(str(tmp_path), load_method="python")
    try:
        cfg = _dummy_config(stc)
        ng = NGramEmbedding(
            cfg, "ple.ngram_embedding",
            ngram_size=2, heads_per_ngram=2, ple_embed_dim=32, eos_token_id=0,
            stream_from_disk=False, out_dtype=torch.float32,
        )
        ng.load(torch.device("cpu"))
        assert ng.weight_scale == pytest.approx(float(ws.float().item()))
        rows = ng.fetch_rows(torch.tensor([0, 4], dtype=torch.int64), out_dtype=torch.float32)
        expected = raw_f8[0].float() * float(ws.float().item())
        assert torch.allclose(rows[0], expected, atol=1e-5, rtol=1e-4)
        hist = torch.tensor([[0, 7, 11]], dtype=torch.int64)
        out = ng.forward_reference(hist, {}, out_dtype=torch.float32)
        assert torch.allclose(out, torch.full_like(out, expected[0].item()), atol=1e-5, rtol=1e-4)
        dec = ng._decode(raw_f8[:2], None, 2)
        assert torch.allclose(dec[0], expected, atol=1e-5, rtol=1e-4)
    finally:
        stc.close()

"""Packed FitQ 2.0 linears for RDNA4 and an explicit FP16 reference."""

from collections import Counter
import math
import os

import torch

from ...ext import exllamav3_ext as ext
from ...util.backend import gfx_arch
from .fitq2_spec import Fitq2CodeSpec, resolve_fitq2_code, validate_rotation


def _signs(words, length, rotation, device):
    if words is None:
        words = torch.empty(0, dtype=torch.int32, device=device)
    validate_rotation(rotation, length, bool(words.numel()))
    if rotation not in (1, 128):
        raise ValueError("FitQ2 WMMA supports rotation sizes 1 and 128")
    if not words.numel():
        return torch.empty(0, dtype=torch.int32, device=device)
    if words.shape != (length // 32,) or words.dtype not in (torch.int32, torch.uint32):
        raise ValueError("Expected packed 32-bit sign words")
    return words.view(torch.int32).contiguous()


def _had(x, words, *, post=False):
    if not words.numel():
        return x
    shifts = torch.arange(32, dtype=torch.int32, device=x.device)
    bits = (words.view(torch.int32)[:, None] >> shifts) & 1
    signs = (1 - 2 * bits.flatten()).half()
    y = torch.empty_like(x)
    ext.had_r_128(x, y, None if post else signs, signs if post else None, 1.0)
    return y


def _plain8_to_2d(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 3:
        tn, tk, _ = t.shape
        return t.unflatten(2, (16, 16)).permute(0, 2, 1, 3).reshape(tn * 16, tk * 16).contiguous()
    return t


def pack_plain8_tiled(q_nk: torch.Tensor) -> torch.Tensor:
    """Pack 2D uint8 [N, K] plain8 weights into coalesced N-major 3D [N/16, K/16, 256] WMMA tiles."""
    if q_nk.ndim != 2 or q_nk.dtype != torch.uint8:
        raise ValueError("pack_plain8_tiled requires 2D uint8 [N, K]")
    n, k = q_nk.shape
    if n % 16 or k % 16:
        raise ValueError("pack_plain8_tiled requires N and K divisible by 16")
    return q_nk.contiguous().view(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256).contiguous()


class LinearFITQ2(torch.nn.Module):
    """Inference-only projection from K inputs to N outputs.

    Supply contiguous packed sign words for each 128-point rotation, or None
    with rotation size 1. The optional prefill high plane uses the same tile
    layout as the low plane. Its indices select 128-wide blocks along K.
    """

    quant_type = "fitq2"

    def __init__(self, streams_or_q, s_row, sign_in, out_signs, code, unit=None,
                 rot_in=128, rot_out=128, bias=None, out_dtype=torch.half, key=None,
                 allow_split=None):
        super().__init__()
        self.code = resolve_fitq2_code(code.code_id if isinstance(code, Fitq2CodeSpec) else code)
        device = streams_or_q.device
        self._is_plain8_tiled = False
        if self.code.words:
            if (streams_or_q.ndim != 3 or streams_or_q.dtype not in (torch.int16, torch.int32, torch.uint32)
                    or streams_or_q.size(2) * streams_or_q.element_size() != self.code.words * 4):
                raise ValueError("Invalid FitQ2 stream shape or dtype")
            k, n = (d * 16 for d in streams_or_q.shape[:2])
        else:
            if streams_or_q.dtype != torch.uint8 or unit not in (None, 1):
                raise ValueError("plain8 requires uint8 [N,K] or [N/16,K/16,256] and unit 1")
            if streams_or_q.ndim == 2:
                n, k = streams_or_q.shape
            elif streams_or_q.ndim == 3 and streams_or_q.size(2) == 256:
                n, k = streams_or_q.size(0) * 16, streams_or_q.size(1) * 16
                self._is_plain8_tiled = True
            else:
                raise ValueError("plain8 requires uint8 [N,K] or [N/16,K/16,256] and unit 1")
        self.unit = (self.code.unit_f32 or 1.0) if unit is None else float(unit)
        if not math.isfinite(self.unit) or self.unit <= 0:
            raise ValueError("Expected a positive finite unit")
        if not n or not k or n % 128 or k % 128:
            raise ValueError("FitQ2 WMMA requires N and K divisible by 128")
        if s_row.shape != (n,) or s_row.dtype not in (torch.float16, torch.float32):
            raise ValueError("Expected floating point s_row[N]")
        if out_dtype is None:
            out_dtype = torch.half
        if out_dtype not in (torch.float16, torch.float32) or (bias is not None and bias.shape != (n,)):
            raise ValueError("Invalid output dtype or bias shape")
        self.in_features, self.out_features = k, n
        self.rot_in, self.rot_out = rot_in, rot_out
        self.out_dtype = out_dtype
        self.allow_split = allow_split
        self.key = key
        self.bc = None
        streams_or_q = streams_or_q.contiguous()
        if streams_or_q.data_ptr() % 16:
            streams_or_q = streams_or_q.clone()
        self.register_buffer("streams_or_q", streams_or_q)
        self.register_buffer("s_row", s_row.float().contiguous())
        self.register_buffer("sign_in", _signs(sign_in, k, rot_in, device))
        self.register_buffer("out_signs", _signs(out_signs, n, rot_out, device))
        self.register_buffer("bias", bias)
        if any(t.device != device for t in self.buffers()):
            raise ValueError("FitQ2 buffers must be on the same device")
        self.dispatch_counts = Counter()
        self._gemv_plans = None

    def _apply(self, fn, recurse=True):
        orig_s_row = self.s_row
        self._gemv_plans = None
        out = super()._apply(fn, recurse)
        if orig_s_row is not None and self.s_row is not None and self.s_row.dtype != torch.float32:
            if orig_s_row.is_meta and not self.s_row.is_meta:
                self.s_row = self.s_row.to(dtype=torch.float32)
            else:
                self.s_row = orig_s_row.to(device=self.s_row.device, dtype=torch.float32)
        return out

    def storage_bytes(self) -> int:
        total = 0
        for name in ("streams_or_q", "s_row", "out_signs", "bias"):
            t = getattr(self, name, None)
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def unload(self):
        self._gemv_plans = None
        self.streams_or_q = None
        self.s_row = None
        self.sign_in = None
        self.out_signs = None
        self.bias = None

    def get_bias_tensor(self):
        return self.bias

    def reconstruct_columns(self, cols: torch.Tensor, out: torch.Tensor):
        """Reconstruct unrotated FP16 weight columns [K, len(cols)] into out (used by SparseHead)."""
        dev = self.s_row.device
        cols = cols.to(device=dev, dtype=torch.long)
        n_total, k = self.out_features, self.in_features
        override = self.unit if self.code.words else 0.0
        chunk_n = 8192
        for n0 in range(0, n_total, chunk_n):
            n1 = min(n0 + chunk_n, n_total)
            mask = (cols >= n0) & (cols < n1)
            idx = mask.nonzero(as_tuple=False).squeeze(1)
            if not idx.numel():
                continue
            cn = n1 - n0
            if self.code.words:
                src_slice = self.streams_or_q[:, n0 // 16:n1 // 16, :].contiguous()
            elif self._is_plain8_tiled:
                src_slice = _plain8_to_2d(self.streams_or_q[n0 // 16:n1 // 16, :, :])
            else:
                src_slice = self.streams_or_q[n0:n1, :].contiguous()
            w_rot = torch.empty((cn, k), dtype=torch.half, device=dev)
            ext.fitq2_reconstruct_rotated_fp16(src_slice, self.s_row[n0:n1], w_rot, self.code.code_id, override)
            out_sgn = self.out_signs[n0 // 32:n1 // 32] if self.out_signs.numel() else self.out_signs
            w_out = _had(w_rot.T.contiguous(), out_sgn, post=True)
            sel = w_out.index_select(1, cols.index_select(0, idx) - n0)
            sel = _had(sel.T.contiguous(), self.sign_in, post=True).T
            out.index_copy_(1, idx, sel)

    def _reference(self, xh, out_dtype=None):
        w = xh.new_empty((self.out_features, self.in_features))
        override = self.unit if self.code.words else 0.0
        src = _plain8_to_2d(self.streams_or_q) if self._is_plain8_tiled else self.streams_or_q
        ext.fitq2_reconstruct_rotated_fp16(src, self.s_row, w, self.code.code_id, override)
        # Native [N,K] reconstruction, NT GEMM via the transposed view.
        y = torch.mm(xh, w.T)
        return _had(y, self.out_signs, post=True).to(out_dtype or self.out_dtype)

    def forward(self, x, params=None, out_dtype=None, *, hb_idx=None):
        return forward_fitq2_batch([self], x, hb_idx=hb_idx, out_dtypes=[out_dtype])[0]


def _resolve_out_dtypes(linears, out_dtypes):
    if out_dtypes is None:
        return [a.out_dtype for a in linears]
    if len(out_dtypes) != len(linears):
        raise ValueError("out_dtypes must match linears length")
    resolved = []
    for a, dt in zip(linears, out_dtypes):
        target = a.out_dtype if dt is None else dt
        if target not in (torch.float16, torch.float32):
            raise ValueError(f"Unsupported FitQ2 output dtype {target}")
        resolved.append(target)
    return resolved


def fitq2_a16_min_bits() -> float:
    threshold = float(os.environ.get("EXL3_FITQ2_A16_MIN_BITS", "5"))
    if not math.isfinite(threshold):
        raise ValueError("EXL3_FITQ2_A16_MIN_BITS must be finite")
    return threshold


def _get_gemv_plan(linears, dtypes, threshold):
    first = linears[0]
    plans = first._gemv_plans
    if plans is None:
        plans = first._gemv_plans = {}
    key = (
        tuple((id(a), a.streams_or_q.data_ptr(), a.s_row.data_ptr(), a.out_signs.data_ptr(),
               a.sign_in.data_ptr(), a.allow_split)
              for a in linears),
        tuple(dtypes),
        threshold,
    )
    plan = plans.get(key)
    if plan is None:
        plan = ext.Fitq2GemvPlan(
            [a.streams_or_q for a in linears],
            [a.s_row for a in linears],
            [a.out_signs for a in linears],
            first.sign_in,
            [a.code.code_id for a in linears],
            [a.unit for a in linears],
            [(a.code.bits >= threshold if a.allow_split is None else bool(a.allow_split)) for a in linears],
            [dt == torch.float32 for dt in dtypes],
        )
        plans[key] = plan
    return plan


def _decode(linears, x, dtypes):
    threshold = fitq2_a16_min_bits()
    if len(linears) <= 16:
        return _get_gemv_plan(linears, dtypes, threshold).run(x)
    outputs = []
    for start in range(0, len(linears), 16):
        outputs.extend(_get_gemv_plan(linears[start:start + 16], dtypes[start:start + 16], threshold).run(x))
    return outputs


def _prefill(linears, x, hb_idx, dtypes):
    m, k = x.shape
    cap = min(int(os.environ.get("EXL3_FITQ2_SLICE_BYTES", 32 << 20)), 32 << 20)
    width = min(cap // (128 * k) * 128, max(a.out_features for a in linears))
    if width <= 0:
        raise ValueError("FitQ2 slice budget must hold at least 128 columns")
    tile = x.new_empty(((m + 15) // 16, k // 16, 256), dtype=torch.int8)
    high = torch.empty_like(tile) if hb_idx is not None else None
    sx, cs = x.new_empty((2, m), dtype=torch.float32).unbind()
    ext.fitq2_rot_quant_tile_i8(x, linears[0].sign_in, tile, sx, cs, high, hb_idx)
    slab = None if all(a._is_plain8_tiled for a in linears) else x.new_empty(k * width, dtype=torch.uint8)
    outputs = []
    for a, dt in zip(linears, dtypes):
        y = x.new_empty((m, a.out_features), dtype=dt)
        for start in range(0, a.out_features, width):
            end = min(start + width, a.out_features)
            if a._is_plain8_tiled:
                w = a.streams_or_q[start // 16:end // 16].transpose(0, 1).contiguous()
            else:
                w = slab[:k * (end - start)].view(k // 16, (end - start) // 16, 256)
                ext.fitq2_decode_u8_slice(a.streams_or_q, w, a.code.code_id, start)
            dest = y if width >= a.out_features else y.new_empty((m, end - start))
            ext.fitq2_igemm_tiled(w, tile, sx, cs, a.s_row[start:end], a.out_signs[start // 32:end // 32],
                                  dest, a.unit, a.code.centre, high, hb_idx)
            if dest is not y:
                y[:, start:end].copy_(dest)
        outputs.append(y)
    return outputs


def _fitq2_mode_and_check(x):
    mode = os.environ.get("EXL3_FITQ2_MODE", "auto").lower()
    if mode not in ("auto", "int8", "a16"):
        raise ValueError(f"Unknown EXL3_FITQ2_MODE {mode!r}")
    if mode == "a16":
        if os.environ.get("EXL3_FITQ2_STRICT_INT8") == "1":
            raise RuntimeError("EXL3_FITQ2_STRICT_INT8 forbids A16 reconstruction")
        return "a16"
    if not (x.is_cuda and getattr(ext, "HAS_FITQ2_ROCM_WMMA", False) and gfx_arch(x.device).startswith("gfx12")):
        raise RuntimeError("FitQ2 int8 requires gfx12 ROCm WMMA. Select a16 explicitly for verification.")
    return "int8"


def forward_fitq2_batch(linears, x, *, hb_idx=None, out_dtypes=None):
    """Apply matrices sharing one signed input, preserving all leading dimensions.

    Pass the same sign tensor to avoid comparing its contents across projections.
    For prefill, hb_idx is a device int32 vector of unique indices in [0, K/128).
    """
    if not linears:
        return []
    first = linears[0]
    if x.ndim < 1 or not x.numel() or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected nonempty FP16 or FP32 activations")
    for a in linears:
        if a.in_features != x.size(-1) or a.s_row.device != x.device:
            raise ValueError("Mismatched FitQ2 input shape or device")
        if a.sign_in.data_ptr() != first.sign_in.data_ptr() and not torch.equal(a.sign_in, first.sign_in):
            raise ValueError("Fused FitQ2 matrices must share input signs")
    dtypes = _resolve_out_dtypes(linears, out_dtypes)
    mode = _fitq2_mode_and_check(x)
    rows = x.reshape(-1, x.size(-1)).contiguous()
    if mode == "a16":
        xh = _had(rows.half(), first.sign_in)
        results = [a._reference(xh, dt) for a, dt in zip(linears, dtypes)]
    else:
        results = _decode(linears, rows, dtypes) if len(rows) <= 64 else _prefill(linears, rows, hb_idx, dtypes)
    for i, (a, y) in enumerate(zip(linears, results)):
        if a.bias is not None:
            y.add_(a.bias)
        results[i] = y.view(*x.shape[:-1], a.out_features)
        a.dispatch_counts[mode] += 1
    return results


def can_fuse_fitq2_linears(linears, params=None) -> bool:
    """True when ExLlamaV3 Linear wrappers can run directly through FitQ2 batch dispatch."""
    if not linears:
        return False
    if params and ("capture" in params or "capture_sens" in params):
        return False
    first = linears[0]
    if first is None or first.quant_type != "fitq2" or first.inner is None:
        return False
    first_sign = first.inner.sign_in
    sign_numel = first_sign.numel()
    sign_ptr = first_sign.data_ptr()
    in_f = first.in_features
    for l in linears:
        if (
            l is None or l.quant_type != "fitq2" or l.inner is None or
            l.in_features != in_f or l.in_features != l.in_features_unpadded or
            (l.trim_padded_out and l.out_features != l.out_features_unpadded) or
            l.lora_a_tensors or l.pre_scale != 1.0 or l.post_scale != 1.0 or l.softcap != 0.0
        ):
            return False
        lsign = l.inner.sign_in
        if lsign.numel() != sign_numel or (sign_numel and lsign.data_ptr() != sign_ptr):
            return False
    return True


@torch.inference_mode()
def quantize_model_linears_plain8(model, *, allow_split: bool = False) -> int:
    """Convert eligible FP16/BF16 Linear layers in `model` on-the-fly to FitQ 2.0 `plain8` Int8 WMMA.

    Designed for small draft models (e.g. DFlash2) on gfx12 ROCm: halves linear weight traffic,
    enables fused Q+K+V and gate+up Fitq2GemvPlan launches, and stays compatible with HIP graph capture.
    """
    from ..linear import Linear
    from .fp16 import LinearFP16

    if not getattr(ext, "HAS_FITQ2_ROCM_WMMA", False):
        return 0

    converted = 0
    seen = set()

    def walk(mod):
        nonlocal converted
        if mod is None or id(mod) in seen:
            return
        seen.add(id(mod))
        if isinstance(mod, Linear) and isinstance(mod.inner, LinearFP16) and mod.quant_type == "fp16":
            w_kn = mod.inner.weight
            if (
                w_kn is not None and w_kn.is_cuda and gfx_arch(w_kn.device).startswith("gfx12") and
                mod.inner._pinned_store is None and
                mod.in_features == mod.in_features_unpadded and
                mod.out_features == mod.out_features_unpadded and
                mod.in_features % 128 == 0 and mod.out_features % 128 == 0 and
                mod.pre_scale == 1.0 and mod.post_scale == 1.0 and mod.softcap == 0.0 and
                not mod.lora_a_tensors
            ):
                w_nk = w_kn.T.float()
                s_row = w_nk.abs().amax(dim=1).clamp(min=1e-7) / 127.0
                q_u8 = pack_plain8_tiled(
                    (torch.round(w_nk / s_row[:, None]).clamp(-127, 127).to(torch.int16) + 128).to(torch.uint8)
                )
                bias = mod.inner.bias
                mod.inner = LinearFITQ2(
                    q_u8, s_row, None, None, "plain8", unit=1, rot_in=1, rot_out=1,
                    bias=bias, out_dtype=mod.out_dtype or torch.half, key=mod.key,
                    allow_split=allow_split,
                )
                mod.quant_type = "fitq2"
                converted += 1
            return

        before = converted
        for child in getattr(mod, "modules", ()):
            walk(child)
        # Clear any FP16-compiled C++ fast-path handles on parent containers if children were quantized
        if converted > before:
            if getattr(mod, "bc", None) is not None:
                mod.bc = None
            if isinstance(getattr(mod, "bc_attn", None), dict) and mod.bc_attn:
                mod.bc_attn.clear()
            if isinstance(getattr(mod, "multi_gu", None), list):
                mod.multi_gu = [None] * len(mod.multi_gu)

    for m in getattr(model, "modules", ()):
        walk(m)
    return converted


@torch.inference_mode()
def predecode_dense_core_fitq2_to_plain8_tiled(model) -> int:
    """Pre-decode dense core fq6 FitQ 2.0 linears (GDN/Attn) into bit-exact coalesced plain8_tiled.

    Skips BlockSparseMLP (routed and shared experts), lm_head, and oversized projections (>32M weights),
    and requires >= 3.5 GiB free VRAM on the target device. Controlled by EXL3_FITQ2_CORE_PLAIN8 (default "0")
    and EXL3_FITQ2_CORE_PLAIN8_SPLIT (default "1").
    """
    if os.environ.get("EXL3_FITQ2_CORE_PLAIN8", "0").strip().lower() in ("0", "false", "no", "off"):
        return 0
    if not getattr(ext, "HAS_FITQ2_ROCM_WMMA", False):
        return 0

    from ..block_sparse_mlp import BlockSparseMLP
    from ..linear import Linear

    allow_split = os.environ.get("EXL3_FITQ2_CORE_PLAIN8_SPLIT", "1").strip().lower() not in ("0", "false", "no", "off")
    logit_idx = getattr(model, "logit_layer_idx", None)

    candidates = []
    visited_fitq2 = []
    seen = set()

    def walk(mod):
        if mod is None or id(mod) in seen:
            return
        seen.add(id(mod))
        if isinstance(mod, BlockSparseMLP):
            return
        key = getattr(mod, "key", None) or ""
        if "lm_head" in key or getattr(mod, "caps", {}).get("logits_output"):
            return
        if isinstance(mod, Linear):
            inner = mod.inner
            if mod.quant_type == "fitq2" and isinstance(inner, LinearFITQ2):
                visited_fitq2.append(inner)
                src = inner.streams_or_q
                if (
                    src is not None and src.is_cuda and gfx_arch(src.device).startswith("gfx12") and
                    inner.code.words > 0 and inner.code.code_id == 1046 and
                    mod.in_features * mod.out_features <= 32_000_000
                ):
                    centre_shift = int(round(128.0 - inner.code.centre))
                    if abs(inner.code.centre + centre_shift - 128.0) < 1e-6:
                        candidates.append((mod, centre_shift))
            return
        for child in getattr(mod, "modules", ()):
            walk(child)

    for idx, top_mod in enumerate(getattr(model, "modules", ())):
        if idx == logit_idx:
            continue
        walk(top_mod)

    if not candidates:
        return 0

    # Drop any cached GEMV plans (e.g. from autosplit measuring forwards) so replaced tensors free immediately
    for inner in visited_fitq2:
        inner._gemv_plans = None

    min_free_start = int(3.5 * (1 << 30))
    min_free_floor = int(2.5 * (1 << 30))
    dev_budget: dict[torch.device, int | None] = {}
    converted = 0

    for mod, centre_shift in candidates:
        inner = mod.inner
        dev = inner.streams_or_q.device
        if dev not in dev_budget:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            if free_bytes < min_free_start:
                torch.cuda.empty_cache()
                free_bytes, _ = torch.cuda.mem_get_info(dev)
            dev_budget[dev] = free_bytes if free_bytes >= min_free_start else None

        remaining = dev_budget[dev]
        if remaining is None:
            continue

        k, n = inner.in_features, inner.out_features
        old_bytes = inner.streams_or_q.numel() * inner.streams_or_q.element_size()
        delta_bytes = max(0, k * n - old_bytes)
        if remaining - delta_bytes < min_free_floor:
            dev_budget[dev] = None
            continue

        w_k_major = torch.empty((k // 16, n // 16, 256), dtype=torch.uint8, device=dev)
        ext.fitq2_decode_u8_slice(inner.streams_or_q, w_k_major, inner.code.code_id, 0)
        w_k_major.add_(centre_shift)
        w_u8 = w_k_major.transpose(0, 1).contiguous()
        del w_k_major
        s_row_new = (inner.s_row.float() * inner.unit).contiguous()
        mod.inner = LinearFITQ2(
            w_u8,
            s_row_new,
            inner.sign_in,
            inner.out_signs,
            "plain8",
            unit=1,
            rot_in=inner.rot_in,
            rot_out=inner.rot_out,
            bias=inner.bias,
            out_dtype=inner.out_dtype,
            key=inner.key,
            allow_split=allow_split,
        )
        inner.unload()
        del inner, w_u8, s_row_new
        dev_budget[dev] = remaining - delta_bytes
        converted += 1

    return converted

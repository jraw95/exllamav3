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


class LinearFITQ2(torch.nn.Module):
    """Inference-only projection from K inputs to N outputs.

    Supply contiguous packed sign words for each 128-point rotation, or None
    with rotation size 1. The optional prefill high plane uses the same tile
    layout as the low plane. Its indices select 128-wide blocks along K.
    """

    quant_type = "fitq2"

    def __init__(self, streams_or_q, s_row, sign_in, out_signs, code, unit=None,
                 rot_in=128, rot_out=128, bias=None, out_dtype=torch.half, key=None):
        super().__init__()
        self.code = resolve_fitq2_code(code.code_id if isinstance(code, Fitq2CodeSpec) else code)
        device = streams_or_q.device
        if self.code.words:
            if (streams_or_q.ndim != 3 or streams_or_q.dtype not in (torch.int16, torch.int32, torch.uint32)
                    or streams_or_q.size(2) * streams_or_q.element_size() != self.code.words * 4):
                raise ValueError("Invalid FitQ2 stream shape or dtype")
            k, n = (d * 16 for d in streams_or_q.shape[:2])
        else:
            if streams_or_q.ndim != 2 or streams_or_q.dtype != torch.uint8 or unit not in (None, 1):
                raise ValueError("plain8 requires uint8 [N,K] and unit 1")
            n, k = streams_or_q.shape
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
        ext.fitq2_reconstruct_rotated_fp16(self.streams_or_q, self.s_row, w, self.code.code_id, override)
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


_DECODE_SCRATCH: dict[torch.device, dict] = {}


def _get_decode_planes(device: torch.device, m: int, k: int):
    buf = _DECODE_SCRATCH.setdefault(device, {})
    need_mk = m * k
    need_mb = m * (k // 128)
    if buf.get("mk", 0) < need_mk:
        buf["hi"] = torch.empty(need_mk, dtype=torch.int8, device=device)
        buf["lo"] = torch.empty(need_mk, dtype=torch.uint8, device=device)
        buf["q8"] = torch.empty(need_mk, dtype=torch.int8, device=device)
        buf["mk"] = need_mk
    if buf.get("mb", 0) < need_mb:
        buf["stats"] = torch.empty((3, need_mb), dtype=torch.float32, device=device)
        buf["mb"] = need_mb
    hi = buf["hi"][:need_mk].view(m, k)
    lo = buf["lo"][:need_mk].view(m, k)
    q8 = buf["q8"][:need_mk].view(m, k)
    st = buf["stats"][:, :need_mb].view(3, m, k // 128)
    return hi, lo, q8, st[0], st[1], st[2]


def _get_gemv_workspace(device: torch.device, m: int, group):
    # fitq2_gemv_wmma resets every touched counts[id] to 0 before exit.
    slots = sum(a.out_features // 128 for a in group) * 2 + 512
    elems = slots * m * 128
    buf = _DECODE_SCRATCH.setdefault(device, {})
    if buf.get("parts_elems", 0) < elems:
        buf["parts"] = torch.empty(elems, dtype=torch.float32, device=device)
        buf["parts_elems"] = elems
    if buf.get("counts_slots", 0) < slots:
        buf["counts"] = torch.zeros(slots, dtype=torch.int32, device=device)
        buf["counts_slots"] = slots
    return buf["parts"], buf["counts"]


def _get_gemv_plan(linears, dtypes, threshold):
    first = linears[0]
    plans = first._gemv_plans
    if plans is None:
        plans = first._gemv_plans = {}
    key = (
        tuple((id(a), a.streams_or_q.data_ptr(), a.s_row.data_ptr(), a.out_signs.data_ptr(), a.sign_in.data_ptr())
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
            [a.code.bits >= threshold for a in linears],
            [dt == torch.float32 for dt in dtypes],
        )
        plans[key] = plan
    return plan


def _decode(linears, x, dtypes):
    threshold = float(os.environ.get("EXL3_FITQ2_A16_MIN_BITS", "5"))
    if not math.isfinite(threshold):
        raise ValueError("EXL3_FITQ2_A16_MIN_BITS must be finite")
    if len(linears) <= 16 and hasattr(ext, "Fitq2GemvPlan"):
        return _get_gemv_plan(linears, dtypes, threshold).run(x)
    m, k = x.shape
    hi, lo, q8, sx, cb16, cb8 = _get_decode_planes(x.device, m, k)
    ext.fitq2_rot_quant_decode(x, linears[0].sign_in, hi, lo, q8, sx, cb16, cb8)
    outputs = []
    for start in range(0, len(linears), 16):
        group = linears[start:start + 16]
        gdtypes = dtypes[start:start + 16]
        y = [x.new_empty((m, a.out_features), dtype=dt) for a, dt in zip(group, gdtypes)]
        parts, counts = _get_gemv_workspace(x.device, m, group)
        ext.fitq2_gemv_wmma(
            [a.streams_or_q for a in group], [a.s_row for a in group], [a.out_signs for a in group],
            [a.code.code_id for a in group], [a.unit for a in group], hi, lo, q8, sx, cb16, cb8, y,
            [a.code.bits >= threshold for a in group], parts, counts,
        )
        outputs.extend(y)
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
    slab = x.new_empty(k * width, dtype=torch.uint8)
    outputs = []
    for a, dt in zip(linears, dtypes):
        y = x.new_empty((m, a.out_features), dtype=dt)
        for start in range(0, a.out_features, width):
            end = min(start + width, a.out_features)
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


def forward_fitq2_routed_decode(linears, x, *, out_dtype=None):
    """Apply distinct matrices sharing input signs to distinct rows x[i] (1..64 rows).

    Shares a single input rotation and quantization launch across all rows, then
    dispatches each row's matrix directly into the stacked output tensor [M, N].
    """
    if not linears:
        raise ValueError("Expected at least one FitQ2 linear")
    if x.ndim != 2 or x.size(0) != len(linears) or not (1 <= x.size(0) <= 64):
        raise ValueError("Expected x of shape [len(linears), K] with 1..64 rows")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected FP16 or FP32 activations")
    first = linears[0]
    m, k = x.shape
    n = first.out_features
    target_dtype = first.out_dtype if out_dtype is None else out_dtype
    if target_dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Unsupported FitQ2 output dtype {target_dtype}")
    for a in linears:
        if a.in_features != k or a.out_features != n or a.s_row.device != x.device:
            raise ValueError("Mismatched FitQ2 routed decode shape or device")
        if a.sign_in.data_ptr() != first.sign_in.data_ptr() and not torch.equal(a.sign_in, first.sign_in):
            raise ValueError("Routed FitQ2 matrices must share input signs")
    mode = _fitq2_mode_and_check(x)
    rows = x.contiguous()
    out = x.new_empty((m, n), dtype=target_dtype)
    if mode == "a16":
        xh = _had(rows.half(), first.sign_in)
        for i, a in enumerate(linears):
            y = a._reference(xh[i:i + 1], target_dtype)
            if a.bias is not None:
                y.add_(a.bias)
            out[i:i + 1].copy_(y)
            a.dispatch_counts[mode] += 1
        return out
    hi, lo, q8, sx, cb16, cb8 = _get_decode_planes(x.device, m, k)
    ext.fitq2_rot_quant_decode(rows, first.sign_in, hi, lo, q8, sx, cb16, cb8)
    threshold = float(os.environ.get("EXL3_FITQ2_A16_MIN_BITS", "5"))
    if not math.isfinite(threshold):
        raise ValueError("EXL3_FITQ2_A16_MIN_BITS must be finite")
    parts, counts = _get_gemv_workspace(x.device, 1, [first])
    for i, a in enumerate(linears):
        yi = out[i:i + 1]
        ext.fitq2_gemv_wmma(
            [a.streams_or_q], [a.s_row], [a.out_signs],
            [a.code.code_id], [a.unit],
            hi[i:i + 1], lo[i:i + 1], q8[i:i + 1], sx[i:i + 1], cb16[i:i + 1], cb8[i:i + 1],
            [yi], [a.code.bits >= threshold], parts, counts,
        )
        if a.bias is not None:
            yi.add_(a.bias)
        a.dispatch_counts[mode] += 1
    return out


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

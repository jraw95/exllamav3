from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import logging
import os
import weakref
import torch

from ..ext import exllamav3_ext as ext
from ..modules.hyperconnections import hc_flush
from ..modules.linear import runtime_lora_epoch
from ..util.backend import gfx_arch
from ..util.tensor import g_tensor_cache

logger = logging.getLogger(__name__)


def _is_gfx12_rocm() -> bool:
    if getattr(torch.version, "hip", None) is None:
        return False
    try:
        return torch.cuda.is_available() and gfx_arch(torch.device("cuda")).startswith("gfx12")
    except Exception:
        return False


def is_draft_graph_enabled() -> bool:
    """Switch for DFlash/DFlash2 draft forward HIP/CUDA Graph capture (default on for gfx12 ROCm)."""
    v = os.environ.get("EXL3_ROCM_DRAFT_GRAPH")
    if v is not None:
        return v not in ("", "0", "false", "False")
    return _is_gfx12_rocm()


def is_target_graph_enabled() -> bool:
    """Opt-in switch for segmented target GDN+MoE+GR HIP/CUDA Graph capture (default off)."""
    v = os.environ.get("EXL3_ROCM_TARGET_GRAPH", "0")
    return v not in ("", "0", "false", "False")


def _fitq2_mode_key() -> tuple[str, str, str]:
    return (
        os.environ.get("EXL3_FITQ2_MODE", "auto").lower(),
        os.environ.get("EXL3_FITQ2_STRICT_INT8", "0"),
        os.environ.get("EXL3_FITQ2_A16_MIN_BITS", "5"),
    )


def _moe_scratch_epoch(dev_idx: int) -> int:
    fn = getattr(ext, "fitq2_moe_scratch_epoch", None)
    return int(fn(dev_idx)) if fn is not None else 0


def exl3_graphs_enabled() -> bool:
    """Mirror graph.cu EXL3_GRAPHS semantics (ROCm: off unless 1*; CUDA: on unless 0*)."""
    v = os.environ.get("EXL3_GRAPHS")
    if getattr(torch.version, "hip", None) is not None:
        return v is not None and v.startswith("1")
    return not (v is not None and v.startswith("0"))


def _make_graph_capture_ctx(graph: torch.cuda.CUDAGraph, pool, stream: torch.cuda.Stream):
    try:
        return torch.cuda.graph(graph, pool = pool, stream = stream, capture_error_mode = "thread_local")
    except TypeError:
        return torch.cuda.graph(graph, pool = pool, stream = stream)


def _snapshot_dynamic_scratch_ptrs(device: torch.device) -> tuple[tuple[tuple, int], ...]:
    return tuple(
        (k, v.data_ptr())
        for k, (_, v) in g_tensor_cache.cache.items()
        if k[0] == device and k[1] is None
    )


def _dynamic_scratch_valid(items: tuple[tuple[tuple, int], ...]) -> bool:
    if not items:
        return True
    cache = g_tensor_cache.cache
    for k, ptr in items:
        ent = cache.get(k)
        if ent is None or ent[1].data_ptr() != ptr:
            return False
    return True


def _collect_fitq2_inners(model, start_idx: int, end_idx: int) -> list:
    from ..modules.quant.fitq2 import LinearFITQ2
    found = []
    seen = set()

    def _add(obj):
        if isinstance(obj, LinearFITQ2):
            oid = id(obj)
            if oid not in seen:
                seen.add(oid)
                found.append(obj)

    for i in range(start_idx, end_idx):
        mod, _, _ = model.fwd_modules[i]
        for sm in mod:
            _add(getattr(sm, "inner", None))
            ups = getattr(sm, "ups", None)
            if ups:
                for u in ups:
                    _add(getattr(u, "inner", None))
            sh = getattr(sm, "shared_experts", None)
            if sh is not None:
                sh_ups = getattr(sh, "ups", None)
                if sh_ups:
                    for u in sh_ups:
                        _add(getattr(u, "inner", None))
    return found


def _snapshot_dispatch_counts(inners: list) -> list[dict]:
    return [dict(inner.dispatch_counts) for inner in inners]


def _restore_dispatch_counts(inners: list, snap: list[dict]):
    for inner, prev in zip(inners, snap):
        inner.dispatch_counts.clear()
        inner.dispatch_counts.update(prev)


def _diff_dispatch_counts(inners: list, snap: list[dict]) -> tuple[tuple[object, str, int], ...]:
    deltas = []
    for inner, prev in zip(inners, snap):
        cur = inner.dispatch_counts
        for mode, cnt in cur.items():
            d = cnt - prev.get(mode, 0)
            if d > 0:
                deltas.append((inner, mode, d))
    return tuple(deltas)


def _copy_to_static(dst: torch.Tensor, src: torch.Tensor):
    if src.device == dst.device:
        dst.copy_(src)
    else:
        dst.copy_(src, non_blocking = src.is_pinned())


def _alloc_static(src, device: torch.device) -> torch.Tensor | None:
    if not isinstance(src, torch.Tensor):
        return None
    dst = torch.empty(src.shape, dtype = src.dtype, device = device)
    _copy_to_static(dst, src)
    return dst


def _collect_swa_and_check_modules(model, start_idx: int, end_idx: int, device: torch.device):
    """Verify fwd_modules[start_idx:end_idx] live on `device` with no uncapturable modules."""
    from ..modules.sliding_attn import SlidingAttention
    from ..modules.ple import PLELayer
    from ..modules.gated_delta_net import GatedDeltaNet
    from ..modules.short_conv import ShortConv
    from ..modules.mamba2 import Mamba2

    forbidden = (PLELayer, GatedDeltaNet, ShortConv, Mamba2)
    swa_layers = []
    seen_swa = set()

    for i in range(start_idx, end_idx):
        mod, instance, _ = model.fwd_modules[i]
        for sm in mod:
            if isinstance(sm, forbidden):
                return None
            if getattr(sm, "qsa_indexer", None) is not None:
                return None
            sm_dev = getattr(sm, "device", None)
            if sm_dev is not None and sm_dev.type == "cuda" and sm_dev != device:
                return None
            if isinstance(sm, SlidingAttention):
                key = (id(sm), instance)
                if key not in seen_swa:
                    seen_swa.add(key)
                    swa_layers.append((sm, instance))
    return swa_layers


def _get_swa_state_tensors(swa_mod, instance: int, rsg: list):
    layer_instance = (swa_mod.layer_idx, instance)
    if rsg[0].exported:
        rsl = swa_mod.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
    else:
        rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
    return rsl.get_state_tensors()


@dataclass
class _DraftGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_x: torch.Tensor
    static_block_table: torch.Tensor | None
    static_cache_seqlens: torch.Tensor | None
    static_positions: torch.Tensor | None
    positions_aliases_seqlens: bool
    static_swa: dict[int, tuple[torch.Tensor, torch.Tensor]]
    swa_bt_ptrs: dict[int, int]
    swa_layers: list
    swa_state_ptrs: tuple[tuple[int, int], ...]
    scratch_ptrs: tuple[tuple[tuple, int], ...]
    dispatch_deltas: tuple[tuple[object, str, int], ...]
    static_out: torch.Tensor


class DraftHipGraphCache:
    """Private-pool HIP/CUDA Graph cache for DFlash/DFlash2 GPU body (fwd_modules[1:end])."""

    def __init__(self, warmup_steps: int = 3, max_entries: int = 32, force_enable: bool = False):
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_entries = max(1, int(max_entries))
        self.force_enable = bool(force_enable)
        self._pools: dict[int, object] = {}
        self._capture_streams: dict[int, torch.cuda.Stream] = {}
        self._entries: OrderedDict[tuple, _DraftGraphEntry] = OrderedDict()
        self._warmups: dict[tuple, int] = {}
        self._failed: set[tuple] = set()
        self._module_checks: dict[tuple, tuple[object, tuple[int, int], list | None]] = {}
        self._last_gen: int = g_tensor_cache.gen
        self._last_lora_epoch: int = runtime_lora_epoch()
        self.stats = {
            "hits": 0,
            "captures": 0,
            "warmups": 0,
            "declines": 0,
            "fallbacks": 0,
            "invalidations": 0,
        }

    def clear(self):
        self._entries.clear()
        self._warmups.clear()
        self._failed.clear()
        self._module_checks.clear()

    def _get_swa_layers(self, model, start_idx: int, end_idx: int, device: torch.device):
        mkey = (id(model), start_idx, end_idx, device.index)
        sig = (id(model.fwd_modules), len(model.fwd_modules))
        cached = self._module_checks.get(mkey)
        if cached is not None:
            ref, prev_sig, swa_layers = cached
            if (ref is None or ref() is model) and prev_sig == sig:
                return swa_layers
        swa_layers = _collect_swa_and_check_modules(model, start_idx, end_idx, device)
        if len(self._module_checks) >= self.max_entries:
            self._module_checks.clear()
        try:
            ref = weakref.ref(model, lambda _r, k = mkey: self._module_checks.pop(k, None))
        except TypeError:
            ref = None
        self._module_checks[mkey] = (ref, sig, swa_layers)
        return swa_layers

    def _get_pool(self, device: torch.device):
        idx = device.index
        pool = self._pools.get(idx)
        if pool is None:
            with torch.cuda.device(device):
                pool = torch.cuda.graph_pool_handle()
            self._pools[idx] = pool
        return pool

    def _get_capture_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index
        stream = self._capture_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device = device)
            self._capture_streams[idx] = stream
        return stream

    def _sync_epochs(self):
        cur_gen = g_tensor_cache.gen
        cur_lora = runtime_lora_epoch()
        if cur_gen != self._last_gen or cur_lora != self._last_lora_epoch:
            if self._entries:
                self.stats["invalidations"] += len(self._entries)
            self.clear()
            self._last_gen = cur_gen
            self._last_lora_epoch = cur_lora

    def _make_key(
        self,
        x: torch.Tensor,
        params: dict,
        start_idx: int,
        end_idx: int,
    ) -> tuple:
        bsz, seqlen = int(x.shape[0]), int(x.shape[1])
        block_table = params.get("block_table")
        block_table_cols = int(block_table.shape[1]) if isinstance(block_table, torch.Tensor) and block_table.dim() >= 2 else 0
        cache = params.get("cache")
        cache_id = (id(cache), getattr(cache, "cache_id", 0)) if cache is not None else (0, 0)
        rsg = params.get("recurrent_states")
        rsg_cache_id = id(rsg[0].cache) if rsg else 0
        cache_seqlens = params.get("cache_seqlens")
        positions = params.get("positions")
        return (
            bsz,
            seqlen,
            block_table_cols,
            cache_id,
            g_tensor_cache.gen,
            x.device.index,
            runtime_lora_epoch(),
            x.dtype,
            start_idx,
            end_idx,
            bool(params.get("causal", True)),
            bool(params.get("use_lora", True)),
            positions is not None,
            positions is cache_seqlens,
            rsg_cache_id,
            _fitq2_mode_key(),
        )

    def _can_use(self, model, x: torch.Tensor, params: dict, start_idx: int, end_idx: int):
        if not self.force_enable and not is_draft_graph_enabled():
            return None
        if exl3_graphs_enabled():
            self.stats["declines"] += 1
            return None
        if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dim() != 3:
            self.stats["declines"] += 1
            return None
        _, seqlen, _ = x.shape
        if seqlen < 1 or seqlen > 16:
            self.stats["declines"] += 1
            return None
        if getattr(model, "loaded_tp", False):
            self.stats["declines"] += 1
            return None
        attn_mode = params.get("attn_mode")
        if attn_mode is not None and attn_mode != "flash_attn":
            self.stats["declines"] += 1
            return None
        if (
            params.get("non_causal_spans")
            or params.get("position_ids") is not None
            or params.get("inv_freq") is not None
            or params.get("position", 0) != 0
            or params.get("capture")
            or params.get("capture_sens")
            or params.get("autosplit_measure")
            or params.get("recurrent_history")
        ):
            self.stats["declines"] += 1
            return None
        swa_layers = self._get_swa_layers(model, start_idx, end_idx, x.device)
        if swa_layers is None:
            self.stats["declines"] += 1
            return None
        if swa_layers and not params.get("recurrent_states"):
            self.stats["declines"] += 1
            return None
        return swa_layers

    def _run_eager_swa_prep(
        self,
        swa_layers: list,
        rsg: list,
        seqlen: int,
        static_swa: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        swa_bt_ptrs: dict[int, int] | None = None,
    ) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, int], tuple[tuple[int, int], ...]]:
        """Run SlidingAttention._decode_state_prep eagerly and copy into private static GPU buffers."""
        if not swa_layers:
            return {}, {}, ()
        prep_params = {}
        out_swa = static_swa if static_swa is not None else {}
        bt_ptrs = swa_bt_ptrs if swa_bt_ptrs is not None else {}
        state_ptrs = []
        for swa_mod, instance in swa_layers:
            k_states, v_states = _get_swa_state_tensors(swa_mod, instance, rsg)
            state_ptrs.append((k_states.data_ptr(), v_states.data_ptr()))
            bt, swa_seqlens = swa_mod._decode_state_prep(rsg, k_states, v_states, seqlen, prep_params)
            sid = id(swa_mod)
            pair = out_swa.get(sid)
            bt_ptr = bt.data_ptr()
            if pair is None:
                # Fresh standalone allocations guarantee 16-byte alignment for BC_Attention
                s_bt = torch.empty_like(bt)
                s_sl = torch.empty_like(swa_seqlens)
                out_swa[sid] = (s_bt, s_sl)
                _copy_to_static(s_bt, bt)
                bt_ptrs[sid] = bt_ptr
            else:
                s_bt, s_sl = pair
                if bt_ptrs.get(sid) != bt_ptr:
                    _copy_to_static(s_bt, bt)
                    bt_ptrs[sid] = bt_ptr
            _copy_to_static(s_sl, swa_seqlens)
        return out_swa, bt_ptrs, tuple(state_ptrs)

    def _build_graph_params(
        self,
        params: dict,
        device: torch.device,
        static_block_table: torch.Tensor | None,
        static_cache_seqlens: torch.Tensor | None,
        static_positions: torch.Tensor | None,
        static_swa: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict:
        gp = {}
        for k, v in params.items():
            if k in ("dev_cache", "_swa_prepped", "resid_defer", "resid_pending", "_gr_export_next", "hc_pending"):
                continue
            gp[k] = v
        dev_cache = {}
        if static_block_table is not None:
            gp["block_table"] = static_block_table
            dev_cache[(id(static_block_table), device)] = (static_block_table, static_block_table)
        if static_cache_seqlens is not None:
            # Passing a CUDA tensor here ensures Attention does NOT compute a narrow host
            # max_kv_len cap, so paged_attn_triton_decode covers the full block_table width.
            gp["cache_seqlens"] = static_cache_seqlens
            dev_cache[(id(static_cache_seqlens), device)] = (static_cache_seqlens, static_cache_seqlens)
        if static_positions is not None:
            gp["positions"] = static_positions
            dev_cache[(id(static_positions), device)] = (static_positions, static_positions)
        if static_swa:
            gp["_swa_prepped"] = static_swa
        gp["dev_cache"] = dev_cache
        return gp

    def _execute_body(self, model, x: torch.Tensor, params: dict, start_idx: int, end_idx: int) -> torch.Tensor:
        out = model.run_section(x, params, start_idx, end_idx, False)
        hc_flush(params)
        params.pop("_gr_export_next", None)
        params.pop("resid_defer", None)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            out += pending
        return out

    def run(
        self,
        model,
        x: torch.Tensor,
        params: dict,
        start_idx: int,
        end_idx: int,
    ) -> torch.Tensor | None:
        """Run fwd_modules[start_idx:end_idx] via cached HIP/CUDA Graph, or return None on decline."""
        self._sync_epochs()
        swa_layers = self._can_use(model, x, params, start_idx, end_idx)
        if swa_layers is None:
            return None

        key = self._make_key(x, params, start_idx, end_idx)
        if key in self._failed:
            self.stats["fallbacks"] += 1
            return None

        device = x.device
        seqlen = int(x.shape[1])
        rsg = params.get("recurrent_states")
        block_table = params.get("block_table")
        cache_seqlens = params.get("cache_seqlens")
        positions = params.get("positions")
        cur_stream = torch.cuda.current_stream(device)

        entry = self._entries.get(key)
        if entry is not None:
            # Verify neither captured dynamic g_tensor_cache scratch nor SWA state pointers reallocated
            cur_swa_ptrs = (
                tuple(
                    (ks.data_ptr(), vs.data_ptr())
                    for ks, vs in (_get_swa_state_tensors(m, inst, rsg) for m, inst in entry.swa_layers)
                )
                if entry.swa_layers else ()
            )
            if not _dynamic_scratch_valid(entry.scratch_ptrs) or cur_swa_ptrs != entry.swa_state_ptrs:
                self._entries.pop(key, None)
                self.stats["invalidations"] += 1
                entry = None

        if entry is not None:
            self._entries.move_to_end(key)
            x_in = x if x.is_contiguous() else x.contiguous()
            entry.static_x.copy_(x_in)
            if entry.static_block_table is not None and block_table is not None:
                _copy_to_static(entry.static_block_table, block_table)
            if entry.static_cache_seqlens is not None and cache_seqlens is not None:
                _copy_to_static(entry.static_cache_seqlens, cache_seqlens)
            if (
                entry.static_positions is not None
                and not entry.positions_aliases_seqlens
                and positions is not None
            ):
                _copy_to_static(entry.static_positions, positions)
            if entry.swa_layers:
                self._run_eager_swa_prep(entry.swa_layers, rsg, seqlen, entry.static_swa, entry.swa_bt_ptrs)
            entry.graph.replay()
            for inner, mode, delta in entry.dispatch_deltas:
                inner.dispatch_counts[mode] += delta
            self.stats["hits"] += 1
            return entry.static_out.clone()

        cap_stream = self._get_capture_stream(device)
        warm = self._warmups.get(key, 0)
        if warm < self.warmup_steps:
            # Run eager warmup on the capture stream so rocBLAS/hipBLAS handles, Triton JIT
            # kernels, bc_attn slots, and g_tensor_cache allocations settle on this stream.
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.device(device), torch.cuda.stream(cap_stream):
                out = self._execute_body(model, x, params, start_idx, end_idx)
            cur_stream.wait_stream(cap_stream)
            self._warmups[key] = warm + 1
            self.stats["warmups"] += 1
            return out

        # Capture path: allocate private static staging buffers and run eager SWA prep first
        x_in = x if x.is_contiguous() else x.contiguous()
        static_x = torch.empty_like(x_in)
        static_x.copy_(x_in)
        static_block_table = _alloc_static(block_table, device)
        static_cache_seqlens = _alloc_static(cache_seqlens, device)
        pos_aliases = positions is cache_seqlens and static_cache_seqlens is not None
        static_positions = static_cache_seqlens if pos_aliases else _alloc_static(positions, device)

        static_swa, swa_bt_ptrs, swa_state_ptrs = self._run_eager_swa_prep(swa_layers, rsg, seqlen, None, None)
        graph_params = self._build_graph_params(
            params, device, static_block_table, static_cache_seqlens, static_positions, static_swa,
        )

        fitq2_inners = _collect_fitq2_inners(model, start_idx, end_idx)
        dc_snap = _snapshot_dispatch_counts(fitq2_inners)

        pool = self._get_pool(device)
        graph = torch.cuda.CUDAGraph()
        cap_stream.wait_stream(cur_stream)
        try:
            with torch.cuda.device(device):
                with _make_graph_capture_ctx(graph, pool = pool, stream = cap_stream):
                    static_out = self._execute_body(model, static_x, graph_params, start_idx, end_idx)
        except RuntimeError as exc:
            cur_stream.wait_stream(cap_stream)
            _restore_dispatch_counts(fitq2_inners, dc_snap)
            logger.warning("DraftHipGraphCache capture failed for key %s, falling back to eager: %s", key, exc)
            self._failed.add(key)
            self.stats["fallbacks"] += 1
            # Eager SWA prep already shifted k_states/v_states and updated rs.wshift on cur_stream;
            # execute with graph_params (carrying _swa_prepped) so we never double-shift.
            return self._execute_body(model, static_x, graph_params, start_idx, end_idx)

        cur_stream.wait_stream(cap_stream)
        dispatch_deltas = _diff_dispatch_counts(fitq2_inners, dc_snap)
        # Capture only records kernels; replay once so this step's outputs and KV writes materialize.
        graph.replay()

        if len(self._entries) >= self.max_entries:
            self._entries.popitem(last = False)

        self._entries[key] = _DraftGraphEntry(
            graph = graph,
            static_x = static_x,
            static_block_table = static_block_table,
            static_cache_seqlens = static_cache_seqlens,
            static_positions = static_positions,
            positions_aliases_seqlens = pos_aliases,
            static_swa = static_swa,
            swa_bt_ptrs = swa_bt_ptrs,
            swa_layers = swa_layers,
            swa_state_ptrs = swa_state_ptrs,
            scratch_ptrs = _snapshot_dynamic_scratch_ptrs(device),
            dispatch_deltas = dispatch_deltas,
            static_out = static_out,
        )
        self.stats["captures"] += 1
        return static_out.clone()


@dataclass
class _TargetSegmentSpec:
    seg_id: int
    start_idx: int
    end_idx: int
    device: torch.device
    gdn_layers: tuple[tuple[object, int], ...]
    fitq2_inners: tuple[object, ...]
    layer_keys: tuple[tuple[int | None, int], ...]


@dataclass
class _TargetSegmentEntry:
    graph: torch.cuda.CUDAGraph
    static_x: torch.Tensor
    static_slots: torch.Tensor
    static_slots_scan: torch.Tensor
    static_slots_scan_in: torch.Tensor | None
    gdn_rsls: tuple[object, ...]
    gdn_state_ptrs: tuple[tuple[int, int, int, int, int], ...]
    scratch_ptrs: tuple[tuple[tuple, int], ...]
    dispatch_deltas: tuple[tuple[object, str, int], ...]
    static_exports: tuple[torch.Tensor, ...]
    gr_export_next_out: object | None
    static_out: torch.Tensor


def _is_graph_safe_gdn_block(mod) -> bool:
    from ..modules.transformer import TransformerBlock
    from ..modules.gated_delta_net import GatedDeltaNet
    from ..modules.attn import Attention
    from ..modules.sliding_attn import SlidingAttention
    from ..modules.ple import PLELayer
    from ..modules.short_conv import ShortConv
    from ..modules.mamba2 import Mamba2
    from ..modules.hyperconnections import HyperConnection

    if type(mod) is not TransformerBlock or "forward" in mod.__dict__:
        return False
    dev = getattr(mod, "device", None)
    if dev is None or dev.type != "cuda":
        return False
    attn = getattr(mod, "attn", None)
    if not isinstance(attn, GatedDeltaNet) or attn.device != dev:
        return False
    if getattr(attn, "bc", None) is not None:
        return False
    mlp = getattr(mod, "mlp", None)
    if mlp is not None and getattr(mlp, "cpu_host", None) is not None:
        return False
    forbidden = (PLELayer, Attention, SlidingAttention, ShortConv, Mamba2)
    for sm in mod:
        if isinstance(sm, forbidden):
            return False
        if getattr(sm, "qsa_indexer", None) is not None:
            return False
        if isinstance(sm, HyperConnection) and getattr(sm, "carry_pre", False):
            return False
        sm_dev = getattr(sm, "device", None)
        if sm_dev is not None and sm_dev != dev:
            return False
    return True


def _plan_target_segments(model, start_idx: int, end_idx: int) -> list[tuple[bool, _TargetSegmentSpec | None, int, int]]:
    """Split fwd_modules[start_idx:end_idx] into alternating eager spans and graph-safe GDN+MoE+GR segments."""
    mods = model.fwd_modules
    plan: list[tuple[bool, _TargetSegmentSpec | None, int, int]] = []
    seg_id = 0
    i = start_idx
    while i < end_idx:
        mod_i, _, _ = mods[i]
        if _is_graph_safe_gdn_block(mod_i):
            dev = mod_i.device
            j = i + 1
            while j < end_idx:
                mod_j, _, _ = mods[j]
                if not _is_graph_safe_gdn_block(mod_j) or mod_j.device != dev:
                    break
                j += 1
            gdn_layers = tuple((mods[k][0].attn, mods[k][1]) for k in range(i, j))
            layer_keys = tuple((mods[k][0].layer_idx, mods[k][1]) for k in range(i, j))
            fitq2_inners = tuple(_collect_fitq2_inners(model, i, j))
            spec = _TargetSegmentSpec(
                seg_id = seg_id,
                start_idx = i,
                end_idx = j,
                device = dev,
                gdn_layers = gdn_layers,
                fitq2_inners = fitq2_inners,
                layer_keys = layer_keys,
            )
            plan.append((True, spec, i, j))
            seg_id += 1
            i = j
        else:
            j = i + 1
            while j < end_idx and not _is_graph_safe_gdn_block(mods[j][0]):
                j += 1
            plan.append((False, None, i, j))
            i = j
    return plan


def _get_gdn_rsls_and_ptrs(spec: _TargetSegmentSpec, rsg: list):
    rsls = []
    ptrs = []
    cache = rsg[0].cache
    exported = rsg[0].exported
    for gdn_mod, instance in spec.gdn_layers:
        if exported:
            rsl = gdn_mod.tp_recurrent_lookup[cache][instance]
        else:
            rsl = cache.get_recurrent_layer((gdn_mod.layer_idx, instance))
        rsls.append(rsl)
        ptrs.append((
            rsl.conv_state.data_ptr(),
            rsl.recurrent_state.data_ptr(),
            rsl.spec_conv.data_ptr(),
            rsl.spec_beta.data_ptr(),
            rsl.spec_g.data_ptr(),
        ))
    return tuple(rsls), tuple(ptrs)


class TargetSegmentHipGraphCache:
    """Segmented private-pool HIP/CUDA Graph cache for contiguous GDN+MoE+GR blocks.

    Never captures across Attention/QSA or PLE layers. Uses a dedicated graph pool
    (separate from DraftHipGraphCache), private staged GPU slot tensors, explicit
    boundary flushes for GatedResidual/residual deferrals, and exact replay of
    GDNLayerState.spec_shape, DFlash2 exported taps, and FitQ2 dispatch_counts.
    """

    def __init__(self, warmup_steps: int = 2, max_entries: int = 256, force_enable: bool = False):
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_entries = max(1, int(max_entries))
        self.force_enable = bool(force_enable)
        self._pools: dict[int, object] = {}
        self._capture_streams: dict[int, torch.cuda.Stream] = {}
        self._entries: OrderedDict[tuple, _TargetSegmentEntry] = OrderedDict()
        self._warmups: dict[tuple, int] = {}
        self._failed: set[tuple] = set()
        self._plans: dict[tuple, tuple[object, tuple[int, int], list]] = {}
        self._last_gen: int = g_tensor_cache.gen
        self._last_lora_epoch: int = runtime_lora_epoch()
        self.stats = {
            "hits": 0,
            "captures": 0,
            "warmups": 0,
            "declines": 0,
            "fallbacks": 0,
            "invalidations": 0,
        }

    def clear(self):
        if self._entries:
            self.stats["invalidations"] += len(self._entries)
        self._entries.clear()
        self._warmups.clear()
        self._failed.clear()
        self._plans.clear()

    def _get_pool(self, device: torch.device):
        idx = device.index
        pool = self._pools.get(idx)
        if pool is None:
            with torch.cuda.device(device):
                pool = torch.cuda.graph_pool_handle()
            self._pools[idx] = pool
        return pool

    def _get_capture_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index
        stream = self._capture_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device = device)
            self._capture_streams[idx] = stream
        return stream

    def _sync_epochs(self):
        cur_gen = g_tensor_cache.gen
        cur_lora = runtime_lora_epoch()
        if cur_gen != self._last_gen or cur_lora != self._last_lora_epoch:
            self.clear()
            self._last_gen = cur_gen
            self._last_lora_epoch = cur_lora

    def _get_plan(self, model, start_idx: int, end_idx: int) -> list:
        pkey = (id(model), start_idx, end_idx)
        sig = (id(model.fwd_modules), len(model.fwd_modules))
        cached = self._plans.get(pkey)
        if cached is not None:
            ref, prev_sig, plan = cached
            if (ref is None or ref() is model) and prev_sig == sig:
                return plan
        plan = _plan_target_segments(model, start_idx, end_idx)
        if len(self._plans) >= 32:
            self._plans.clear()
        try:
            ref = weakref.ref(model, lambda _r, k = pkey: self._plans.pop(k, None))
        except TypeError:
            ref = None
        self._plans[pkey] = (ref, sig, plan)
        return plan

    def _can_capture_global(self, model, params: dict) -> bool:
        if not self.force_enable and not is_target_graph_enabled():
            return False
        if exl3_graphs_enabled():
            self.stats["declines"] += 1
            return False
        if getattr(model, "loaded_tp", False) or "backend" in params:
            self.stats["declines"] += 1
            return False
        if (
            params.get("prefill")
            or params.get("capture")
            or params.get("capture_sens")
            or params.get("autosplit_measure")
            or params.get("quant_preserve")
            or params.get("recurrent_spec_step") is not None
            or not params.get("recurrent_states")
        ):
            self.stats["declines"] += 1
            return False
        return True

    @staticmethod
    def _flush_boundary(x: torch.Tensor, params: dict) -> torch.Tensor:
        hc_flush(params)
        params.pop("gr_weighted", None)
        params.pop("resid_defer", None)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            x += pending
        return x

    @staticmethod
    def _execute_segment(model, x: torch.Tensor, params: dict, start_idx: int, end_idx: int) -> torch.Tensor:
        out = model.run_section(x, params, start_idx, end_idx, False)
        hc_flush(params)
        params.pop("gr_weighted", None)
        params.pop("resid_defer", None)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            out += pending
        return out

    @staticmethod
    def _export_key(spec: _TargetSegmentSpec, params: dict) -> tuple:
        export_layers = params.get("export_state_layers")
        if export_layers:
            taps = tuple(
                pair for pair in spec.layer_keys
                if (pair[0] in export_layers and pair[1] == 0) or pair in export_layers
            )
        else:
            taps = ()
        norm_keys = params.get("export_state_norm_keys")
        ntaps = tuple(sorted(norm_keys)) if norm_keys else ()
        return (id(params.get("_gr_export_next")), taps, ntaps)

    @staticmethod
    def _build_segment_params(
        params: dict,
        device: torch.device,
        static_slots: torch.Tensor,
        static_slots_scan: torch.Tensor,
        static_slots_scan_in: torch.Tensor | None,
    ) -> dict:
        gp = {}
        for k, v in params.items():
            if k in (
                "dev_cache", "hc_pending", "gr_weighted", "resid_defer", "resid_pending",
                "resid_pending_ar", "export_states",
                "recurrent_slots", "recurrent_slots_scan", "recurrent_slots_scan_in",
            ):
                continue
            gp[k] = v
        gp["export_states"] = []
        dev_cache = {}
        gp["recurrent_slots"] = static_slots
        dev_cache[(id(static_slots), device)] = (static_slots, static_slots)
        gp["recurrent_slots_scan"] = static_slots_scan
        dev_cache[(id(static_slots_scan), device)] = (static_slots_scan, static_slots_scan)
        if static_slots_scan_in is not None:
            gp["recurrent_slots_scan_in"] = static_slots_scan_in
            dev_cache[(id(static_slots_scan_in), device)] = (static_slots_scan_in, static_slots_scan_in)
        gp["dev_cache"] = dev_cache
        return gp

    def _run_segment(
        self,
        model,
        spec: _TargetSegmentSpec,
        x: torch.Tensor,
        params: dict,
    ) -> torch.Tensor | None:
        if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dim() not in (3, 4):
            self.stats["declines"] += 1
            return None
        bsz, seqlen = int(x.shape[0]), int(x.shape[1])
        if seqlen < 1 or seqlen > 16 or bsz * seqlen > 16:
            self.stats["declines"] += 1
            return None
        device = spec.device
        if x.device != device:
            x = x.to(device)

        rsg = params.get("recurrent_states")
        if not rsg or len(rsg) != bsz:
            self.stats["declines"] += 1
            return None

        recurrent_history = bool(params.get("recurrent_history"))
        recurrent_slots_tuple = tuple(int(r.slot) for r in rsg)
        if recurrent_history:
            scan_slots_tuple = tuple(2 * int(r.slot) + 1 - int(getattr(r, "parity", 0)) for r in rsg)
            scan_in_slots_tuple = tuple(2 * int(r.slot) + int(getattr(r, "parity", 0)) for r in rsg)
        else:
            scan_slots_tuple = tuple(2 * int(r.slot) + int(getattr(r, "parity", 0)) for r in rsg)
            scan_in_slots_tuple = ()

        dev_idx = device.index
        moe_epoch = _moe_scratch_epoch(dev_idx)
        export_key = self._export_key(spec, params)
        key = (
            spec.seg_id,
            bsz,
            seqlen,
            x.dtype,
            dev_idx,
            _fitq2_mode_key(),
            g_tensor_cache.gen,
            moe_epoch,
            id(rsg[0].cache),
            recurrent_slots_tuple,
            scan_slots_tuple,
            scan_in_slots_tuple,
            recurrent_history,
            bool(params.get("use_lora", True)),
            runtime_lora_epoch(),
            export_key,
        )
        if key in self._failed:
            self.stats["fallbacks"] += 1
            return None

        rsls, cur_gdn_ptrs = _get_gdn_rsls_and_ptrs(spec, rsg)
        entry = self._entries.get(key)
        if entry is not None:
            if not _dynamic_scratch_valid(entry.scratch_ptrs) or cur_gdn_ptrs != entry.gdn_state_ptrs:
                self._entries.pop(key, None)
                self.stats["invalidations"] += 1
                entry = None

        if entry is not None:
            self._entries.move_to_end(key)
            cur_dev = torch.cuda.current_device()
            need_dev_switch = (cur_dev != dev_idx)
            if need_dev_switch:
                prev_dev = torch.cuda._exchange_device(dev_idx)
            try:
                x_in = x if x.is_contiguous() else x.contiguous()
                entry.static_x.copy_(x_in)
                entry.graph.replay()
                out_cloned = entry.static_out.clone()
                if entry.static_exports:
                    dst_exports = params.get("export_states")
                    if dst_exports is None:
                        dst_exports = params["export_states"] = []
                    for t in entry.static_exports:
                        dst_exports.append(t.clone())
            finally:
                if need_dev_switch:
                    torch.cuda._maybe_exchange_device(prev_dev)
            if recurrent_history:
                spec_shape = (bsz, seqlen, 1)
                for rsl in entry.gdn_rsls:
                    rsl.spec_shape = spec_shape
            for inner, mode, delta in entry.dispatch_deltas:
                inner.dispatch_counts[mode] += delta
            if entry.gr_export_next_out is not None:
                params["_gr_export_next"] = entry.gr_export_next_out
            else:
                params.pop("_gr_export_next", None)
            self.stats["hits"] += 1
            return out_cloned

        cur_stream = torch.cuda.current_stream(device)
        cap_stream = self._get_capture_stream(device)
        warm = self._warmups.get(key, 0)
        if warm < self.warmup_steps:
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.device(device), torch.cuda.stream(cap_stream):
                out = self._execute_segment(model, x, params, spec.start_idx, spec.end_idx)
            cur_stream.wait_stream(cap_stream)
            self._warmups[key] = warm + 1
            self.stats["warmups"] += 1
            return out

        # Capture path: private static input + private immutable GPU slot tensors
        x_in = x if x.is_contiguous() else x.contiguous()
        static_x = torch.empty_like(x_in)
        static_x.copy_(x_in)
        static_slots = torch.tensor(list(recurrent_slots_tuple), dtype = torch.int32, device = device)
        static_slots_scan = torch.tensor(list(scan_slots_tuple), dtype = torch.int32, device = device)
        static_slots_scan_in = (
            torch.tensor(list(scan_in_slots_tuple), dtype = torch.int32, device = device)
            if scan_in_slots_tuple else None
        )
        graph_params = self._build_segment_params(
            params, device, static_slots, static_slots_scan, static_slots_scan_in,
        )

        inners = list(spec.fitq2_inners)
        dc_snap = _snapshot_dispatch_counts(inners)
        prev_spec_shapes = [rsl.spec_shape for rsl in rsls] if recurrent_history else None

        pool = self._get_pool(device)
        graph = torch.cuda.CUDAGraph()
        cap_stream.wait_stream(cur_stream)
        try:
            with torch.cuda.device(device):
                with _make_graph_capture_ctx(graph, pool = pool, stream = cap_stream):
                    static_out = self._execute_segment(model, static_x, graph_params, spec.start_idx, spec.end_idx)
        except RuntimeError as exc:
            cur_stream.wait_stream(cap_stream)
            _restore_dispatch_counts(inners, dc_snap)
            if prev_spec_shapes is not None:
                for rsl, prev_s in zip(rsls, prev_spec_shapes):
                    rsl.spec_shape = prev_s
            logger.warning("TargetSegmentHipGraphCache capture failed for seg %d key %s, falling back to eager: %s",
                           spec.seg_id, key, exc)
            self._failed.add(key)
            self.stats["fallbacks"] += 1
            return self._execute_segment(model, x, params, spec.start_idx, spec.end_idx)

        cur_stream.wait_stream(cap_stream)
        dispatch_deltas = _diff_dispatch_counts(inners, dc_snap)
        static_exports = tuple(graph_params.get("export_states") or ())
        gr_export_next_out = graph_params.get("_gr_export_next")

        # Capture only records kernels; replay once so this step's outputs, recurrent writes, and taps materialize.
        graph.replay()

        if gr_export_next_out is not None:
            params["_gr_export_next"] = gr_export_next_out
        else:
            params.pop("_gr_export_next", None)
        if static_exports:
            dst_exports = params.get("export_states")
            if dst_exports is None:
                dst_exports = params["export_states"] = []
            for t in static_exports:
                dst_exports.append(t.clone())

        if len(self._entries) >= self.max_entries:
            self._entries.popitem(last = False)

        self._entries[key] = _TargetSegmentEntry(
            graph = graph,
            static_x = static_x,
            static_slots = static_slots,
            static_slots_scan = static_slots_scan,
            static_slots_scan_in = static_slots_scan_in,
            gdn_rsls = rsls,
            gdn_state_ptrs = cur_gdn_ptrs,
            scratch_ptrs = _snapshot_dynamic_scratch_ptrs(device),
            dispatch_deltas = dispatch_deltas,
            static_exports = static_exports,
            gr_export_next_out = gr_export_next_out,
            static_out = static_out,
        )
        self.stats["captures"] += 1
        return static_out.clone()

    def forward_segmented(
        self,
        model,
        x: torch.Tensor,
        params: dict,
        start_idx: int,
        end_idx: int,
    ) -> torch.Tensor:
        self._sync_epochs()
        if (
            not self._can_capture_global(model, params)
            or (isinstance(x, torch.Tensor) and x.dim() >= 2 and (x.shape[1] > 16 or x.shape[0] * x.shape[1] > 16))
        ):
            return model.run_section(x, params, start_idx, end_idx, False)

        plan = self._get_plan(model, start_idx, end_idx)
        for is_seg, spec, a, b in plan:
            if not is_seg:
                x = model.run_section(x, params, a, b, False)
            else:
                x = self._flush_boundary(x, params)
                x = model.fwd_modules[a][0].prepare_for_device(x, params)
                out = self._run_segment(model, spec, x, params)
                if out is not None:
                    x = out
                else:
                    x = self._execute_segment(model, x, params, a, b)
        return x

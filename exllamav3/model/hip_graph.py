from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import logging
import os
import weakref
import torch

from ..modules.hyperconnections import hc_flush
from ..modules.linear import runtime_lora_epoch
from ..util.tensor import g_tensor_cache

logger = logging.getLogger(__name__)


def is_draft_graph_enabled() -> bool:
    """Opt-in switch for DFlash/DFlash2 draft forward HIP/CUDA Graph capture (default off)."""
    v = os.environ.get("EXL3_ROCM_DRAFT_GRAPH", "0")
    return v not in ("", "0", "false", "False")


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


def _snapshot_dynamic_scratch_ptrs(device: torch.device) -> tuple[tuple, ...]:
    ptrs = [(k, v.data_ptr()) for k, (_, v) in g_tensor_cache.cache.items() if k[0] == device and k[1] is None]
    ptrs.sort(key = lambda item: str(item[0]))
    return tuple(ptrs)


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
    swa_layers: list
    swa_state_ptrs: tuple[tuple[int, int], ...]
    scratch_ptrs: tuple[tuple, ...]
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
    ) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], tuple[tuple[int, int], ...]]:
        """Run SlidingAttention._decode_state_prep eagerly and copy into private static GPU buffers."""
        if not swa_layers:
            return {}, ()
        prep_params = {}
        out_swa = static_swa if static_swa is not None else {}
        state_ptrs = []
        for swa_mod, instance in swa_layers:
            k_states, v_states = _get_swa_state_tensors(swa_mod, instance, rsg)
            state_ptrs.append((k_states.data_ptr(), v_states.data_ptr()))
            bt, swa_seqlens = swa_mod._decode_state_prep(rsg, k_states, v_states, seqlen, prep_params)
            sid = id(swa_mod)
            pair = out_swa.get(sid)
            if pair is None:
                # Fresh standalone allocations guarantee 16-byte alignment for BC_Attention
                s_bt = torch.empty_like(bt)
                s_sl = torch.empty_like(swa_seqlens)
                out_swa[sid] = (s_bt, s_sl)
            else:
                s_bt, s_sl = pair
            _copy_to_static(s_bt, bt)
            _copy_to_static(s_sl, swa_seqlens)
        return out_swa, tuple(state_ptrs)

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
            # Verify neither dynamic g_tensor_cache scratch nor SWA state pointers reallocated
            cur_scratch = _snapshot_dynamic_scratch_ptrs(device)
            cur_swa_ptrs = (
                tuple(
                    (ks.data_ptr(), vs.data_ptr())
                    for ks, vs in (_get_swa_state_tensors(m, inst, rsg) for m, inst in entry.swa_layers)
                )
                if entry.swa_layers else ()
            )
            if cur_scratch != entry.scratch_ptrs or cur_swa_ptrs != entry.swa_state_ptrs:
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
                self._run_eager_swa_prep(entry.swa_layers, rsg, seqlen, entry.static_swa)
            entry.graph.replay()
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

        static_swa, swa_state_ptrs = self._run_eager_swa_prep(swa_layers, rsg, seqlen, None)
        graph_params = self._build_graph_params(
            params, device, static_block_table, static_cache_seqlens, static_positions, static_swa,
        )

        pool = self._get_pool(device)
        graph = torch.cuda.CUDAGraph()
        cap_stream.wait_stream(cur_stream)
        try:
            with torch.cuda.device(device):
                with _make_graph_capture_ctx(graph, pool = pool, stream = cap_stream):
                    static_out = self._execute_body(model, static_x, graph_params, start_idx, end_idx)
        except RuntimeError as exc:
            cur_stream.wait_stream(cap_stream)
            logger.warning("DraftHipGraphCache capture failed for key %s, falling back to eager: %s", key, exc)
            self._failed.add(key)
            self.stats["fallbacks"] += 1
            # Eager SWA prep already shifted k_states/v_states and updated rs.wshift on cur_stream;
            # execute with graph_params (carrying _swa_prepped) so we never double-shift.
            return self._execute_body(model, static_x, graph_params, start_idx, end_idx)

        cur_stream.wait_stream(cap_stream)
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
            swa_layers = swa_layers,
            swa_state_ptrs = swa_state_ptrs,
            scratch_ptrs = _snapshot_dynamic_scratch_ptrs(device),
            static_out = static_out,
        )
        self.stats["captures"] += 1
        return static_out.clone()

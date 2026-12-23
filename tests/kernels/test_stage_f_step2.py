"""
Stage F Revised Step 2 unit and parity tests:
  1. Single-launch batched greedy readback in Generator.iterate_gen (parity, RNG, vocab cap, NaN check)
  2. Overlapped DFlash tap projection ahead of verify-pass sync (call order, parity, rewind/batch guards)
  3. DraftHipGraphCache for 5-layer DFlash/DFlash2 GPU body (env/EXL3_GRAPHS guard, key/epoch invalidation,
     GPU capture/replay parity, eager SlidingAttention ring-shift prep)
  4. RowTable EXL3_HOST_MEM_RESERVE_MB=4096 default + batched PLELayer fast path / contiguous state parity
"""

from __future__ import annotations
import random
from types import SimpleNamespace

import pytest
import torch

import exllamav3.generator.generator as gen_mod
import exllamav3.generator.sampler.custom as sampler_custom_mod
from exllamav3.generator.generator import (
    Generator,
    _can_batch_greedy,
    _is_plain_greedy_sampler,
)
from exllamav3.generator.job import NonFiniteLogits
from exllamav3.generator.sampler import (
    ArgmaxSampler,
    CategoricalSampler,
    ComboSampler,
    CustomSampler,
    GreedySampler,
    SS_Argmax,
    SS_BanTokens,
    SS_LogitBias,
    Sampler,
    TopKSampler,
    TopPSampler,
)
from exllamav3.architecture.dflash import (
    DFlashModel,
    dflash_project_target_hidden,
    dflash_update_kv_from_target,
)
from exllamav3.architecture.dflash2 import DFlash2Model
from exllamav3.model.hip_graph import (
    DraftHipGraphCache,
    exl3_graphs_enabled,
    is_draft_graph_enabled,
)
from exllamav3.modules.linear import bump_runtime_lora_epoch, runtime_lora_epoch
from exllamav3.modules.row_table import RowTable
from exllamav3.util.tensor import g_tensor_cache, get_for_device


# ---------------------------------------------------------------------------
# 1. Batched greedy readback
# ---------------------------------------------------------------------------

class _CustomSubclassSampler(Sampler):
    def forward(self, logits, *args, **kwargs):
        return torch.argmax(logits, dim = -1)


@pytest.mark.nogpu
def test_is_plain_greedy_sampler_classification():
    assert _is_plain_greedy_sampler(GreedySampler())
    assert _is_plain_greedy_sampler(ArgmaxSampler())
    assert _is_plain_greedy_sampler(ComboSampler(temperature = 0.0))
    assert _is_plain_greedy_sampler(CategoricalSampler(temperature = 0.0))
    assert _is_plain_greedy_sampler(TopKSampler(top_k = 1))
    assert _is_plain_greedy_sampler(TopPSampler(top_p = 0.0))
    assert _is_plain_greedy_sampler(CustomSampler([SS_Argmax()]))

    assert not _is_plain_greedy_sampler(ComboSampler(temperature = 0.8))
    assert not _is_plain_greedy_sampler(ComboSampler(temperature = 0.0, rep_p = 1.1))
    assert not _is_plain_greedy_sampler(CustomSampler([SS_LogitBias({1: 1.0}), SS_Argmax()]))
    assert not _is_plain_greedy_sampler(CustomSampler([SS_BanTokens([1]), SS_Argmax()]))
    assert not _is_plain_greedy_sampler(_CustomSubclassSampler())
    assert not _is_plain_greedy_sampler(SimpleNamespace(reqs_past_ids = False))


def _make_mock_job(
    *,
    sampler,
    seed: int = 1234,
    new_tokens: int = 5,
    tokenizer = None,
    return_probs: bool = False,
    return_top_tokens: int = 0,
    return_logits: bool = False,
    device_logit_mask = None,
    eos_on_step: int | None = None,
):
    seq = SimpleNamespace(
        kv_position = 4,
        block_index_tensor = None,
        allocated_pages = [SimpleNamespace(kv_position = 16)],
        sequence_ids = [0] * 9,
    )
    job = SimpleNamespace(
        identifier = "mock",
        serial_number = 1,
        sequences = [seq],
        embeddings = [],
        new_tokens = new_tokens,
        min_new_tokens = 0,
        filters = [],
        filter_futures = [],
        logit_masks = [],
        checkpoint = None,
        checkpoint_rewound = False,
        forced_ids = None,
        time_first_token = 0.0,
        sampler = sampler,
        rng = random.Random(seed),
        return_probs = return_probs,
        return_top_tokens = return_top_tokens,
        return_logits = return_logits,
        device_logit_mask = device_logit_mask,
        current_device_ids = None,
        accepted_draft_tokens = 0,
        rejected_draft_tokens = 0,
        draft_stats = [],
        recurrent_state = None,
        received_tokens = [],
        receive_logits_calls = 0,
        generator = SimpleNamespace(tokenizer = tokenizer),
        is_prefill_done = lambda: True,
        get_max_seq_len = lambda: 10,
        prepare_logit_mask = lambda: None,
        prepare_sampling_past_ids = lambda: None,
        is_stash_boundary = lambda: False,
        get_input_ids_list = lambda draft_tokens, idx, add_to_cache: [
            torch.zeros(1, 1 + (draft_tokens.shape[-1] if draft_tokens is not None else 0), dtype = torch.long)
        ],
    )

    def receive_logits(logits):
        job.receive_logits_calls += 1
        if job.new_tokens < 1 and not bool(torch.isfinite(logits).all()):
            raise NonFiniteLogits("non-finite logits in mock")
        r = job.rng.randint(0, (1 << 32) - 1)
        tok = job.sampler.forward(logits, None, r, tokenizer, logit_mask = job.device_logit_mask)
        return tok, None, None, None

    def receive_sample(token_logits, next_token, next_k_tokens, next_k_probs, next_prob, results):
        t = next_token.cpu().view(1, 1)
        job.received_tokens.append(int(t.item()))
        job.new_tokens += 1
        eos = eos_on_step is not None and len(job.received_tokens) >= eos_on_step
        return eos, t, False

    job.receive_logits = receive_logits
    job.receive_sample = receive_sample
    return job


def _make_mock_generator(monkeypatch, jobs, batch_logits, *, tokenizer = None, draft_model = None, dflash_draft = False, draft_recurrent = False):
    g = Generator.__new__(Generator)
    g.active_jobs = list(jobs)
    g.pending_jobs = []
    g.tokenizer = tokenizer
    g.model = SimpleNamespace(
        caps = (),
        config = SimpleNamespace(infer_params = None),
        forward = lambda input_ids, params: batch_logits.clone(),
        prefetch_tokens = lambda toks: None,
    )
    g.draft_model = draft_model
    g.draft_cache = None
    g.cache = None
    g.dflash_draft = dflash_draft
    g.mtp_draft = False
    g.solospec_draft = False
    g.target_recurrent = False
    g.draft_recurrent = draft_recurrent
    g.sparse_head = None
    g.draft_calibrator = None
    g._draft_conf_round = None
    g.record_draft_stats = False
    g.recurrent_cache = None
    g.prev_ids = 0
    g.sample_pinned = torch.empty((32, 1), dtype = torch.long)
    g.draft_sample_pinned = torch.empty((32, 16), dtype = torch.long)
    g._stage_arena = lambda rows, width, with_positions: (
        None,
        (torch.zeros((rows, width), dtype = torch.int32), torch.full((rows,), 4, dtype = torch.int32), None),
    )
    g._upload_arena = lambda arena, rows, width, with_positions, params: None
    g._staging = lambda name, rows, width = None, dtype = torch.int32: torch.empty(rows, width, dtype = dtype)
    g.num_remaining_jobs = lambda: len(g.active_jobs)
    g.on_queue_drained = lambda: None
    g._sync_verify_pass = lambda device, ready_event = None: None
    monkeypatch.setattr(gen_mod.ext, "generator_stage_decode", lambda *args: None)
    return g


@pytest.mark.nogpu
@pytest.mark.parametrize("bsz,all_accept", [(1, False), (1, True), (3, False), (3, True)])
def test_batched_greedy_readback_matches_serial_and_preserves_rng(monkeypatch, bsz, all_accept):
    # Use torch SS_Argmax backend on CPU-only tests (ext.fused_sampler is CUDA-only)
    monkeypatch.setattr(sampler_custom_mod, "fused_sampler_enable", False)
    W = 6
    actual_vocab = 12
    padded_vocab = 16
    tok = SimpleNamespace(actual_vocab_size = actual_vocab)

    torch.manual_seed(42 + bsz + int(all_accept))
    logits = torch.randn(bsz, W, padded_vocab, dtype = torch.float32)
    # Put huge values in the padded vocab tail to confirm actual_vocab_size slicing works
    logits[..., actual_vocab:] = 100.0
    expected_arg = torch.argmax(logits[..., :actual_vocab], dim = -1)

    if all_accept:
        draft_tokens = expected_arg[:, :-1].clone()
    else:
        draft_tokens = expected_arg[:, :-1].clone()
        # Force rejection at different positions per row
        for r in range(bsz):
            mismatch_pos = min(r + 1, W - 2)
            draft_tokens[r, mismatch_pos] = (draft_tokens[r, mismatch_pos] + 1) % actual_vocab

    def run_mode(no_batch_greedy: bool, no_batch_readback: bool):
        monkeypatch.setattr(gen_mod, "_NO_BATCH_GREEDY", no_batch_greedy)
        monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", no_batch_readback)
        monkeypatch.setenv("EXL3_NO_BATCH_GREEDY", "1" if no_batch_greedy else "0")
        jobs = [_make_mock_job(sampler = GreedySampler(), seed = 99 + i, tokenizer = tok) for i in range(bsz)]
        g = _make_mock_generator(monkeypatch, jobs, logits, tokenizer = tok)
        g.iterate_gen([], draft_tokens)
        return (
            [j.received_tokens for j in jobs],
            [j.rng.getstate() for j in jobs],
            [j.accepted_draft_tokens for j in jobs],
            [j.rejected_draft_tokens for j in jobs],
            [j.receive_logits_calls for j in jobs],
        )

    toks_fast, rng_fast, acc_fast, rej_fast, calls_fast = run_mode(False, False)
    toks_ref, rng_ref, acc_ref, rej_ref, calls_ref = run_mode(True, False)
    toks_ser, rng_ser, acc_ser, rej_ser, _ = run_mode(True, True)

    assert toks_fast == toks_ref == toks_ser
    assert rng_fast == rng_ref == rng_ser
    assert acc_fast == acc_ref == acc_ser
    assert rej_fast == rej_ref == rej_ser
    assert all(c == 0 for c in calls_fast), "batched greedy should bypass per-position receive_logits"
    assert all(c == W for c in calls_ref), "EXL3_NO_BATCH_GREEDY=1 should run W receive_logits calls"
    # Verify no padded token ID >= actual_vocab was ever chosen
    assert all(t < actual_vocab for row in toks_fast for t in row)


@pytest.mark.nogpu
def test_batched_greedy_mixed_batch_and_first_token_nan(monkeypatch):
    monkeypatch.setattr(sampler_custom_mod, "fused_sampler_enable", False)
    monkeypatch.setattr(gen_mod, "_NO_BATCH_GREEDY", False)
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", False)
    monkeypatch.setenv("EXL3_NO_BATCH_GREEDY", "0")

    # Mixed batch: job 0 is plain greedy, job 1 uses logit bias (not plain greedy)
    W = 5
    logits = torch.randn(2, W, 16)
    draft_tokens = torch.zeros(2, W - 1, dtype = torch.long)
    j0 = _make_mock_job(sampler = GreedySampler(), seed = 10)
    j1 = _make_mock_job(sampler = CustomSampler([SS_LogitBias({3: 5.0}), SS_Argmax()]), seed = 20)
    g = _make_mock_generator(monkeypatch, [j0, j1], logits)
    g.iterate_gen([], draft_tokens)
    assert j0.receive_logits_calls == 0
    assert j1.receive_logits_calls == W

    # Non-finite logits on first token (new_tokens == 0) must still raise NonFiniteLogits
    bad_logits = torch.zeros(1, W, 16)
    bad_logits[0, 2, 4] = float("nan")
    j_bad = _make_mock_job(sampler = GreedySampler(), new_tokens = 0)
    g_bad = _make_mock_generator(monkeypatch, [j_bad], bad_logits)
    with pytest.raises(NonFiniteLogits):
        g_bad.iterate_gen([], torch.zeros(1, W - 1, dtype = torch.long))


def test_batched_greedy_cuda_readback_parity(monkeypatch, device):
    monkeypatch.setattr(gen_mod, "_NO_BATCH_GREEDY", False)
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", False)
    monkeypatch.setenv("EXL3_NO_BATCH_GREEDY", "0")

    W = 8
    bsz = 2
    torch.manual_seed(7)
    logits = torch.randn(bsz, W, 64, dtype = torch.float16, device = device)
    draft_tokens = torch.argmax(logits[:, :-1, :], dim = -1).cpu()
    draft_tokens[1, 2] = (draft_tokens[1, 2] + 1) % 64

    def run_one(no_batch_greedy: bool):
        monkeypatch.setattr(gen_mod, "_NO_BATCH_GREEDY", no_batch_greedy)
        monkeypatch.setenv("EXL3_NO_BATCH_GREEDY", "1" if no_batch_greedy else "0")
        jobs = [_make_mock_job(sampler = GreedySampler(), seed = 55 + i) for i in range(bsz)]
        g = _make_mock_generator(monkeypatch, jobs, logits)
        g.draft_sample_pinned = torch.empty((32, 16), dtype = torch.long, pin_memory = True)
        g._sync_verify_pass = lambda dev, ready_event = None: (
            ready_event.synchronize() if ready_event is not None else torch.cuda.current_stream(dev).synchronize()
        )
        g.iterate_gen([], draft_tokens)
        return [j.received_tokens for j in jobs], [j.rng.getstate() for j in jobs]

    toks_fast, rng_fast = run_one(False)
    toks_ref, rng_ref = run_one(True)
    assert toks_fast == toks_ref
    assert rng_fast == rng_ref


# ---------------------------------------------------------------------------
# 2. Overlapped DFlash update_kv_from_target tap projection
# ---------------------------------------------------------------------------

def _make_stub_dflash_model(device: torch.device, target_layer_ids = (5, 2), hidden = 8):
    torch.manual_seed(123)
    w_proj = torch.randn(hidden * len(target_layer_ids), hidden, dtype = torch.float16, device = device)
    w_norm = torch.ones(hidden, dtype = torch.float16, device = device)

    class _Proj:
        def forward(self, x, params, out_dtype = None):
            y = x.half() @ w_proj
            return y.to(out_dtype) if out_dtype is not None else y

    class _Norm:
        def forward(self, x, params, out_dtype = None):
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(dim = -1, keepdim = True) + 1e-6) * w_norm.float()
            return y.to(out_dtype) if out_dtype is not None else y

    m = object.__new__(DFlash2Model)
    m.config = SimpleNamespace(target_layer_ids = list(target_layer_ids))
    m.input_layer = SimpleNamespace(device = device, proj = _Proj(), norm = _Norm())
    m.attn_modules = []
    return m


@pytest.mark.nogpu
@pytest.mark.parametrize("lengths", [[1], [4], [4, 2, 1], [3, 0, 2], [0, 0]])
def test_dflash_project_target_hidden_parity(lengths):
    bsz = len(lengths)
    W = 5
    H = 8
    m = _make_stub_dflash_model(torch.device("cpu"), target_layer_ids = [5, 2], hidden = H)
    torch.manual_seed(11)
    taps = [torch.randn(bsz, W, H, dtype = torch.float16) for _ in range(2)]

    projected = m.project_target_hidden(taps)
    params_ov = {}
    m.update_kv_from_target(taps, None, params_ov, lengths = lengths, projected_hidden = projected)

    params_ref = {}
    m.update_kv_from_target(taps, None, params_ref, lengths = lengths)

    if max(lengths) <= 0:
        assert "target_hidden_cc" not in params_ov
        assert "target_hidden_cc" not in params_ref
    else:
        assert params_ov["target_hidden_cc"].is_contiguous()
        max_abs_diff = (params_ov["target_hidden_cc"].float() - params_ref["target_hidden_cc"].float()).abs().max().item()
        assert max_abs_diff == 0.0
        assert params_ov["target_hidden_cc"].shape == (bsz, max(lengths), H)


@pytest.mark.nogpu
@pytest.mark.parametrize("overlap_disabled", [False, True])
def test_generator_overlaps_dflash_projection_before_sync(monkeypatch, overlap_disabled):
    monkeypatch.setattr(sampler_custom_mod, "fused_sampler_enable", False)
    monkeypatch.setattr(gen_mod, "_NO_OVERLAP_DFLASH_KV", overlap_disabled)
    monkeypatch.setenv("EXL3_NO_OVERLAP_DFLASH_KV", "1" if overlap_disabled else "0")

    events = []
    W = 4
    H = 8
    taps = [torch.randn(1, W, H, dtype = torch.float16) for _ in range(2)]
    base_draft = _make_stub_dflash_model(torch.device("cpu"), target_layer_ids = [0, 1], hidden = H)

    class _TrackedDraft:
        input_layer = base_draft.input_layer
        draft_verifier_params = {"export_state_layers": {0, 1}}

        def project_target_hidden(self, target_hidden):
            events.append("project_target_hidden")
            return base_draft.project_target_hidden(target_hidden)

        def update_kv_from_target(self, target_hidden, cache, lengths, params, projected_hidden = None):
            events.append(("update_kv_from_target", list(lengths), projected_hidden is not None))
            return base_draft.update_kv_from_target(
                target_hidden, cache, params, lengths = lengths, projected_hidden = projected_hidden
            )

    logits = torch.zeros(1, W, 16)
    logits[0, 0, 5] = 10.0
    logits[0, 1, 6] = 10.0
    logits[0, 2, 7] = 10.0
    draft_tokens = torch.tensor([[5, 9, 7]], dtype = torch.long)  # accepts pos 0, rejects pos 1 -> len 2

    job = _make_mock_job(sampler = GreedySampler(), seed = 1)
    orig_recv = job.receive_sample
    def tracked_recv(*args, **kwargs):
        events.append("receive_sample")
        return orig_recv(*args, **kwargs)
    job.receive_sample = tracked_recv

    g = _make_mock_generator(monkeypatch, [job], logits, draft_model = _TrackedDraft(), dflash_draft = True)
    def forward_with_exports(input_ids, params):
        params["export_states"] = taps
        return logits.clone()
    g.model.forward = forward_with_exports
    g._sync_verify_pass = lambda dev, ready_event = None: events.append("sync_verify_pass")

    g.iterate_gen([], draft_tokens)

    if not overlap_disabled:
        assert events[0] == "project_target_hidden"
        assert events[1] == "sync_verify_pass"
        assert events[-1] == ("update_kv_from_target", [2], True)
    else:
        assert "project_target_hidden" not in events
        assert events[0] == "sync_verify_pass"
        assert events[-1] == ("update_kv_from_target", [2], False)


def test_dflash_overlap_cuda_parity(device):
    bsz, W, H = 2, 8, 64
    m = _make_stub_dflash_model(device, target_layer_ids = [5, 2], hidden = H)
    torch.manual_seed(33)
    taps = [torch.randn(bsz, W, H, dtype = torch.float16, device = device) for _ in range(2)]

    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(device))
    projected = m.project_target_hidden(taps)
    ev.synchronize()

    params_ov = {}
    m.update_kv_from_target(taps, None, params_ov, lengths = [5, 2], projected_hidden = projected)
    params_ref = {}
    m.update_kv_from_target(taps, None, params_ref, lengths = [5, 2])

    max_abs_diff = (params_ov["target_hidden_cc"].float() - params_ref["target_hidden_cc"].float()).abs().max().item()
    assert max_abs_diff <= 1e-3


# ---------------------------------------------------------------------------
# 3. DraftHipGraphCache
# ---------------------------------------------------------------------------

@pytest.mark.nogpu
def test_draft_hip_graph_env_and_exl3_graphs_guard(monkeypatch):
    monkeypatch.delenv("EXL3_ROCM_DRAFT_GRAPH", raising = False)
    assert not is_draft_graph_enabled()

    monkeypatch.setenv("EXL3_ROCM_DRAFT_GRAPH", "1")
    assert is_draft_graph_enabled()

    # When EXL3_GRAPHS is enabled, DraftHipGraphCache must decline capture
    monkeypatch.setenv("EXL3_GRAPHS", "1")
    assert exl3_graphs_enabled()
    cache = DraftHipGraphCache(force_enable = True)
    dummy_model = SimpleNamespace(fwd_modules = [], loaded_tp = False)
    assert cache.run(dummy_model, torch.zeros(1, 4, 8), {}, 0, 0) is None
    assert cache.stats["declines"] == 1

    monkeypatch.setenv("EXL3_GRAPHS", "0")
    assert not exl3_graphs_enabled()


@pytest.mark.nogpu
def test_draft_hip_graph_cache_key_and_epoch_invalidation():
    cache = DraftHipGraphCache(force_enable = True)
    x = torch.zeros(2, 8, 16, dtype = torch.float16)
    bt16 = torch.zeros(2, 16, dtype = torch.int32)
    bt32 = torch.zeros(2, 32, dtype = torch.int32)
    cs = torch.tensor([10, 20], dtype = torch.int32)
    c1, c2 = SimpleNamespace(cache_id = 1), SimpleNamespace(cache_id = 2)

    k1 = cache._make_key(x, {"block_table": bt16, "cache": c1, "cache_seqlens": cs, "positions": cs}, 1, 6)
    k2 = cache._make_key(x, {"block_table": bt32, "cache": c1, "cache_seqlens": cs, "positions": cs}, 1, 6)
    k3 = cache._make_key(x, {"block_table": bt16, "cache": c2, "cache_seqlens": cs, "positions": cs}, 1, 6)
    assert k1 != k2  # block_table_cols changed
    assert k1 != k3  # cache_id changed
    assert k1[0] == 2 and k1[1] == 8 and k1[2] == 16
    assert k1[4] == g_tensor_cache.gen
    assert k1[6] == runtime_lora_epoch()

    # Epoch invalidation clears cached entries
    cache._entries[k1] = object()
    g_tensor_cache.drop_all()
    cache._sync_epochs()
    assert len(cache._entries) == 0

    cache._entries[k2] = object()
    bump_runtime_lora_epoch()
    cache._sync_epochs()
    assert len(cache._entries) == 0


def test_draft_hip_graph_gpu_capture_replay_and_swa_ring_shift(monkeypatch, device):
    from exllamav3.modules.sliding_attn import SlidingAttention
    from exllamav3.constants import PAGE_SIZE

    monkeypatch.setenv("EXL3_GRAPHS", "0")

    H = 32
    S = PAGE_SIZE * 2  # 512 tokens in ring buffer

    class _MockSWA(SlidingAttention):
        """Minimal SlidingAttention subclass exercising real _decode_state_prep + ring shift."""
        def __init__(self, layer_idx: int, dev: torch.device):
            self.layer_idx = layer_idx
            self.device = dev
            self.kv_state_size = S
            self.bt_cache = {}
            self.qsa_indexer = None
            self.w = torch.randn(H, H, dtype = torch.float16, device = dev) * 0.05

        def __iter__(self):
            yield self

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            rsg = params["recurrent_states"]
            rsl = rsg[0].cache.get_recurrent_layer((self.layer_idx, 0))
            k_states, v_states = rsl.get_state_tensors()
            bt, swa_seqlens = self._decode_state_prep(rsg, k_states, v_states, x.shape[1], params)
            pos = get_for_device(params, "positions", self.device).float().view(-1, 1, 1) * 1e-4
            scale = (swa_seqlens.float().view(-1, 1, 1) + bt[:, :1].float().view(-1, 1, 1)) * 1e-4
            # Read from shifted k_states so a skipped shift would produce a wrong result!
            ring_bias = k_states[0, :1, 0, :H].float().view(1, 1, H) * 1e-2
            y = (x.half() @ self.w).float() + pos + scale + ring_bias
            return y.to(x.dtype)

    class _StubStateLayer:
        def __init__(self, dev):
            self.k = torch.arange(S * H, dtype = torch.float16, device = dev).view(1, S, 1, H) * 1e-3
            self.v = self.k.clone()
        def get_state_tensors(self):
            return self.k, self.v

    class _StubRecCache:
        def __init__(self, layers):
            self.layers = layers
        def get_recurrent_layer(self, key):
            return self.layers[key[0]]

    class _StubDraftModel:
        loaded_tp = False
        def __init__(self, dev):
            self.swa_layers = [_MockSWA(i, dev) for i in range(5)]
            self.fwd_modules = [(None, 0, 0)] + [(m, 0, i + 1) for i, m in enumerate(self.swa_layers)]
        def run_section(self, x, params, a, b, prefill):
            for i in range(a, b):
                x = self.fwd_modules[i][0].forward(x, params)
            return x

    torch.manual_seed(101)
    model_g = _StubDraftModel(device)
    model_e = _StubDraftModel(device)
    for mg, me in zip(model_g.swa_layers, model_e.swa_layers):
        me.w.copy_(mg.w)

    rc_g = _StubRecCache({i: _StubStateLayer(device) for i in range(5)})
    rc_e = _StubRecCache({i: _StubStateLayer(device) for i in range(5)})
    rs_g = SimpleNamespace(cache = rc_g, slot = 0, position = S - 24, window_beg = 0, wshift = 0, exported = False)
    rs_e = SimpleNamespace(cache = rc_e, slot = 0, position = S - 24, window_beg = 0, wshift = 0, exported = False)

    graph_cache = DraftHipGraphCache(warmup_steps = 3, force_enable = True)
    seqlen = 8

    # Run 9 steps: 3 warmups, 1 capture, 5 replays (crossing S boundary to force a real ring shift during replay!)
    for step in range(9):
        x = torch.randn(1, seqlen, H, dtype = torch.float16, device = device)
        bt = torch.zeros(1, 16, dtype = torch.int32)
        cs = torch.tensor([rs_g.position], dtype = torch.int32)
        params_g = {
            "attn_mode": "flash_attn",
            "block_table": bt,
            "cache": rc_g,
            "cache_seqlens": cs,
            "positions": cs,
            "recurrent_states": [rs_g],
        }
        params_e = {
            "attn_mode": "flash_attn",
            "block_table": bt,
            "cache": rc_e,
            "cache_seqlens": cs,
            "positions": cs,
            "recurrent_states": [rs_e],
        }
        out_g = graph_cache.run(model_g, x, params_g, 1, 6)
        out_e = model_e.run_section(x, params_e, 1, 6, False)
        assert out_g is not None
        assert rs_g.wshift == rs_e.wshift, f"step {step}: ring shift mismatch ({rs_g.wshift} vs {rs_e.wshift})"
        max_abs_diff = (out_g.float() - out_e.float()).abs().max().item()
        assert max_abs_diff <= 1e-3, f"step {step}: max_abs_diff={max_abs_diff}"

        # Advance both states identically (including window_beg += wshift)
        rs_g.window_beg += rs_g.wshift
        rs_e.window_beg += rs_e.wshift
        rs_g.position += seqlen
        rs_e.position += seqlen

    assert graph_cache.stats["warmups"] == 3
    assert graph_cache.stats["captures"] == 1
    assert graph_cache.stats["hits"] == 5
    assert rs_g.window_beg > 0, "test did not cross ring boundary"

    # Wider block_table_cols triggers a separate graph entry
    x2 = torch.randn(1, seqlen, H, dtype = torch.float16, device = device)
    bt32 = torch.zeros(1, 32, dtype = torch.int32)
    cs2 = torch.tensor([rs_g.position], dtype = torch.int32)
    out_w = graph_cache.run(
        model_g, x2,
        {"attn_mode": "flash_attn", "block_table": bt32, "cache": rc_g, "cache_seqlens": cs2, "positions": cs2, "recurrent_states": [rs_g]},
        1, 6,
    )
    assert out_w is not None
    assert graph_cache.stats["warmups"] == 4


# ---------------------------------------------------------------------------
# 4. RowTable EXL3_HOST_MEM_RESERVE_MB=4096 + batched PLE parity
# ---------------------------------------------------------------------------

@pytest.mark.nogpu
def test_row_table_default_host_mem_reserve_4096(monkeypatch):
    import exllamav3.modules.row_table as rt_mod
    import exllamav3.util.memory as mem_mod

    monkeypatch.delenv("EXL3_HOST_MEM_RESERVE_MB", raising = False)

    seen_budgets = []
    class _FakeCache:
        def __init__(self, num_rows, row_bytes, budget):
            seen_budgets.append(budget)
            self.cap = budget // row_bytes
            self.row_bytes = row_bytes
            self.direct = False
        def clear(self):
            pass

    monkeypatch.setattr(rt_mod, "_NgramRowCache", _FakeCache)

    rt = RowTable("test", ["test.weight"])
    rt.on_disk = True
    rt.num_rows = 10000
    rt.stores = [SimpleNamespace(row_bytes = 1024)]

    # Available RAM = 3500 MiB (above old 2048 MiB default, below new 4096 MiB default) -> refused!
    monkeypatch.setattr(mem_mod, "host_memory_available", lambda: 3500 << 20)
    assert rt.enable_cache(cache_mb = 256) == 0
    assert seen_budgets == []

    # Available RAM = 4224 MiB -> clamped to 128 MiB (4224 - 4096)
    monkeypatch.setattr(mem_mod, "host_memory_available", lambda: 4224 << 20)
    cap = rt.enable_cache(cache_mb = 512)
    assert cap > 0
    assert seen_budgets == [128 << 20]


def _make_gpu_ple_layer(device: torch.device, *, with_conv: bool, hc_mult: int = 4, hidden: int = 64, ple_dim: int = 32):
    from exllamav3.modules.ple import PLELayer
    from exllamav3.modules import RMSNorm

    torch.manual_seed(77 + int(with_conv))
    layer = object.__new__(PLELayer)
    layer.stub = False
    layer.tp_owner = None
    layer.stateless = False
    layer.layer_idx = -1
    layer.hc_mult = hc_mult
    layer.hidden_size = hidden
    layer.head_norm = None
    layer.value_norm = None
    layer.branch_scales = None
    layer.mm_gate_off = False
    layer.mm_token_id = None
    layer.off_token_id = None
    layer.token_map = None
    layer.gate_scale = 1.0 / (hidden ** 0.5)
    layer.conv_dilation = 1
    layer.conv_kernel_size = 4 if with_conv else 0
    layer.conv_state_len = (layer.conv_kernel_size - 1) * layer.conv_dilation if with_conv else 0
    layer._dec_key_buf = None
    layer._dec_val_buf = None
    layer._dec_history = None
    layer._lora_epoch = runtime_lora_epoch()
    layer._lora_any = False

    hc = hc_mult * hidden
    # Simple deterministic n-gram embedding mock producing (bsz, seq, ple_dim) fp16
    emb_table = torch.randn(256, ple_dim, dtype = torch.float16, device = device) * 0.2
    ctx = 2
    class _StubPLEEmb:
        context_len = ctx
        eos_token_id = 0
        def forward(self, history, params):
            toks = history[:, ctx:].to(device)
            return emb_table[toks % 256]
    layer.ple_embedding = _StubPLEEmb()

    def _make_norm(size):
        n = object.__new__(RMSNorm)
        n.weight = torch.nn.Parameter(torch.randn(size, dtype = torch.float16, device = device) * 0.1)
        n.rms_norm_eps = 1e-6
        n.constant_bias = 1.0
        n.span_heads = False
        n.out_dtype = torch.float
        n.device = device
        def _fwd(t, params, out_dtype = None):
            tf = t.float()
            w = (n.weight.data.float() + n.constant_bias).view(*([1] * (t.dim() - 2)), hc_mult, hidden) if t.dim() == 4 else (n.weight.data.float() + n.constant_bias)
            y = tf * torch.rsqrt(tf.pow(2).mean(dim = -1, keepdim = True) + n.rms_norm_eps) * w
            return y.to(out_dtype or torch.float)
        n.forward = _fwd
        return n

    layer.norm_key = _make_norm(hc)
    layer.norm_query = _make_norm(hc)

    def _make_fp16_linear(in_f, out_f):
        w = torch.randn(in_f, out_f, dtype = torch.float16, device = device) * 0.1
        inner = SimpleNamespace(bias = None, staged_weight = lambda: w)
        return SimpleNamespace(
            quant_type = "fp16",
            inner = inner,
            loras = [],
            forward = lambda x, params: x.half() @ w,
        )

    if with_conv:
        layer.kv_proj = None
        layer.key_proj = _make_fp16_linear(ple_dim, hc)
        layer.value_proj = _make_fp16_linear(ple_dim, hidden)
        layer.norm_conv = _make_norm(hc)
        layer.conv_w = torch.randn(hc, 1, layer.conv_kernel_size, dtype = torch.float16, device = device) * 0.1
    else:
        layer.kv_proj = _make_fp16_linear(ple_dim, hc + hidden)
        layer.key_proj = None
        layer.value_proj = None
        layer.norm_conv = None
        layer.conv_w = None

    return layer


@pytest.mark.parametrize("bsz,seq,slots,save_history", [
    (4, 1, [0, 1, 2, 3], False),
    (4, 4, [0, 1, 2, 3], True),
    (4, 2, [3, 0, 2, 1], False),
])
def test_ple_batched_convless_decode_fast_path_gpu_parity(device, bsz, seq, slots, save_history):
    layer = _make_gpu_ple_layer(device, with_conv = False)
    H, D = layer.hc_mult, layer.hidden_size
    ctx = layer.ple_embedding.context_len
    n_slots = max(slots) + 1

    id_state_fast = torch.randint(0, 100, (n_slots, ctx + seq + 4), dtype = torch.int64)
    id_state_ref = id_state_fast.clone()
    rsl_fast = SimpleNamespace(get_state_tensors = lambda: (None, id_state_fast))
    rc_fast = SimpleNamespace(get_recurrent_layer = lambda key: rsl_fast)
    rsg_fast = [SimpleNamespace(cache = rc_fast, slot = s, exported = False) for s in slots]

    torch.manual_seed(202)
    x_fast = torch.randn(bsz, seq, H, D, dtype = torch.float32, device = device)
    x_ref = x_fast.clone()
    ids = torch.randint(1, 200, (bsz, seq), dtype = torch.int64)

    params_fast = {"input_ids": ids, "recurrent_states": rsg_fast, "recurrent_history": save_history}
    out_fast = layer.forward(x_fast, params_fast)

    # Reference path: exact op-by-op forward_streams_reference
    prev = torch.stack([id_state_ref[s, :ctx] for s in slots])
    hist = torch.cat((prev, ids), dim = 1)
    emb = layer.ple_embedding.forward(hist, {})
    delta_ref, _ = layer.forward_streams_reference(x_ref, emb, {})
    out_ref = x_ref + delta_ref
    for i, s in enumerate(slots):
        if save_history:
            wi = min(id_state_ref.shape[-1], hist.shape[-1])
            id_state_ref[s, -wi:].copy_(hist[i, -wi:])
        else:
            id_state_ref[s, :ctx].copy_(hist[i, -ctx:])

    max_abs_diff = (out_fast - out_ref).abs().max().item()
    assert max_abs_diff < 5e-3, f"batched conv-less PLE max_abs_diff={max_abs_diff}"
    assert torch.equal(id_state_fast, id_state_ref)


@pytest.mark.parametrize("bsz,seq,slots,save_history", [
    (4, 1, [0, 1, 2, 3], False),
    (4, 4, [0, 1, 2, 3], True),
    (4, 2, [3, 0, 2, 1], False),
])
def test_ple_batched_conv_state_gather_scatter_gpu_parity(device, bsz, seq, slots, save_history):
    layer = _make_gpu_ple_layer(device, with_conv = True)
    H, D = layer.hc_mult, layer.hidden_size
    hc = H * D
    ctx = layer.ple_embedding.context_len
    win = layer.conv_state_len
    n_slots = max(slots) + 1

    torch.manual_seed(303)
    conv_fast = torch.randn(n_slots, hc, win + seq + 4, dtype = torch.float16, device = device) * 0.2
    conv_ref = conv_fast.clone()
    id_fast = torch.randint(0, 100, (n_slots, ctx + seq + 4), dtype = torch.int64)
    id_ref = id_fast.clone()

    rsl_fast = SimpleNamespace(get_state_tensors = lambda: (conv_fast, id_fast))
    rc_fast = SimpleNamespace(get_recurrent_layer = lambda key: rsl_fast)
    rsg_fast = [SimpleNamespace(cache = rc_fast, slot = s, exported = False) for s in slots]

    x_fast = torch.randn(bsz, seq, H, D, dtype = torch.float32, device = device)
    x_ref = x_fast.clone()
    ids = torch.randint(1, 200, (bsz, seq), dtype = torch.int64)

    params_fast = {"input_ids": ids, "recurrent_states": rsg_fast, "recurrent_history": save_history}
    out_fast = layer.forward(x_fast, params_fast)

    # Reference path
    prev = torch.stack([id_ref[s, :ctx] for s in slots])
    hist = torch.cat((prev, ids), dim = 1)
    emb = layer.ple_embedding.forward(hist, {})
    cs_ref = torch.stack([conv_ref[s, :, :win] for s in slots])
    delta_ref, conv_stream_ref = layer.forward_streams_reference(x_ref, emb, {}, conv_state = cs_ref)
    out_ref = x_ref + delta_ref
    for i, s in enumerate(slots):
        if save_history:
            w = min(conv_ref.shape[-1], conv_stream_ref.shape[-1])
            conv_ref[s, :, -w:].copy_(conv_stream_ref[i, :, -w:])
            wi = min(id_ref.shape[-1], hist.shape[-1])
            id_ref[s, -wi:].copy_(hist[i, -wi:])
        else:
            conv_ref[s, :, :win].copy_(conv_stream_ref[i, :, -win:])
            id_ref[s, :ctx].copy_(hist[i, -ctx:])

    max_abs_diff = (out_fast - out_ref).abs().max().item()
    assert max_abs_diff < 5e-3, f"batched conv PLE max_abs_diff={max_abs_diff}"
    conv_diff = (conv_fast.float() - conv_ref.float()).abs().max().item()
    assert conv_diff < 5e-3, f"batched conv_state max_abs_diff={conv_diff}"
    assert torch.equal(id_fast, id_ref)

"""Parity and rewind tests for fused ROCm GDN step and MoeScratch epoch/reservation."""

from __future__ import annotations

import math
import types

import pytest
import torch
from torch import nn

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.gated_delta_net import GatedDeltaNet, GDNLayerState, GDNState
from exllamav3.modules.gated_rmsnorm import GatedRMSNorm
from exllamav3.modules.linear import Linear
from exllamav3.modules.quant import LinearFP16
from exllamav3.modules.quant.fitq2 import LinearFITQ2
from exllamav3.modules.quant.fitq2_spec import FITQ2_CODES
from exllamav3.util.backend import gfx_arch


def _make_fp16_linear(device: torch.device, key: str, in_f: int, out_f: int, out_dtype: torch.dtype,
                      gen: torch.Generator, with_bias: bool = False) -> Linear:
    lin = Linear(None, key, in_f, out_f, qmap = None, pad_to = 1, out_dtype = out_dtype)
    w = (torch.randn((in_f, out_f), generator = gen) * (1.0 / math.sqrt(in_f))).to(device = device, dtype = torch.half)
    b = (torch.randn((out_f,), generator = gen) * 0.05).to(device = device, dtype = torch.half) if with_bias else None
    lin.inner = LinearFP16(
        in_f, out_f, w.contiguous(), b,
        full_in_features = in_f, full_out_features = out_f,
        first_in_feature = 0, first_out_feature = 0,
        out_dtype = out_dtype, key = key,
    )
    lin.quant_type = "fp16"
    lin.device = device
    return lin


def _make_gdn_module(
    device: torch.device,
    hidden_size: int = 256,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    conv_kernel_size: int = 4,
    norm_w_dtype: torch.dtype = torch.float,
    a_log_dtype: torch.dtype = torch.float,
    seed: int = 123,
) -> GatedDeltaNet:
    gen = torch.Generator(device = "cpu").manual_seed(seed)
    k_hd = 128
    v_hd = 128
    fdim_qkv = 2 * num_k_heads * k_hd + num_v_heads * v_hd
    v_dim = num_v_heads * v_hd

    qkv_proj = _make_fp16_linear(device, "gdn.qkv", hidden_size, fdim_qkv, torch.half, gen)
    z_proj = _make_fp16_linear(device, "gdn.z", hidden_size, v_dim, torch.float, gen)
    b_proj = _make_fp16_linear(device, "gdn.b", hidden_size, num_v_heads, torch.float, gen)
    a_proj = _make_fp16_linear(device, "gdn.a", hidden_size, num_v_heads, torch.float, gen)
    o_proj = _make_fp16_linear(device, "gdn.o", v_dim, hidden_size, torch.half, gen)

    norm = GatedRMSNorm(None, "gdn.norm", rms_norm_eps = 1e-6, out_dtype = torch.half, groups = 1,
                        gate_first = False, gate_activation = "silu")
    norm.device = device
    norm.weight = nn.Parameter(
        (0.5 + torch.rand((v_hd,), generator = gen)).to(device = device, dtype = norm_w_dtype).contiguous(),
        requires_grad = False,
    )

    conv_w = (torch.randn((fdim_qkv, 1, conv_kernel_size), generator = gen) * 0.25).to(
        device = device, dtype = torch.bfloat16).contiguous()
    dt_bias = (torch.randn((num_v_heads,), generator = gen) * 0.2).to(
        device = device, dtype = torch.bfloat16).contiguous()
    a_log = (torch.randn((num_v_heads,), generator = gen) * 0.2 - 1.0).to(
        device = device, dtype = a_log_dtype).contiguous()

    mod = GatedDeltaNet(
        config = None,
        key = "gdn",
        layer_idx = 0,
        hidden_size = hidden_size,
        k_head_dim = k_hd,
        v_head_dim = v_hd,
        num_k_heads = num_k_heads,
        num_v_heads = num_v_heads,
        rms_norm_eps = 1e-6,
        conv_kernel_size = conv_kernel_size,
        a_log = a_log,
        dt_bias = dt_bias,
        conv1d_weight = conv_w,
        conv1d_bias = None,
        qkv_proj = qkv_proj,
        z_proj = z_proj,
        b_proj = b_proj,
        a_proj = a_proj,
        norm = norm,
        o_proj = o_proj,
        out_dtype = torch.half,
    )
    mod.device = device
    mod.conv1d_weight_flat = mod.conv1d_weight.squeeze(1).contiguous()
    mod.dt_bias_bc_filled = True
    return mod


class _MiniCache:
    def __init__(self, rsl: GDNLayerState):
        self.model = types.SimpleNamespace(loaded_tp = False)
        self._layers = {(0, 0): rsl}

    def get_recurrent_layer(self, key):
        return self._layers[key]

    def get_all_recurrent_layers(self):
        return self._layers


def _make_state_and_params(
    mod: GatedDeltaNet,
    device: torch.device,
    bsz: int,
    max_history: int,
    state_dtype: torch.dtype,
    save_history: bool,
    seed: int = 999,
):
    gen = torch.Generator(device = "cpu").manual_seed(seed)
    rsl = GDNLayerState(mod, max_batch_size = bsz, max_history = max_history, cache_id = 0, state_dtype = state_dtype)
    rsl.alloc(device)
    # Seed non-zero initial conv and recurrent states so state transitions are non-trivial.
    rsl.conv_state.copy_((torch.randn(rsl.conv_state.shape, generator = gen) * 0.25).bfloat16())
    rsl.recurrent_state.copy_((torch.randn(rsl.recurrent_state.shape, generator = gen) * 0.1).to(state_dtype))

    cache = _MiniCache(rsl)
    states = [GDNState(cache, slot = i, position = 0, clear = False) for i in range(bsz)]

    conv_slots = torch.arange(bsz, dtype = torch.int32, device = device)
    if save_history:
        scan_out = torch.tensor([st.scratch_row() for st in states], dtype = torch.int32, device = device)
        scan_in = torch.tensor([st.base_row() for st in states], dtype = torch.int32, device = device)
    else:
        scan_out = torch.tensor([st.base_row() for st in states], dtype = torch.int32, device = device)
        scan_in = None

    params = {
        "recurrent_states": states,
        "recurrent_slots": conv_slots,
        "recurrent_slots_scan": scan_out,
        "recurrent_history": save_history,
    }
    if scan_in is not None:
        params["recurrent_slots_scan_in"] = scan_in
    return rsl, states, params


@pytest.mark.parametrize("bsz", [1, 4, 8, 16])
@pytest.mark.parametrize("seqlen", [1, 8, 16])
@pytest.mark.parametrize("save_history", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.half, torch.float])
@torch.inference_mode()
def test_gdn_rocm_fused_step_kernel_parity(device, bsz, seqlen, save_history, state_dtype):
    """Direct kernel parity: ext.gdn_rocm_fused_step vs the 5 unfused kernels."""
    assert hasattr(ext, "gdn_rocm_fused_step"), "Extension missing gdn_rocm_fused_step"
    gen = torch.Generator(device = "cpu").manual_seed(1000 + bsz * 37 + seqlen * 7 + int(save_history))
    k_in = 256
    nk, nv, hd = 4, 32, 128
    dim = (2 * nk + nv) * hd
    conv_k = 4
    max_hist = 16
    state_cols = conv_k + max_hist

    x = (torch.randn((bsz, seqlen, k_in), generator = gen) * 0.5).to(device = device, dtype = torch.half).contiguous()
    ba_wt = (torch.randn((2 * nv, k_in), generator = gen) * (1.0 / math.sqrt(k_in))).to(
        device = device, dtype = torch.half).contiguous()
    dt_bias = (torch.randn((nv,), generator = gen) * 0.2).to(device = device, dtype = torch.bfloat16).contiguous()
    a_log = (torch.randn((nv,), generator = gen) * 0.2 - 1.0).to(device = device, dtype = torch.float).contiguous()
    qkv = (torch.randn((bsz, seqlen, dim), generator = gen) * 0.4).to(device = device, dtype = torch.half).contiguous()
    conv_w = (torch.randn((dim, conv_k), generator = gen) * 0.25).to(
        device = device, dtype = torch.bfloat16).contiguous()
    z = (torch.randn((bsz, seqlen, nv, hd), generator = gen) * 0.5).to(device = device, dtype = torch.float).contiguous()
    norm_w = (0.5 + torch.rand((hd,), generator = gen)).to(device = device, dtype = torch.float).contiguous()

    conv_state0 = (torch.randn((bsz, dim, state_cols), generator = gen) * 0.25).to(
        device = device, dtype = torch.bfloat16).contiguous()
    rec_state0 = (torch.randn((2 * bsz, 1, nv, hd, hd), generator = gen) * 0.1).to(
        device = device, dtype = state_dtype).contiguous()

    conv_slots = torch.arange(bsz, dtype = torch.int32, device = device)
    slots_in = torch.arange(0, 2 * bsz, 2, dtype = torch.int32, device = device)
    slots_out = slots_in + (1 if save_history else 0)

    # Unfused reference
    cs_ref = conv_state0.clone()
    rs_ref = rec_state0.clone()
    ba_ref = torch.empty((bsz, seqlen, 2 * nv), dtype = torch.float, device = device)
    ext.gdn_ba_gemv(x, ba_wt, None, ba_ref)
    beta_ref = torch.empty((bsz, seqlen, nv), dtype = torch.bfloat16, device = device)
    g_ref = torch.empty((bsz, seqlen, nv), dtype = torch.float, device = device)
    ext.gated_delta_net_fused_op_2(ba_ref[:, :, :nv], ba_ref[:, :, nv:], dt_bias, a_log, beta_ref, g_ref, 1.0)
    conv_out_ref = torch.empty((bsz, seqlen, dim), dtype = torch.bfloat16, device = device)
    ext.cuda_causal_conv1d_update(qkv, cs_ref, conv_slots, conv_w, None, conv_out_ref,
                                  True, save_history, False, None, True, 0)
    cao_ref = torch.empty((bsz, seqlen, nv, hd), dtype = torch.bfloat16, device = device)
    ext.cuda_recurrent_gated_delta_rule(
        conv_out_ref, g_ref, beta_ref, rs_ref, cao_ref,
        nk, nv, hd, hd, slots_out, save_history, slots_in if save_history else None,
    )
    out_ref = torch.empty((bsz, seqlen, nv, hd), dtype = torch.half, device = device)
    ext.gated_rms_norm(cao_ref, norm_w, out_ref, z, 1e-6, 0.0, 1, False, 0)
    out_ref = out_ref.view(bsz, seqlen, nv * hd)

    # Fused path
    cs_fus = conv_state0.clone()
    rs_fus = rec_state0.clone()
    conv_out_fus = torch.empty((bsz, seqlen, dim), dtype = torch.bfloat16, device = device)
    beta_fus = torch.empty((bsz, seqlen, nv), dtype = torch.bfloat16, device = device)
    g_fus = torch.empty((bsz, seqlen, nv), dtype = torch.float, device = device)
    out_fus = torch.empty((bsz, seqlen, nv * hd), dtype = torch.half, device = device)
    ext.gdn_rocm_fused_step(
        x, ba_wt, None, dt_bias, a_log, qkv,
        cs_fus, conv_slots, conv_w, None, conv_out_fus,
        beta_fus, g_fus, rs_fus, z, norm_w, out_fus,
        nk, nv, 1.0, 1e-6, 0.0,
        slots_out, save_history, False, save_history, slots_in if save_history else None,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(cs_fus, cs_ref), "conv_state mismatch"
    assert torch.equal(conv_out_fus, conv_out_ref), "conv_out mismatch"
    assert (beta_fus.float() - beta_ref.float()).abs().max().item() < 1e-3, "beta mismatch"
    assert (g_fus - g_ref).abs().max().item() < 1e-4, "g mismatch"
    rs_diff = (rs_fus.float() - rs_ref.float()).abs().max().item()
    out_diff = (out_fus.float() - out_ref.float()).abs().max().item()
    out_rel = ((out_fus.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6)).item()
    assert rs_diff < 1e-3, f"recurrent_state diff {rs_diff}"
    assert out_diff < 5e-3 and out_rel < 1e-3, f"out_norm diff {out_diff}, rel {out_rel}"


@pytest.mark.parametrize("bsz", [1, 4, 8, 16])
@pytest.mark.parametrize("seqlen", [1, 8, 16])
@pytest.mark.parametrize("save_history", [False, True])
@torch.inference_mode()
def test_gdn_module_forward_and_rewind_parity(device, monkeypatch, bsz, seqlen, save_history):
    """Full GatedDeltaNet.forward A/B parity (EXL3_GDN_ROCM_FUSED=1 vs 0) + rewind() parity."""
    mod = _make_gdn_module(device, hidden_size = 256, num_k_heads = 4, num_v_heads = 32, seed = 42)
    gen = torch.Generator(device = "cpu").manual_seed(2000 + bsz * 17 + seqlen)
    x = (torch.randn((bsz, seqlen, mod.hidden_size), generator = gen) * 0.5).to(
        device = device, dtype = torch.half).contiguous()

    max_hist = max(16, seqlen)
    rsl_unfused, states_unfused, params_unfused = _make_state_and_params(
        mod, device, bsz, max_hist, torch.half, save_history, seed = 777)
    rsl_fused, states_fused, params_fused = _make_state_and_params(
        mod, device, bsz, max_hist, torch.half, save_history, seed = 777)

    monkeypatch.setenv("EXL3_GDN_ROCM_FUSED", "0")
    y_unfused = mod.forward(x, params_unfused)

    monkeypatch.setenv("EXL3_GDN_ROCM_FUSED", "1")
    y_fused = mod.forward(x, params_fused)
    torch.cuda.synchronize(device)

    out_diff = (y_fused.float() - y_unfused.float()).abs().max().item()
    out_rel = ((y_fused.float() - y_unfused.float()).norm() / y_unfused.float().norm().clamp_min(1e-6)).item()
    rec_diff = (rsl_fused.recurrent_state.float() - rsl_unfused.recurrent_state.float()).abs().max().item()
    assert out_diff < 5e-3 and out_rel < 1e-3, f"module output diff {out_diff}, rel {out_rel}"
    assert rec_diff < 1e-3, f"module recurrent_state diff {rec_diff}"
    assert torch.equal(rsl_fused.conv_state, rsl_unfused.conv_state), "module conv_state mismatch"

    if save_history and seqlen > 1:
        # Simulate speculative draft rejection: keep first prefix = seqlen // 2 tokens, rewind the rest.
        reject = seqlen - (seqlen // 2)
        for i in range(bsz):
            for st in (states_unfused[i], states_fused[i]):
                st.position += seqlen
                st.last_history = seqlen - 1
                st.spec_row = i
                st.spec_shape = (bsz, seqlen, 1)
                st.rewind(reject)
        torch.cuda.synchronize(device)

        assert torch.equal(rsl_fused.conv_state, rsl_unfused.conv_state), "post-rewind conv_state mismatch"
        rw_diff = (rsl_fused.recurrent_state.float() - rsl_unfused.recurrent_state.float()).abs().max().item()
        assert rw_diff < 1e-3, f"post-rewind recurrent_state diff {rw_diff}"

        # Also cross-check against a fresh non-history pass over the accepted prefix only.
        prefix = seqlen - reject
        rsl_ref, states_ref, params_ref = _make_state_and_params(
            mod, device, bsz, max_hist, torch.half, False, seed = 777)
        monkeypatch.setenv("EXL3_GDN_ROCM_FUSED", "1")
        mod.forward(x[:, :prefix].contiguous(), params_ref)
        torch.cuda.synchronize(device)

        k_conv = mod.conv_kernel_size
        # At M=bsz*seqlen=32 vs prefix M=16, in_proj_qkv switches between rocBLAS and skinny-M WMMA (<=1 ULP bf16).
        conv_rw_diff = (rsl_fused.conv_state[:, :, :k_conv].float() - rsl_ref.conv_state[:, :, :k_conv].float()).abs().max().item()
        assert conv_rw_diff < 2e-2, f"rewound conv window vs prefix-only pass diff {conv_rw_diff}"
        for i in range(bsz):
            live_fus = rsl_fused.recurrent_state[states_fused[i].base_row()]
            live_ref = rsl_ref.recurrent_state[states_ref[i].base_row()]
            p_diff = (live_fus.float() - live_ref.float()).abs().max().item()
            assert p_diff < 1e-3, f"rewound state vs prefix pass diff {p_diff} at slot {i}"


@pytest.mark.parametrize("seqlen", [1, 8, 16])
@pytest.mark.parametrize("save_history", [False, True])
@torch.inference_mode()
def test_gdn_module_sigmoid_gate_parity(device, monkeypatch, seqlen, save_history):
    """Qwen4 uses gate_activation='sigmoid' on GatedRMSNorm; verify fused GDN fires and matches unfused."""
    mod = _make_gdn_module(device, hidden_size = 256, num_k_heads = 4, num_v_heads = 32, seed = 99)
    mod.norm.gate_activation = "sigmoid"
    gen = torch.Generator(device = "cpu").manual_seed(3000 + seqlen)
    x = (torch.randn((1, seqlen, mod.hidden_size), generator = gen) * 0.5).to(
        device = device, dtype = torch.half).contiguous()

    max_hist = max(16, seqlen)
    rsl_unfused, _, params_unfused = _make_state_and_params(mod, device, 1, max_hist, torch.half, save_history, seed = 888)
    rsl_fused, _, params_fused = _make_state_and_params(mod, device, 1, max_hist, torch.half, save_history, seed = 888)

    monkeypatch.setenv("EXL3_GDN_ROCM_FUSED", "0")
    y_unfused = mod.forward(x, params_unfused)

    calls = 0
    orig = ext.gdn_rocm_fused_step
    def counting(*a, **kw):
        nonlocal calls
        calls += 1
        return orig(*a, **kw)
    monkeypatch.setattr(ext, "gdn_rocm_fused_step", counting)
    monkeypatch.setenv("EXL3_GDN_ROCM_FUSED", "1")
    y_fused = mod.forward(x, params_fused)
    torch.cuda.synchronize(device)

    assert calls == 1, f"Expected fused GDN kernel to fire for sigmoid gate, got {calls} calls"
    out_diff = (y_fused.float() - y_unfused.float()).abs().max().item()
    out_rel = ((y_fused.float() - y_unfused.float()).norm() / y_unfused.float().norm().clamp_min(1e-6)).item()
    rec_diff = (rsl_fused.recurrent_state.float() - rsl_unfused.recurrent_state.float()).abs().max().item()
    assert out_diff < 5e-3 and out_rel < 1e-3, f"sigmoid output diff {out_diff}, rel {out_rel}"
    assert rec_diff < 1e-3, f"sigmoid recurrent_state diff {rec_diff}"
    assert torch.equal(rsl_fused.conv_state, rsl_unfused.conv_state)


def _make_fitq2_linear(device: torch.device, k: int, n: int, code_name: str = "fq4",
                       sign_in: torch.Tensor | None = None) -> LinearFITQ2:
    code = FITQ2_CODES[code_name]
    src = torch.randint(-(1 << 31), 1 << 31, (k // 16, n // 16, code.words), dtype = torch.int32, device = device)
    scale = (0.5 + torch.rand(n, device = device)) / math.sqrt(k)
    if sign_in is None:
        sign_in = torch.randint(-(1 << 31), 1 << 31, (k // 32,), dtype = torch.int32, device = device)
    out_signs = torch.randint(-(1 << 31), 1 << 31, (n // 32,), dtype = torch.int32, device = device)
    return LinearFITQ2(src, scale, sign_in, out_signs, code_name, rot_in = 128, rot_out = 128, out_dtype = torch.half)


@torch.inference_mode()
def test_fitq2_moe_scratch_reserve_and_epoch(device):
    """MoeScratch pre-reservation keeps fitq2_moe_scratch_epoch() stable across decode/verify ops."""
    if not (torch.version.hip and getattr(ext, "HAS_FITQ2_ROCM_WMMA", False) and gfx_arch(device) == "gfx1201"):
        pytest.skip("Requires R9700 (gfx1201) with FitQ2 ROCm WMMA")

    dev_idx = device.index if device.index is not None else 0
    ep0 = ext.fitq2_moe_scratch_epoch(dev_idx)
    assert isinstance(ep0, int) and ep0 >= 0

    # Reserve for M <= 16, 16 experts, top_k=4, interm=256 (defaults max_k/max_h >= 4096)
    ep1 = ext.fitq2_moe_scratch_reserve(16, 16, 4, 256, 512, 512, 1024, dev_idx)
    assert ep1 >= ep0
    assert ext.fitq2_moe_scratch_epoch(dev_idx) == ep1

    # Re-reserving with identical or smaller bounds must be a no-op (zero reallocations -> same epoch).
    ep2 = ext.fitq2_moe_scratch_reserve(8, 16, 4, 256, 512, 512, 1024, dev_idx)
    assert ep2 == ep1
    assert ext.fitq2_moe_scratch_epoch(dev_idx) == ep1

    # Running Fitq2GemvPlan + fitq2_moe_decode (bsz=1 and bsz=8) + fitq2_shared_mlp_decode within reserved bounds
    # must NOT grow MoeScratch or bump epoch.
    k_in, interm, h_out, num_experts, top_k = 512, 256, 512, 16, 4
    sign_gu = torch.randint(-(1 << 31), 1 << 31, (k_in // 32,), dtype = torch.int32, device = device)
    sign_dn = torch.randint(-(1 << 31), 1 << 31, (interm // 32,), dtype = torch.int32, device = device)

    lin = _make_fitq2_linear(device, k_in, h_out, "fq4", sign_in = sign_gu)
    plan = ext.Fitq2GemvPlan(
        [lin.streams_or_q], [lin.s_row], [lin.out_signs], lin.sign_in,
        [lin.code.code_id], [lin.unit], [False], [False],
    )
    for m in (1, 8, 16):
        x = torch.randn((m, k_in), dtype = torch.half, device = device)
        _ = plan.run(x)
    assert ext.fitq2_moe_scratch_epoch(dev_idx) == ep1

    gates = [_make_fitq2_linear(device, k_in, interm, "fq4", sign_in = sign_gu) for _ in range(num_experts)]
    ups = [_make_fitq2_linear(device, k_in, interm, "fq4", sign_in = sign_gu) for _ in range(num_experts)]
    downs = [_make_fitq2_linear(device, interm, h_out, "fq4", sign_in = sign_dn) for _ in range(num_experts)]

    def _tbl(ms, k, n):
        return ext.fitq2_build_expert_table(
            [m.streams_or_q for m in ms], [m.s_row for m in ms], [m.out_signs for m in ms],
            [m.code.code_id for m in ms], [m.unit for m in ms], [False] * len(ms), k, n,
        )

    g_tbl = _tbl(gates, k_in, interm)
    u_tbl = _tbl(ups, k_in, interm)
    d_tbl = _tbl(downs, interm, h_out)
    sh_g = _tbl([gates[0]], k_in, interm)
    sh_u = _tbl([ups[0]], k_in, interm)
    sh_d = _tbl([downs[0]], interm, h_out)
    sh_gw = torch.randn((k_in,), dtype = torch.half, device = device)

    for bsz in (1, 8, 16):
        x = torch.randn((bsz, k_in), dtype = torch.half, device = device)
        sel = torch.randint(0, num_experts, (bsz, top_k), dtype = torch.long, device = device)
        rw = torch.softmax(torch.randn((bsz, top_k), dtype = torch.float, device = device), dim = -1)
        out = torch.zeros((bsz, h_out), dtype = torch.float, device = device)
        ext.fitq2_moe_decode(
            x, sel, rw, g_tbl, u_tbl, d_tbl, sign_gu, sign_dn, out,
            num_experts, k_in, interm, h_out, 0, 0.0,
            sh_g, sh_u, sh_d, sign_gu, sign_dn, sh_gw,
        )
        ext.fitq2_shared_mlp_decode(
            x, sh_g, sh_u, sh_d, sign_gu, sign_dn, sh_gw, out,
            k_in, interm, h_out, 0, 0.0,
        )
    torch.cuda.synchronize(device)
    assert ext.fitq2_moe_scratch_epoch(dev_idx) == ep1, "MoeScratch epoch changed inside reserved bounds"

    # Growing beyond the reserved envelope MUST strictly increment epoch.
    ep3 = ext.fitq2_moe_scratch_reserve(64, 256, 8, 512, 4096, 4096, 2048, dev_idx)
    assert ep3 > ep1
    assert ext.fitq2_moe_scratch_epoch(dev_idx) == ep3

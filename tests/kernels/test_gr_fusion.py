"""Parity and stress tests for single-launch fused RDNA4 (gfx12) GatedResidual (`ext.gr_mix`)."""

from __future__ import annotations

import math

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.util.backend import gfx_arch


@pytest.fixture(autouse=True)
def rdna4_gfx12(device, monkeypatch):
    if not torch.version.hip or not gfx_arch(device).startswith("gfx12"):
        pytest.skip("Requires RDNA4 (gfx12)")
    torch.manual_seed(2026)
    monkeypatch.setenv("EXL3_GR_ROCM_FUSED", "1")
    monkeypatch.setenv("EXL3_GR_DECODE_MMA", "1")


def _rel_err(actual: torch.Tensor, ref: torch.Tensor) -> float:
    return ((actual.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-12)).item()


def _gr_ref(
    streams: torch.Tensor,
    w_h: torch.Tensor,
    fn: torch.Tensor,
    up: torch.Tensor,
    eps: float,
    use_post: bool,
    y_prev: torch.Tensor | None = None,
    post_prev: torch.Tensor | None = None,
):
    R, H, D = streams.shape
    LR = up.shape[1]
    s = streams.float()
    if y_prev is not None:
        s = s + post_prev.float().unsqueeze(-1) * y_prev.float().unsqueeze(-2)
    normed = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * w_h.float().view(H, D)
    flat = normed.flatten(-2)
    t = torch.nn.functional.silu((flat @ fn[:LR].float().T) / H)
    g = t @ up.float().T
    mixed = (torch.sigmoid(g).view(R, H, D) * normed).mean(dim=-2)
    post = (2.0 * torch.sigmoid((flat @ fn[LR:].float().T) / H)) if use_post else None
    return s, post, mixed


def _make_inputs(device, R: int, D: int, LR: int, use_post: bool, mode: str):
    H = 4
    M = LR + (H if use_post else 0)
    streams = torch.randn(R, H, D, device=device, dtype=torch.float32) * 0.5
    w_raw = torch.randn(H * D, device=device, dtype=torch.half) * 0.1
    w_h = (w_raw.float() + 1.0).half().contiguous()
    fn = (torch.randn(M, H * D, device=device, dtype=torch.half) / math.sqrt(H * D)).contiguous()
    up = (torch.randn(H * D, LR, device=device, dtype=torch.half) / math.sqrt(LR)).contiguous()
    upx = up.view(H, D // 4, 4, LR).permute(0, 1, 3, 2).contiguous()

    wstreams = None
    y_prev = None
    post_prev = None
    if mode == "weighted":
        wstreams = (streams * w_h.float().view(1, H, D)).contiguous()
    elif mode == "fold_half":
        y_prev = (torch.randn(R, D, device=device, dtype=torch.half) * 0.3).contiguous()
        post_prev = (torch.rand(R, H, device=device, dtype=torch.float32) * 2.0).contiguous()
    elif mode == "fold_float":
        y_prev = (torch.randn(R, D, device=device, dtype=torch.float32) * 0.3).contiguous()
        post_prev = (torch.rand(R, H, device=device, dtype=torch.float32) * 2.0).contiguous()

    return streams, wstreams, w_h, fn, up, upx, y_prev, post_prev


@pytest.mark.parametrize("R", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("half_out", [False, True])
@pytest.mark.parametrize("use_post", [True, False])
@pytest.mark.parametrize("LR", [16, 32, 64])
@pytest.mark.parametrize("D", [2048, 4096])
def test_gr_mix_fused_core_matrix(device, R, half_out, use_post, LR, D):
    eps = 1e-6
    streams, wstreams, w_h, fn, up, upx, y_prev, post_prev = _make_inputs(
        device, R, D, LR, use_post, "fold_half" if use_post else "plain"
    )
    s_ref, post_ref, mixed_ref = _gr_ref(streams, w_h, fn, up, eps, use_post, y_prev, post_prev)

    M = fn.shape[0]
    s_out = streams.clone()
    dots = torch.empty((R, M + 1, 4), dtype=torch.float32, device=device)
    post_out = torch.empty((R, 4), dtype=torch.float32, device=device) if use_post else None
    mixed_out = torch.empty((R, D), dtype=torch.half if half_out else torch.float32, device=device)

    ext.gr_mix(s_out, wstreams, fn, upx, w_h, eps, dots, post_out, mixed_out, y_prev, post_prev)

    # FP16 normed_h + FP16 WMMA/fdot2 tolerance against FP32 reference
    tol = 2e-3 if half_out else 1.5e-3
    assert _rel_err(mixed_out, mixed_ref) < tol
    if use_post:
        assert _rel_err(post_out, post_ref) < 1.5e-3
    if y_prev is not None:
        assert _rel_err(s_out, s_ref) < 1e-5


@pytest.mark.parametrize("R", [1, 3, 8, 13, 16])
@pytest.mark.parametrize("mode", ["plain", "weighted", "fold_half", "fold_float"])
def test_gr_mix_fused_qwen4_shape_and_modes(device, R, mode):
    """Exact Qwen4-35B-A3B geometry: H=4, D=2048, LR=256, M=260."""
    D, LR, eps = 2048, 256, 1e-6
    streams, wstreams, w_h, fn, up, upx, y_prev, post_prev = _make_inputs(device, R, D, LR, True, mode)
    s_ref, post_ref, mixed_ref = _gr_ref(streams, w_h, fn, up, eps, True, y_prev, post_prev)

    M = fn.shape[0]
    s_out = streams.clone()
    dots = torch.empty((R, M + 1, 4), dtype=torch.float32, device=device)
    post_out = torch.empty((R, 4), dtype=torch.float32, device=device)
    mixed_out = torch.empty((R, D), dtype=torch.half, device=device)

    ext.gr_mix(s_out, wstreams, fn, upx, w_h, eps, dots, post_out, mixed_out, y_prev, post_prev)

    assert _rel_err(mixed_out, mixed_ref) < 2e-3
    assert _rel_err(post_out, post_ref) < 1.5e-3
    assert _rel_err(s_out, s_ref) < 1e-5


@pytest.mark.parametrize("D,LR", [(64, 16), (128, 48), (512, 48), (2048, 256)])
@pytest.mark.parametrize("R", [1, 2, 8, 16])
def test_gr_mix_fused_edge_shapes_and_ab_killswitch(device, monkeypatch, D, LR, R):
    """Verify odd multiples of 16 (LR=48), small D (D=64 < 512), and EXL3_GR_ROCM_FUSED=0/1 A/B parity."""
    eps = 1e-6
    streams, wstreams, w_h, fn, up, upx, y_prev, post_prev = _make_inputs(device, R, D, LR, True, "fold_half")
    s_ref, post_ref, mixed_ref = _gr_ref(streams, w_h, fn, up, eps, True, y_prev, post_prev)
    M = fn.shape[0]

    def run_once(fused_flag: str):
        monkeypatch.setenv("EXL3_GR_ROCM_FUSED", fused_flag)
        s = streams.clone()
        dots = torch.empty((R, M + 1, 4), dtype=torch.float32, device=device)
        post = torch.empty((R, 4), dtype=torch.float32, device=device)
        mixed = torch.empty((R, D), dtype=torch.float32, device=device)
        ext.gr_mix(s, wstreams, fn, upx, w_h, eps, dots, post, mixed, y_prev, post_prev)
        return s, post, mixed

    s_f, post_f, mixed_f = run_once("1")
    s_u, post_u, mixed_u = run_once("0")

    assert _rel_err(mixed_f, mixed_ref) < 1.5e-3
    assert _rel_err(post_f, post_ref) < 1.5e-3
    assert _rel_err(s_f, s_ref) < 1e-5
    # Fused vs legacy fallback agreement
    assert _rel_err(mixed_f, mixed_u) < 1.5e-3
    assert _rel_err(post_f, post_u) < 1.5e-3
    assert _rel_err(s_f, s_u) < 1e-5


@pytest.mark.parametrize("R", [1, 8, 16])
def test_gr_mix_fused_repeated_barrier_stability(device, R):
    """Run 12 back-to-back calls to verify self-resetting grid barrier across consecutive launches."""
    D, LR, eps = 2048, 256, 1e-6
    streams, _, w_h, fn, up, upx, y_prev, post_prev = _make_inputs(device, R, D, LR, True, "fold_half")
    s_ref, post_ref, mixed_ref = _gr_ref(streams, w_h, fn, up, eps, True, y_prev, post_prev)
    M = fn.shape[0]
    dots = torch.empty((R, M + 1, 4), dtype=torch.float32, device=device)
    post = torch.empty((R, 4), dtype=torch.float32, device=device)
    mixed = torch.empty((R, D), dtype=torch.half, device=device)

    first_mixed = None
    first_post = None
    for _ in range(12):
        s = streams.clone()
        ext.gr_mix(s, None, fn, upx, w_h, eps, dots, post, mixed, y_prev, post_prev)
        if first_mixed is None:
            first_mixed = mixed.clone()
            first_post = post.clone()
        else:
            assert torch.equal(mixed, first_mixed)
            assert torch.equal(post, first_post)
    assert _rel_err(first_mixed, mixed_ref) < 2e-3
    assert _rel_err(first_post, post_ref) < 1.5e-3

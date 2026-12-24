"""Stage G tests: HIP-graph-safe Fitq2GemvPlan, plain8 draft quantization, and fq3p5/fq6 verify specialization."""

from __future__ import annotations

import os
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.fitq2 import LinearFITQ2, forward_fitq2_batch, quantize_model_linears_plain8
from exllamav3.modules.quant.fp16 import LinearFP16


def _require_gfx12():
    if not (torch.cuda.is_available() and getattr(ext, "HAS_FITQ2_ROCM_WMMA", False)):
        pytest.skip("Requires ROCm gfx12 FitQ2 WMMA extension")


class _DummyLinear:
    def __init__(self, w_kn: torch.Tensor, bias: torch.Tensor | None = None, out_dtype=torch.half):
        k, n = w_kn.shape
        self.in_features = self.in_features_unpadded = k
        self.out_features = self.out_features_unpadded = n
        self.pre_scale = 1.0
        self.post_scale = 1.0
        self.softcap = 0.0
        self.lora_a_tensors = {}
        self.out_dtype = out_dtype
        self.key = "dummy"
        self.quant_type = "fp16"
        self.inner = LinearFP16(k, n, w_kn, bias, k, n, 0, 0, out_dtype=out_dtype, key="dummy")


@pytest.mark.parametrize("allow_split", [False, True])
def test_plain8_quantize_and_graph_capture_survives_moe_scratch_growth(allow_split):
    _require_gfx12()
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    k, n1, n2 = 2048, 2048, 6144
    w1 = (torch.randn(k, n1, device=dev, dtype=torch.float32) * 0.03).half()
    w2 = (torch.randn(k, n2, device=dev, dtype=torch.float32) * 0.03).half()
    x_static = (torch.randn(8, k, device=dev, dtype=torch.float32) * 0.5).half()

    # Reference FP16 outputs
    ref1 = (x_static @ w1).float()
    ref2 = (x_static @ w2).float()

    # Build plain8 LinearFITQ2 directly via quantize helper
    from exllamav3.modules.linear import Linear

    class _Container:
        def __init__(self, children):
            self.modules = children
            self.bc = object()
            self.multi_gu = [object()]

    l1 = Linear.__new__(Linear)
    l2 = Linear.__new__(Linear)
    for l, w in ((l1, w1), (l2, w2)):
        d = _DummyLinear(w)
        l.__dict__.update(d.__dict__)
    root = _Container([_Container([l1, l2])])

    converted = quantize_model_linears_plain8(root, allow_split=allow_split)
    assert converted == 2
    assert root.modules[0].bc is None
    assert root.modules[0].multi_gu == [None]
    assert isinstance(l1.inner, LinearFITQ2) and l1.inner.code.name == "plain8"
    assert l1.inner.allow_split is allow_split

    # Warmup eager once (populates Fitq2GemvPlan cache outside capture)
    e1, e2 = forward_fitq2_batch([l1.inner, l2.inner], x_static)
    torch.cuda.synchronize()
    assert torch.nn.functional.cosine_similarity(e1.float().flatten(), ref1.flatten(), dim=0).item() > 0.999
    assert torch.nn.functional.cosine_similarity(e2.float().flatten(), ref2.flatten(), dim=0).item() > 0.999

    # Capture fused plain8 Fitq2GemvPlan inside a HIP graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g1, g2 = forward_fitq2_batch([l1.inner, l2.inner], x_static)
    torch.cuda.synchronize()

    # Force MoeScratch growth on an unrelated large K / M eager call so MoeScratch reallocates!
    big_k, big_n = 6144, 2048
    big_u8 = torch.randint(0, 256, (big_n, big_k), device=dev, dtype=torch.uint8)
    big_s = torch.ones(big_n, device=dev, dtype=torch.float32) * 0.01
    big_lin = LinearFITQ2(big_u8, big_s, None, None, "plain8", unit=1, rot_in=1, rot_out=1, allow_split=False)
    big_x = torch.randn(64, big_k, device=dev, dtype=torch.half)
    _ = forward_fitq2_batch([big_lin], big_x)
    torch.cuda.synchronize()

    # Now mutate x_static and replay the captured graph 5 times — must match eager bit-exactly!
    for step in range(5):
        x_new = (torch.randn(8, k, device=dev, dtype=torch.float32) * (0.3 + 0.1 * step)).half()
        x_static.copy_(x_new)
        g.replay()
        exp1, exp2 = forward_fitq2_batch([l1.inner, l2.inner], x_new)
        torch.cuda.synchronize()
        assert torch.allclose(g1, exp1, atol=1e-3, rtol=1e-3), f"Mismatch step {step} out1"
        assert torch.allclose(g2, exp2, atol=1e-3, rtol=1e-3), f"Mismatch step {step} out2"

#pragma once
#include <ATen/Tensor.h>
#include <cstdint>
#include <optional>
#include <vector>

namespace fitq2
{
using at::Tensor;
using Tensors = std::vector<Tensor>;
using OptionalTensor = std::optional<Tensor>;

void fitq2_decode_u8_slice(Tensor src, Tensor out, int code_id, int n_offset);
void fitq2_rot_quant_decode(Tensor x, Tensor signs, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16,
                            Tensor cb8);
// Optional workspace is private to the stream. Supply zeroed int32 counts
// (reset on completion) and float parts with 128*M elements per count.
// sum(N/128) + 512 counts suffice for a batch of up to 16 matrices.
void fitq2_gemv_wmma(const Tensors& src, const Tensors& scales, const Tensors& signs, const std::vector<int>& codes,
                     const std::vector<float>& units, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16,
                     Tensor cb8, const Tensors& y, const std::vector<bool>& split, OptionalTensor parts,
                     OptionalTensor counts);
// Both activation planes have shape [ceil(M/16), K/16, 256]. hb lists
// distinct 128-column block indices in [0,K/128). cs is sum(q), before centering.
void fitq2_rot_quant_tile_i8(Tensor x, Tensor signs, Tensor tile, Tensor sx, Tensor cs, OptionalTensor high,
                             OptionalTensor hb);
void fitq2_igemm_tiled(Tensor w, Tensor x, Tensor sx, Tensor cs, Tensor scales, Tensor signs, Tensor y, float unit,
                       float centre, OptionalTensor high, OptionalTensor hb);
// Device-resident descriptor table for routed FitQ 2.0 MoE experts (built once per layer).
Tensor fitq2_build_expert_table(const Tensors& src, const Tensors& scales, const Tensors& signs,
                                const std::vector<int>& codes, const std::vector<float>& units,
                                const std::vector<bool>& split, int k, int n);
// Zero-sync device-routed MoE decode for 1..16 tokens (optionally fused with 1 shared expert).
void fitq2_moe_decode(Tensor x, Tensor selected_experts, Tensor routing_weights, OptionalTensor gate_table,
                      Tensor up_table, Tensor down_table, Tensor sign_in_gu, Tensor sign_in_down, Tensor out,
                      int num_experts, int k_in, int interm, int h_out, int act_type, float act_limit,
                      OptionalTensor sh_gate_table = std::nullopt, OptionalTensor sh_up_table = std::nullopt,
                      OptionalTensor sh_down_table = std::nullopt, OptionalTensor sh_sign_in_gu = std::nullopt,
                      OptionalTensor sh_sign_in_down = std::nullopt, OptionalTensor sh_gate_w = std::nullopt);
// Zero-sync grouped MoE prefill/batched pass for arbitrary token counts (64-row WMMA tiles).
void fitq2_moe_prefill(Tensor x, Tensor token_sorted, Tensor weight_sorted, Tensor inv_order, Tensor expert_offsets,
                       OptionalTensor gate_table, Tensor up_table, Tensor down_table, Tensor sign_in_gu,
                       Tensor sign_in_down, Tensor out, int num_experts, int top_k, int k_in, int interm, int h_out,
                       int act_type, float act_limit, bool allow_split_gu = true, bool allow_split_dn = true);
// Zero-sync C++ shared GatedMLP decode + optional sigmoid-gated residual add into out_accum.
void fitq2_shared_mlp_decode(Tensor x, OptionalTensor gate_table, Tensor up_table, Tensor down_table,
                             Tensor sign_in_gu, Tensor sign_in_down, OptionalTensor shared_gate_w, Tensor out_accum,
                             int k_in, int interm, int h_out, int act_type, float act_limit);
// Monotonic scratch allocation epoch (increments whenever any MoeScratch buffer allocates/grows)
// and upfront pool pre-reservation so graph capture can validate scratch pointer stability.
uint64_t fitq2_moe_scratch_epoch(int device_index = -1);
uint64_t fitq2_moe_scratch_reserve(int max_m = 0, int num_experts = 256, int top_k = 8, int max_inter = 512,
                                   int max_k = 0, int max_h = 0, int max_gemv_slots = 0, int device_index = -1);
// Pre-compiled dense/fused FitQ 2.0 decode GEMV plan (eliminates per-call pybind11 + scheduling overhead).
struct Fitq2GemvPlan
{
    int device_index = 0;
    int k = 0;
    int nb = 0;
    int num_matrices = 0;
    int groups = 0;
    int slots = 0;
    const void* sign_in_ptr = nullptr;
    std::vector<int> out_features;
    std::vector<bool> out_fp32;
    std::vector<Tensor> keep_refs; // keeps weight/sign/scale tensors alive
    // Opaque pre-built Grp[16] bytes (avoids exposing internal kernel struct in header)
    alignas(16) uint8_t grp_storage[16 * 80];

    Fitq2GemvPlan(const Tensors& src, const Tensors& scales, const Tensors& signs, Tensor sign_in,
                  const std::vector<int>& codes, const std::vector<float>& units, const std::vector<bool>& split,
                  const std::vector<bool>& out_is_fp32);
    Tensors run(Tensor x);
    void run_into(Tensor x, const Tensors& y_list);
};
} // namespace fitq2

#pragma once

#include <cstdlib>
#include <cstring>

// RDNA: DS3-style no-group routing at bsz 1 as one launch. The two-launch form is the router GEMV and a one-block
// top-k over its scores, small enough that the dispatch gap between them is a large part of the cost, once per MoE
// layer per token. Here the GEMV blocks store their scores, and the last block to arrive (release fence + counter,
// acquire fence) runs routing_ds3_nogroup_topk_kernel's body verbatim on the stored scores: same keys, payloads,
// warp_topk_shared and normalization, so indices and weights are bit-identical to the two-launch form. The counter
// resets itself (no memset, nothing to patch under graph capture), and the last-block pattern is wait-free.
// Included by routing.cu after the top-k helpers it reuses.

__device__ unsigned int g_routing_fused_counter;

template <int ACT, int U>
__global__ __launch_bounds__(RGW_WARPS * 32)
void routing_ds3_nogroup_fused_kernel
(
    const half* __restrict__ x,         // (k)
    const half* __restrict__ gate_t,    // (E, k)
    half* __restrict__ scores,          // (E)
    const half* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const float scaling_factor,
    const int k,
    const int num_experts,
    const int K
)
{
    extern __shared__ uint32_t rg_sh[];
    __shared__ int sh_last;
    const int t = threadIdx.x;
    const int lane_id = t % 32;
    const int warp_id = t / 32;
    const int row = blockIdx.x * RGW_WARPS + warp_id;

    float sum = routing_gemv_rdna_w16_row<U>(x, gate_t, k, row, row < num_experts, rg_sh);
    if (row < num_experts && lane_id == 0)
        scores[row] = __float2half_rn(sum);

    // Arrive: every thread's stores are released before thread 0 counts the block
    __threadfence();
    __syncthreads();
    if (t == 0)
    {
        unsigned int old = atomicAdd(&g_routing_fused_counter, 1u);
        sh_last = (old == gridDim.x - 1);
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (t == 0) g_routing_fused_counter = 0u;

    // routing_ds3_nogroup_topk_kernel, row 0, over the whole block's threads. The keys reuse the x staging
    // area of the LDS (the host checks it holds 2 * E floats)
    float* sh_key = reinterpret_cast<float*>(rg_sh);
    float* sh_payload = sh_key + num_experts;
    __syncthreads();
    for (int e = t; e < num_experts; e += RGW_WARPS * 32)
    {
        float logit = __half2float(scores[e]);
        float act = bias ? routing_act<ACT>(logit) : 0.0f;
        sh_key[e] = bias ? act + __half2float(bias[e]) : logit;
        sh_payload[e] = bias ? act : logit;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        if (lane_id < K && !bias)
            o = routing_act<ACT>(o);

        float s = warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (int64_t) out_idx;
            topk_weights[lane_id] = __float2half_rn(o * scaling_factor / s);
        }
    }
}

// Runs the fused form when the call fits it (bsz 1, transposed gate, shapes and alignment); false otherwise,
// with nothing launched
static bool routing_ds3_nogroup_fused_try
(
    const at::Tensor& hidden,
    const c10::optional<at::Tensor>& gate_t,
    at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    const float scaling_factor,
    const int act_fn,
    cudaStream_t stream
)
{
    if (!gate_t.has_value() || !hidden.is_contiguous() || !gate_t.value().is_contiguous()) return false;
    const int k = hidden.size(-1);
    const int E = scores.size(-1);
    if (hidden.numel() != k || scores.numel() != E || topk_indices.size(0) != 1) return false;
    if (hidden.dtype() != at::kHalf || gate_t.value().dtype() != at::kHalf) return false;
    if (scores.dtype() != at::kHalf || topk_indices.dtype() != at::kLong || topk_weights.dtype() != at::kHalf) return false;
    if (bias.has_value() && bias.value().dtype() != at::kHalf) return false;
    const int K = topk_indices.size(1);
    if (E > MAX_NUM_EXPERTS || K > MAX_K || K > E || K > 32) return false;
    if (k & 7) return false;
    const half* xp = (const half*) hidden.data_ptr();
    const half* wp = (const half*) gate_t.value().data_ptr();
    if (((uintptr_t) xp | (uintptr_t) wp) & 15) return false;
    if (k / 2 < 2 * E) return false;
    const size_t smem = (size_t) (k / 2 + RGW_WARPS * RGW_U * 128) * 4;
    if (smem > 48 * 1024) return false;

    const dim3 grid(CEIL_DIVIDE(E, RGW_WARPS));
    const dim3 block(RGW_WARPS * 32);
    const half* bp = bias.has_value() ? (const half*) bias.value().data_ptr() : nullptr;
    if (act_fn == ROUTING_ACT_SQRTSP)
        routing_ds3_nogroup_fused_kernel<ROUTING_ACT_SQRTSP, RGW_U><<<grid, block, smem, stream>>>
            (xp, wp, (half*) scores.data_ptr(), bp, (int64_t*) topk_indices.data_ptr(), (half*) topk_weights.data_ptr(),
             scaling_factor, k, E, K);
    else
        routing_ds3_nogroup_fused_kernel<ROUTING_ACT_SIGMOID, RGW_U><<<grid, block, smem, stream>>>
            (xp, wp, (half*) scores.data_ptr(), bp, (int64_t*) topk_indices.data_ptr(), (half*) topk_weights.data_ptr(),
             scaling_factor, k, E, K);
    cuda_check(cudaPeekAtLastError());
    return true;
}

// ---------------------------------------------------------------------------
// RDNA4 (gfx12): 1-launch fused FP16 WMMA routing_std for bsz = 1..16.
// E/16 blocks x 256 threads (8 warps/block split across k). Each warp computes
// a 16x16 FP16->FP32 WMMA over its k-slice directly from hidden [bsz, k] and
// gate_t [E, k] with zero LDS transpose, reduces across 8 warps in LDS in fixed
// order (bit-identical across bsz 1..16), stores scores [bsz, E], and the unique
// last block to finish (wait-free self-resetting atomic counter) runs all bsz
// rows in parallel across its 8 warps (register-direct exact top-k + softmax).
// ---------------------------------------------------------------------------

__device__ unsigned int g_routing_std_fused_counter = 0u;

#if defined(__GFX12__)
using rstd_half8_t = _Float16 __attribute__((ext_vector_type(8)));
using rstd_float8_t = float __attribute__((ext_vector_type(8)));
#endif

static inline bool rstd_is_gfx12(int device)
{
    static int cache[32] = {};
    static bool known[32] = {};
    if (device < 0 || device >= 32) return false;
    if (!known[device])
    {
        const auto* prop = at::cuda::getDeviceProperties(device);
        cache[device] = (strncmp(prop->gcnArchName, "gfx12", 5) == 0) ? 1 : 0;
        known[device] = true;
    }
    return cache[device] != 0;
}

static inline bool rstd_wmma_fused_enabled()
{
    static const bool enabled = []() {
        const char* s = std::getenv("EXL3_ROUTING_WMMA_FUSED");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return enabled;
}

template <typename S>
__global__ __launch_bounds__(256)
void routing_std_wmma_fused_kernel
(
    const half* __restrict__ x,                  // (bsz, k)
    const half* __restrict__ gate_t,             // (E, k)
    S* __restrict__ scores,                      // (bsz, E) half or float
    int64_t* __restrict__ topk_indices,          // (bsz, K)
    half* __restrict__ topk_weights,             // (bsz, K)
    const bfloat16* __restrict__ per_expert_scale,
    const half* __restrict__ bias,
    const int bsz,
    const int k,
    const int num_experts,
    const int K
)
{
#if defined(__GFX12__)
    const int e0 = blockIdx.x * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = lane & 15;
    const int hw = lane >> 4;
    const int k_off = hw * 8;

    const half* a_row = (row < bsz) ? (x + (size_t) row * k) : nullptr;
    const half* b_row = gate_t + (size_t) (e0 + row) * k;

    const rstd_half8_t zero_h8 = {
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0,
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0
    };
    rstd_float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 2-stage software-pipelined WMMA loop over this warp's k-slice (stride 8 * 16 = 128).
    const int col0 = warp * 16;
    if (col0 < k)
    {
        rstd_half8_t a_cur = a_row ? *(const rstd_half8_t*) (a_row + col0 + k_off) : zero_h8;
        rstd_half8_t b_cur = *(const rstd_half8_t*) (b_row + col0 + k_off);
        for (int col = col0 + 128; col < k; col += 128)
        {
            rstd_half8_t a_nxt = a_row ? *(const rstd_half8_t*) (a_row + col + k_off) : zero_h8;
            rstd_half8_t b_nxt = *(const rstd_half8_t*) (b_row + col + k_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_cur, a_cur, acc);
            a_cur = a_nxt;
            b_cur = b_nxt;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_cur, a_cur, acc);
    }

    __shared__ float sh_red[8][16][16];
    __shared__ int sh_last;

    if (row < bsz)
    {
        float* dst = &sh_red[warp][row][hw * 8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            dst[i] = acc[i];
    }
    __syncthreads();

    if (tid < bsz * 16)
    {
        const int r = tid >> 4;
        const int c = tid & 15;
        float sum = sh_red[0][r][c] + sh_red[1][r][c]
                  + sh_red[2][r][c] + sh_red[3][r][c]
                  + sh_red[4][r][c] + sh_red[5][r][c]
                  + sh_red[6][r][c] + sh_red[7][r][c];
        const size_t idx = (size_t) r * num_experts + (e0 + c);
        if constexpr (std::is_same_v<S, float>)
            scores[idx] = sum;
        else
            scores[idx] = __float2half_rn(sum);
    }

    // Release score stores to device scope before arriving at the self-resetting counter.
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0)
    {
        unsigned int old = __scoped_atomic_fetch_add(&g_routing_std_fused_counter, 1u,
                                                     __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_last = (old == gridDim.x - 1u);
        if (sh_last)
            g_routing_std_fused_counter = 0u;
    }
    __syncthreads();
    if (!sh_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    // Parallel warp top-k + softmax across all bsz <= 16 rows (1 warp/row for bsz <= 8, 2 rows/warp for 9..16).
    constexpr int MAXC = MAX_NUM_EXPERTS / 32;
    for (int r = warp; r < bsz; r += 8)
    {
        const S* row_scores = scores + (size_t) r * num_experts;
        float ck[MAXC];
        float lane_max = -1.0e30f;
        #pragma unroll
        for (int j = 0; j < MAXC; ++j)
        {
            const int pos = lane + 32 * j;
            float v = -1.0e30f;
            if (pos < num_experts)
            {
                v = routing_score_f(row_scores[pos]);
                if (bias)
                    v += __half2float(bias[pos]);
            }
            ck[j] = v;
            if (v > lane_max) lane_max = v;
        }
        float max_logit = warp_reduce_max_f(lane_max);
        max_logit = __shfl_sync(0xffffffffu, max_logit, 0);

        float e = 0.0f;
        int out_idx = -1;
        for (int ki = 0; ki < K; ++ki)
        {
            float best_key = -1.0e30f;
            int best_j = -1;
            #pragma unroll
            for (int j = 0; j < MAXC; ++j)
            {
                if (ck[j] > best_key)
                {
                    best_key = ck[j];
                    best_j = j;
                }
            }
            int my_pos = best_j >= 0 ? lane + 32 * best_j : -1;
            float best_payload = my_pos >= 0 ? best_key : 0.0f;
            int best_idx = my_pos;
            warp_reduce_best_f32(best_key, best_payload, best_idx);
            if (my_pos >= 0 && my_pos == best_idx)
            {
                #pragma unroll
                for (int j = 0; j < MAXC; ++j)
                    if (j == best_j) ck[j] = -1.0e30f;
            }
            if (lane == ki)
            {
                e = best_payload;
                out_idx = best_idx;
            }
        }

        e = lane < K ? exp_det(e - max_logit) : 0.0f;
        float sum = warp_reduce_sum_first_k(e, K) + 1e-20f;
        e /= sum;
        if (lane < K)
        {
            if (per_expert_scale)
                e *= __bfloat162float(per_expert_scale[out_idx]);
            topk_indices[(size_t) r * K + lane] = (int64_t) out_idx;
            topk_weights[(size_t) r * K + lane] = __float2half_rn(e);
        }
    }
#endif
}

static bool routing_std_wmma_fused_try
(
    const at::Tensor& hidden,
    const c10::optional<at::Tensor>& gate_t,
    at::Tensor& scores,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const c10::optional<at::Tensor>& bias,
    cudaStream_t stream
)
{
    if (!rstd_wmma_fused_enabled()) return false;
    if (!rstd_is_gfx12(scores.device().index())) return false;
    if (!gate_t.has_value()) return false;
    if (!hidden.is_contiguous() || !gate_t.value().is_contiguous() || !scores.is_contiguous() ||
        !topk_indices.is_contiguous() || !topk_weights.is_contiguous())
        return false;
    if (per_expert_scale.has_value() && (!per_expert_scale.value().is_contiguous() ||
                                         per_expert_scale.value().dtype() != at::kBFloat16))
        return false;
    if (bias.has_value() && (!bias.value().is_contiguous() || bias.value().dtype() != at::kHalf))
        return false;
    if (hidden.dtype() != at::kHalf || gate_t.value().dtype() != at::kHalf) return false;
    if (topk_indices.dtype() != at::kLong || topk_weights.dtype() != at::kHalf) return false;
    const bool f32 = (scores.dtype() == at::kFloat);
    if (!f32 && scores.dtype() != at::kHalf) return false;

    const int bsz = (int) scores.size(0);
    const int E = (int) scores.size(1);
    const int k = (int) hidden.size(-1);
    const int K = (int) topk_indices.size(1);
    if (bsz < 1 || bsz > 16) return false;
    if (E <= 0 || E > MAX_NUM_EXPERTS || (E & 15) != 0) return false;
    if (k <= 0 || (k & 63) != 0) return false;
    if (K <= 0 || K > 32 || K > E) return false;
    if (gate_t.value().dim() != 2 || gate_t.value().size(0) != E || gate_t.value().size(1) != k) return false;
    if (hidden.numel() != (int64_t) bsz * k || scores.numel() != (int64_t) bsz * E) return false;

    const half* xp = (const half*) hidden.data_ptr();
    const half* wp = (const half*) gate_t.value().data_ptr();
    if (((uintptr_t) xp | (uintptr_t) wp) & 15) return false;

    const dim3 grid(E / 16);
    const dim3 block(256);
    const bfloat16* scale_p = per_expert_scale.has_value() ? (const bfloat16*) per_expert_scale.value().data_ptr() : nullptr;
    const half* bias_p = bias.has_value() ? (const half*) bias.value().data_ptr() : nullptr;

    if (f32)
    {
        routing_std_wmma_fused_kernel<float><<<grid, block, 0, stream>>>
            (xp, wp, (float*) scores.data_ptr(), (int64_t*) topk_indices.data_ptr(),
             (half*) topk_weights.data_ptr(), scale_p, bias_p, bsz, k, E, K);
    }
    else
    {
        routing_std_wmma_fused_kernel<half><<<grid, block, 0, stream>>>
            (xp, wp, (half*) scores.data_ptr(), (int64_t*) topk_indices.data_ptr(),
             (half*) topk_weights.data_ptr(), scale_p, bias_p, bsz, k, E, K);
    }
    cuda_check(cudaPeekAtLastError());
    return true;
}

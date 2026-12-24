#pragma once

// Native RDNA4 (gfx12) FP16 WMMA / fdot2 decode kernels for GatedResidual (R = 1..16, H = 4):
//
// Fused single-launch paths (kill switches EXL3_GR_ROCM_FUSED=0 / EXL3_GR_ROCM_FP16_PK=0):
//   - gr_mix_fused_r1_rocm_kernel: 1-launch persistent grid (1 block/CU, 256 threads) for R = 1
//     fusing (optional fold_apply + RMSNorm) -> 4-row-in-flight v_dot2_f32_f16 dots ->
//     4-int4-in-flight v_dot2_f32_f16 up-gate + SiLU/post/mixed with zero LDS transpose.
//   - gr_mix_fused_wmma_rocm_kernel: 1-launch persistent grid (1 block/CU, 256 threads) for R = 2..16
//     fallback operating directly on unpacked fn/upt (36 KB LDS).
//   - gr_mix_fused_fp16_pk_rocm_kernel: 1-launch persistent grid (up to 3 blocks/CU = 192 WGs on
//     R9700, 12.5 KB LDS) for R = 2..16 using exact pre-packed FP16 WMMA weights (fn_pk, upt_pk)
//     with zero __byte_perm, zero LDS B-staging, zero m_rem tail stall, 2-way K-split Phase 2,
//     and 4-deep int4 burst prefetch.
//   Synchronization between phases uses a self-resetting agent-scope sense-reversing grid barrier
//   (blocks/CU <= max_active_blocks_per_cu, matching coop_autotune.cuh's ROCm co-residency rule).

#if defined(__GFX12__)
using gr_half2_t = _Float16 __attribute__((ext_vector_type(2)));
using gr_half8_t = _Float16 __attribute__((ext_vector_type(8)));
using gr_float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float gr_fdot2_u32(uint32_t a_bits, uint32_t b_bits, float acc)
{
    gr_half2_t a, b;
    __builtin_memcpy(&a, &a_bits, sizeof(a));
    __builtin_memcpy(&b, &b_bits, sizeof(b));
    return __builtin_amdgcn_fdot2(a, b, acc, false);
}

__device__ __forceinline__ float gr_fdot8_i4(int4 a, int4 b, float acc)
{
    acc = gr_fdot2_u32((uint32_t) a.x, (uint32_t) b.x, acc);
    acc = gr_fdot2_u32((uint32_t) a.y, (uint32_t) b.y, acc);
    acc = gr_fdot2_u32((uint32_t) a.z, (uint32_t) b.z, acc);
    acc = gr_fdot2_u32((uint32_t) a.w, (uint32_t) b.w, acc);
    return acc;
}

__device__ __forceinline__ void gr_grid_barrier(int grid_size, int* barrier)
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int old_sense = __hip_atomic_load(&barrier[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        int old = __hip_atomic_fetch_add(&barrier[0], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == grid_size - 1)
        {
            __hip_atomic_store(&barrier[0], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&barrier[1], 1 - old_sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        else
        {
            while (__hip_atomic_load(&barrier[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == old_sense)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Phase 1 helper (zero local arrays -> zero VGPR spills): optional in-place fold_apply + exact
// FP32 per-stream RMSNorm -> FP16 normed_h[R, 4, D].
// norm_mode: 0 = plain, 1 = weighted (wstreams), 2 = fold_apply (y_prev half), 3 = fold_apply (y_prev float).
__device__ __forceinline__ void gr_fused_norm_phase1
(
    float* __restrict__ streams,
    const float* __restrict__ wstreams,
    const half* __restrict__ w,
    const void* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    half* __restrict__ normed_h,
    volatile float* sh_sq,
    const int R,
    const int D,
    const float rms_eps,
    const int norm_mode
)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D4 = D >> 2;
    const int total_rows = R * 4;

    const half* y_prev_h = (norm_mode == 2) ? (const half*) y_prev : nullptr;
    const float* y_prev_f = (norm_mode == 3) ? (const float*) y_prev : nullptr;

    for (int rh = blockIdx.x; rh < total_rows; rh += gridDim.x)
    {
        const int r = rh >> 2;
        const int h = rh & 3;
        float4* s4 = (float4*) (streams + (size_t) rh * D);
        const float ph = (norm_mode >= 2) ? post_prev[rh] : 0.0f;

        auto load_apply = [&](int c) -> float4 {
            float4 sv = s4[c];
            if (norm_mode == 2)
            {
                const uint2 yk = ((const uint2*) (y_prev_h + (size_t) r * D))[c];
                const half2* y2 = (const half2*) &yk;
                const float2 ya = __half22float2(y2[0]);
                const float2 yb = __half22float2(y2[1]);
                sv.x = fmaf(ph, ya.x, sv.x);
                sv.y = fmaf(ph, ya.y, sv.y);
                sv.z = fmaf(ph, yb.x, sv.z);
                sv.w = fmaf(ph, yb.y, sv.w);
                s4[c] = sv;
            }
            else if (norm_mode == 3)
            {
                const float4 yv = ((const float4*) (y_prev_f + (size_t) r * D))[c];
                sv.x = fmaf(ph, yv.x, sv.x);
                sv.y = fmaf(ph, yv.y, sv.y);
                sv.z = fmaf(ph, yv.z, sv.z);
                sv.w = fmaf(ph, yv.w, sv.w);
                s4[c] = sv;
            }
            return sv;
        };

        float4 r0_s = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 r1_s = make_float4(0.f, 0.f, 0.f, 0.f);
        float sq = 0.0f;

        const int c0 = tid;
        if (c0 < D4)
        {
            r0_s = load_apply(c0);
            sq = fmaf(r0_s.x, r0_s.x, fmaf(r0_s.y, r0_s.y, fmaf(r0_s.z, r0_s.z, fmaf(r0_s.w, r0_s.w, sq))));
        }
        const int c1 = tid + 256;
        if (c1 < D4)
        {
            r1_s = load_apply(c1);
            sq = fmaf(r1_s.x, r1_s.x, fmaf(r1_s.y, r1_s.y, fmaf(r1_s.z, r1_s.z, fmaf(r1_s.w, r1_s.w, sq))));
        }
        for (int c = tid + 512; c < D4; c += 256)
        {
            const float4 sv = load_apply(c);
            sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_down_sync(0xffffffffu, sq, off);
        if (lane == 0) sh_sq[warp] = sq;
        __syncthreads();
        if (tid == 0)
        {
            float sum = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]
                      + sh_sq[4] + sh_sq[5] + sh_sq[6] + sh_sq[7];
            sh_sq[0] = rsqrtf(sum / (float) D + rms_eps);
        }
        __syncthreads();
        const float rmr = sh_sq[0];

        const uint2* w4 = (const uint2*) (w + (size_t) h * D);
        const float4* ws4 = (norm_mode == 1) ? (const float4*) (wstreams + (size_t) rh * D) : nullptr;
        uint2* out4 = (uint2*) (normed_h + (size_t) rh * D);

        auto store_norm = [&](int c, float4 sv) {
            float4 v;
            if (norm_mode == 1)
            {
                const float4 ws = ws4[c];
                v = make_float4(ws.x * rmr, ws.y * rmr, ws.z * rmr, ws.w * rmr);
            }
            else
            {
                const uint2 wk = w4[c];
                const half2* w2 = (const half2*) &wk;
                const float2 wa = __half22float2(w2[0]);
                const float2 wb = __half22float2(w2[1]);
                v = make_float4(
                    __fmul_rn(sv.x, wa.x) * rmr,
                    __fmul_rn(sv.y, wa.y) * rmr,
                    __fmul_rn(sv.z, wb.x) * rmr,
                    __fmul_rn(sv.w, wb.y) * rmr
                );
            }
            const half2 h0 = __floats2half2_rn(v.x, v.y);
            const half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 pk;
            __builtin_memcpy(&pk.x, &h0, 4);
            __builtin_memcpy(&pk.y, &h1, 4);
            out4[c] = pk;
        };

        if (c0 < D4) store_norm(c0, r0_s);
        if (c1 < D4) store_norm(c1, r1_s);
        for (int c = tid + 512; c < D4; c += 256)
            store_norm(c, s4[c]);

        if (rh + gridDim.x < total_rows)
            __syncthreads();
    }
}
#endif

// Single-launch fused R = 1 kernel (gfx12, H = 4, D % 64 == 0, LR >= 16, LR % 16 == 0, LR <= 2048).
template <bool HALF_OUT>
__global__ __launch_bounds__(256, 1)
void gr_mix_fused_r1_rocm_kernel
(
    float* __restrict__ streams,         // (1, 4, D)
    const float* __restrict__ wstreams,  // (1, 4, D) or null
    const half* __restrict__ fn,         // (M, 4 * D)
    const half* __restrict__ upt,        // (4, D / 4, LR, 4)
    const half* __restrict__ w,          // (4 * D)
    const void* __restrict__ y_prev,     // (1, D) or null
    const float* __restrict__ post_prev, // (1, 4) or null
    half* __restrict__ normed_h,         // (1, 4, D) scratch
    float* __restrict__ dots,            // (1, M + 1, 4) scratch
    float* __restrict__ post,            // (1, 4) or null
    void* __restrict__ mixed,            // (1, D) half or float
    int* __restrict__ barrier,           // (2) agent-scope sense-reversing barrier
    const int M,
    const int D,
    const int LR,
    const float rms_eps,
    const int norm_mode
)
{
#if defined(__GFX12__)
    constexpr int H = 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D4 = D >> 2;
    const int D8 = D >> 3;

    __shared__ __align__(16) union {
        float sq[8];
        float red[8][4];
        struct {
            float o[2][4][4];
            _Float16 t_sh[2048];
        } p3;
    } sh;

    // -------------------------------------------------------------------------
    // Phase 1: optional fold_apply + FP32 RMSNorm -> normed_h[1, 4, D]
    // -------------------------------------------------------------------------
    gr_fused_norm_phase1(streams, wstreams, w, y_prev, post_prev, normed_h, sh.sq, 1, D, rms_eps, norm_mode);
    gr_grid_barrier(gridDim.x, barrier);

    // -------------------------------------------------------------------------
    // Phase 2: 4-row-in-flight v_dot2_f32_f16 dots (normed_h held in registers for D <= 2048)
    // -------------------------------------------------------------------------
    {
        const int h = blockIdx.x & 3;
        const int sub_id = blockIdx.x >> 2;
        const int g_h = gridDim.x >> 2;
        const int base_rows = M / g_h;
        const int rem_rows = M - base_rows * g_h;
        const int j_start = sub_id * base_rows + min(sub_id, rem_rows);
        const int j_end = j_start + base_rows + (sub_id < rem_rows ? 1 : 0);

        const int4* fn_base8 = (const int4*) (fn + (size_t) h * D);
        const size_t fn_row_stride8 = (size_t) H * D8;
        const int4* nh_row8 = (const int4*) (normed_h + (size_t) h * D);

        const bool fits_reg = (D8 <= 256);
        int4 nv_reg = make_int4(0, 0, 0, 0);
        if (fits_reg && tid < D8)
            nv_reg = nh_row8[tid];

        int j = j_start;
        for (; j + 3 < j_end; j += 4)
        {
            const int4* f0p = fn_base8 + (size_t) (j + 0) * fn_row_stride8;
            const int4* f1p = fn_base8 + (size_t) (j + 1) * fn_row_stride8;
            const int4* f2p = fn_base8 + (size_t) (j + 2) * fn_row_stride8;
            const int4* f3p = fn_base8 + (size_t) (j + 3) * fn_row_stride8;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (fits_reg)
            {
                if (tid < D8)
                {
                    const int4 f0 = f0p[tid];
                    const int4 f1 = f1p[tid];
                    const int4 f2 = f2p[tid];
                    const int4 f3 = f3p[tid];
                    a0 = gr_fdot8_i4(f0, nv_reg, a0);
                    a1 = gr_fdot8_i4(f1, nv_reg, a1);
                    a2 = gr_fdot8_i4(f2, nv_reg, a2);
                    a3 = gr_fdot8_i4(f3, nv_reg, a3);
                }
            }
            else
            {
                for (int c = tid; c < D8; c += 256)
                {
                    const int4 nv = nh_row8[c];
                    const int4 f0 = f0p[c];
                    const int4 f1 = f1p[c];
                    const int4 f2 = f2p[c];
                    const int4 f3 = f3p[c];
                    a0 = gr_fdot8_i4(f0, nv, a0);
                    a1 = gr_fdot8_i4(f1, nv, a1);
                    a2 = gr_fdot8_i4(f2, nv, a2);
                    a3 = gr_fdot8_i4(f3, nv, a3);
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
                a1 += __shfl_down_sync(0xffffffffu, a1, off);
                a2 += __shfl_down_sync(0xffffffffu, a2, off);
                a3 += __shfl_down_sync(0xffffffffu, a3, off);
            }
            if (lane == 0)
            {
                sh.red[warp][0] = a0;
                sh.red[warp][1] = a1;
                sh.red[warp][2] = a2;
                sh.red[warp][3] = a3;
            }
            __syncthreads();
            if (tid < 4)
            {
                float sum = sh.red[0][tid] + sh.red[1][tid] + sh.red[2][tid] + sh.red[3][tid]
                          + sh.red[4][tid] + sh.red[5][tid] + sh.red[6][tid] + sh.red[7][tid];
                dots[(size_t) (j + tid) * H + h] = sum;
            }
            __syncthreads();
        }

        for (; j < j_end; ++j)
        {
            const int4* f0p = fn_base8 + (size_t) j * fn_row_stride8;
            float a0 = 0.0f;
            if (fits_reg)
            {
                if (tid < D8)
                    a0 = gr_fdot8_i4(f0p[tid], nv_reg, a0);
            }
            else
            {
                for (int c = tid; c < D8; c += 256)
                    a0 = gr_fdot8_i4(f0p[c], nh_row8[c], a0);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
            if (lane == 0) sh.red[warp][0] = a0;
            __syncthreads();
            if (tid == 0)
            {
                float sum = sh.red[0][0] + sh.red[1][0] + sh.red[2][0] + sh.red[3][0]
                          + sh.red[4][0] + sh.red[5][0] + sh.red[6][0] + sh.red[7][0];
                dots[(size_t) j * H + h] = sum;
            }
            __syncthreads();
        }
    }

    gr_grid_barrier(gridDim.x, barrier);

    // -------------------------------------------------------------------------
    // Phase 3: 4-int4-in-flight v_dot2_f32_f16 up-gate + SiLU/post/mixed
    // -------------------------------------------------------------------------
    const int d8_cols = D >> 3;          // number of 8-col tiles (2 quads per block iter)
    if (blockIdx.x >= d8_cols) return;

    const int q_sub = warp >> 2;         // 0 or 1
    const int h = warp & 3;              // 0..3
    const int lr2 = LR >> 1;

    // Issue first 4 x 16B upt loads per lane BEFORE computing t_sh so DRAM latency overlaps.
    const int q_init = blockIdx.x * 2 + q_sub;
    const int4* u_init = (const int4*) (upt + (((size_t) h * D4 + q_init) * LR) * 4);
    int4 u0 = (lane < lr2) ? u_init[lane] : make_int4(0, 0, 0, 0);
    int4 u1 = (32 + lane < lr2) ? u_init[32 + lane] : make_int4(0, 0, 0, 0);
    int4 u2 = (64 + lane < lr2) ? u_init[64 + lane] : make_int4(0, 0, 0, 0);
    int4 u3 = (96 + lane < lr2) ? u_init[96 + lane] : make_int4(0, 0, 0, 0);

    const float4* dots4 = (const float4*) dots;
    for (int i = tid; i < LR; i += 256)
    {
        const float4 d4 = dots4[i];
        const float v = (d4.x + d4.y + d4.z + d4.w) * 0.25f;
        ((half*) sh.p3.t_sh)[i] = __float2half_rn(v * sigmoidf_(v));
    }
    if (post && blockIdx.x == 0 && tid < H)
    {
        const float4 d4 = dots4[LR + tid];
        const float v = (d4.x + d4.y + d4.z + d4.w) * 0.25f;
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    const uint32_t* t_sh_u32 = (const uint32_t*) sh.p3.t_sh;

    for (int tile8 = blockIdx.x; tile8 < d8_cols; tile8 += gridDim.x)
    {
        const int q_idx = tile8 * 2 + q_sub;
        const int4* u_base = (const int4*) (upt + (((size_t) h * D4 + q_idx) * LR) * 4);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        auto acc_u = [&](int4 uv, int k_idx) {
            if (k_idx < lr2)
            {
                const uint32_t tb = t_sh_u32[k_idx];
                const uint32_t c0 = __byte_perm(uv.x, uv.z, 0x5410u);
                const uint32_t c1 = __byte_perm(uv.x, uv.z, 0x7632u);
                const uint32_t c2 = __byte_perm(uv.y, uv.w, 0x5410u);
                const uint32_t c3 = __byte_perm(uv.y, uv.w, 0x7632u);
                g0 = gr_fdot2_u32(c0, tb, g0);
                g1 = gr_fdot2_u32(c1, tb, g1);
                g2 = gr_fdot2_u32(c2, tb, g2);
                g3 = gr_fdot2_u32(c3, tb, g3);
            }
        };

        for (int k0 = 0; k0 < lr2; k0 += 128)
        {
            if (tile8 > blockIdx.x || k0 > 0)
            {
                u0 = (k0 + lane < lr2) ? u_base[k0 + lane] : make_int4(0, 0, 0, 0);
                u1 = (k0 + 32 + lane < lr2) ? u_base[k0 + 32 + lane] : make_int4(0, 0, 0, 0);
                u2 = (k0 + 64 + lane < lr2) ? u_base[k0 + 64 + lane] : make_int4(0, 0, 0, 0);
                u3 = (k0 + 96 + lane < lr2) ? u_base[k0 + 96 + lane] : make_int4(0, 0, 0, 0);
            }
            acc_u(u0, k0 + lane);
            acc_u(u1, k0 + 32 + lane);
            acc_u(u2, k0 + 64 + lane);
            acc_u(u3, k0 + 96 + lane);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            g0 += __shfl_down_sync(0xffffffffu, g0, off);
            g1 += __shfl_down_sync(0xffffffffu, g1, off);
            g2 += __shfl_down_sync(0xffffffffu, g2, off);
            g3 += __shfl_down_sync(0xffffffffu, g3, off);
        }
        if (lane == 0)
        {
            const uint2 nh_pk = ((const uint2*) (normed_h + (size_t) h * D))[q_idx];
            const half2* nh2 = (const half2*) &nh_pk;
            const float2 n01 = __half22float2(nh2[0]);
            const float2 n23 = __half22float2(nh2[1]);
            sh.p3.o[q_sub][h][0] = sigmoidf_(g0) * n01.x;
            sh.p3.o[q_sub][h][1] = sigmoidf_(g1) * n01.y;
            sh.p3.o[q_sub][h][2] = sigmoidf_(g2) * n23.x;
            sh.p3.o[q_sub][h][3] = sigmoidf_(g3) * n23.y;
        }
        __syncthreads();

        if (tid < 2)
        {
            const int qs_o = tid;
            const float v0 = (sh.p3.o[qs_o][0][0] + sh.p3.o[qs_o][1][0] + sh.p3.o[qs_o][2][0] + sh.p3.o[qs_o][3][0]) * 0.25f;
            const float v1 = (sh.p3.o[qs_o][0][1] + sh.p3.o[qs_o][1][1] + sh.p3.o[qs_o][2][1] + sh.p3.o[qs_o][3][1]) * 0.25f;
            const float v2 = (sh.p3.o[qs_o][0][2] + sh.p3.o[qs_o][1][2] + sh.p3.o[qs_o][2][2] + sh.p3.o[qs_o][3][2]) * 0.25f;
            const float v3 = (sh.p3.o[qs_o][0][3] + sh.p3.o[qs_o][1][3] + sh.p3.o[qs_o][2][3] + sh.p3.o[qs_o][3][3]) * 0.25f;
            const int out_q = tile8 * 2 + qs_o;
            if constexpr (HALF_OUT)
            {
                half2* out2 = (half2*) mixed;
                out2[out_q * 2]     = __floats2half2_rn(v0, v1);
                out2[out_q * 2 + 1] = __floats2half2_rn(v2, v3);
            }
            else
            {
                ((float4*) mixed)[out_q] = make_float4(v0, v1, v2, v3);
            }
        }
        if (tile8 + gridDim.x < d8_cols)
            __syncthreads();
    }
#endif
}

// Single-launch fused R = 2..16 FP16 WMMA kernel (gfx12, H = 4, D % 64 == 0, LR >= 16, LR % 16 == 0,
// R * (LR + 8) <= 12288). Static LDS = 36 KB (unioned across phases, 0 dynamic smem).
template <bool HALF_OUT>
__global__ __launch_bounds__(256, 1)
void gr_mix_fused_wmma_rocm_kernel
(
    float* __restrict__ streams,         // (R, 4, D)
    const float* __restrict__ wstreams,  // (R, 4, D) or null
    const half* __restrict__ fn,         // (M, 4 * D)
    const half* __restrict__ upt,        // (4, D / 4, LR, 4)
    const half* __restrict__ w,          // (4 * D)
    const void* __restrict__ y_prev,     // (R, D) or null
    const float* __restrict__ post_prev, // (R, 4) or null
    half* __restrict__ normed_h,         // (R, 4, D) scratch
    float* __restrict__ dots,            // (R, M + 1, 4) scratch
    float* __restrict__ post,            // (R, 4) or null
    void* __restrict__ mixed,            // (R, D) half or float
    int* __restrict__ barrier,           // (2) agent-scope sense-reversing barrier
    const int M,
    const int D,
    const int LR,
    const int R,
    const float rms_eps,
    const int norm_mode
)
{
#if defined(__GFX12__)
    constexpr int H = 4;
    constexpr int NWARPS = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int grp = lane >> 3;           // 0..3
    const int l8 = lane & 7;             // 0..7 (8 x 16B = 128B full coalesced cacheline)
    const int row = lane & 15;           // 0..15
    const int hw = lane >> 4;            // 0..1
    const int k0_lane = hw * 8;          // 0 or 8
    const int D4 = D >> 2;
    const int D8 = D >> 3;

    // 36,864 B total unioned static LDS (56% of 64 KB CU LDS, 16-byte aligned everywhere).
    __shared__ __align__(16) union {
        float sq[8];
        struct {
            _Float16 sh_a[NWARPS][16][72];
            _Float16 sh_b[NWARPS][16][72];
        } p2;
        float p2_red[NWARPS][16][16];
        struct {
            union {
                _Float16 u[2][NWARPS][16][24];
                float o[2][H][16][16];
            } wk;
            _Float16 t_sh[12288];
        } p3;
    } sh;

    const gr_half8_t zero_h8 = {
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0,
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0
    };

    // -------------------------------------------------------------------------
    // Phase 1: optional fold_apply + FP32 RMSNorm -> normed_h[R, 4, D]
    // -------------------------------------------------------------------------
    gr_fused_norm_phase1(streams, wstreams, w, y_prev, post_prev, normed_h, sh.sq, R, D, rms_eps, norm_mode);
    gr_grid_barrier(gridDim.x, barrier);

    // -------------------------------------------------------------------------
    // Phase 2: full 16x16x16 FP16 WMMA dots (JB = 16, coalesced LDS normed_h)
    //          + balanced 16-block fdot2 tail for M % 16 inject rows
    // -------------------------------------------------------------------------
    {
        const int n_full = M >> 4;
        const int total_full_tiles = n_full * H;
        const size_t row_stride8 = (size_t) H * D8;
        const int k_stride = NWARPS * 64; // 512

        for (int tile = blockIdx.x; tile < total_full_tiles; tile += gridDim.x)
        {
            const int jb_idx = tile >> 2;
            const int h = tile & 3;
            const int j0 = jb_idx << 4;

            const int4* fn_base8 = (const int4*) (fn + ((size_t) j0 * H + h) * D);
            const int4* nh_base8 = (const int4*) (normed_h + (size_t) h * D);

            const int r0 = grp;
            const int r1 = grp + 4;
            const int r2 = grp + 8;
            const int r3 = grp + 12;
            const int4* f0_ptr = fn_base8 + (size_t) r0 * row_stride8;
            const int4* f1_ptr = fn_base8 + (size_t) r1 * row_stride8;
            const int4* f2_ptr = fn_base8 + (size_t) r2 * row_stride8;
            const int4* f3_ptr = fn_base8 + (size_t) r3 * row_stride8;

            gr_float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            int d0 = warp * 64;
            int4 v0 = make_int4(0, 0, 0, 0);
            int4 v1 = make_int4(0, 0, 0, 0);
            int4 v2 = make_int4(0, 0, 0, 0);
            int4 v3 = make_int4(0, 0, 0, 0);

            auto stage_nh = [&](int col8) {
                if (r0 < R) ((int4*) sh.p2.sh_a[warp][r0])[l8] = nh_base8[(size_t) r0 * row_stride8 + col8];
                if (R > 4 && r1 < R) ((int4*) sh.p2.sh_a[warp][r1])[l8] = nh_base8[(size_t) r1 * row_stride8 + col8];
                if (R > 8 && r2 < R) ((int4*) sh.p2.sh_a[warp][r2])[l8] = nh_base8[(size_t) r2 * row_stride8 + col8];
                if (R > 12 && r3 < R) ((int4*) sh.p2.sh_a[warp][r3])[l8] = nh_base8[(size_t) r3 * row_stride8 + col8];
            };

            if (d0 < D)
            {
                const int col8 = (d0 >> 3) + l8;
                v0 = f0_ptr[col8];
                v1 = f1_ptr[col8];
                v2 = f2_ptr[col8];
                v3 = f3_ptr[col8];
                stage_nh(col8);
            }

            for (; d0 < D; d0 += k_stride)
            {
                ((int4*) sh.p2.sh_b[warp][r0])[l8] = v0;
                ((int4*) sh.p2.sh_b[warp][r1])[l8] = v1;
                ((int4*) sh.p2.sh_b[warp][r2])[l8] = v2;
                ((int4*) sh.p2.sh_b[warp][r3])[l8] = v3;
                __syncwarp();

                const int d_next = d0 + k_stride;
                if (d_next < D)
                {
                    const int col8 = (d_next >> 3) + l8;
                    v0 = f0_ptr[col8];
                    v1 = f1_ptr[col8];
                    v2 = f2_ptr[col8];
                    v3 = f3_ptr[col8];
                }

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks)
                {
                    const gr_half8_t a_v = (row < R) ? *(const gr_half8_t*) (&sh.p2.sh_a[warp][row][ks * 16 + k0_lane]) : zero_h8;
                    const gr_half8_t b_v = *(const gr_half8_t*) (&sh.p2.sh_b[warp][row][ks * 16 + k0_lane]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v, a_v, acc);
                }
                __syncwarp();

                if (d_next < D)
                    stage_nh((d_next >> 3) + l8);
            }

            __syncthreads();
            if (row < R)
            {
                const int j_base = hw * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    sh.p2_red[warp][row][j_base + i] = acc[i];
            }
            __syncthreads();

            if (tid < R * 16)
            {
                const int r = tid >> 4;
                const int jo = tid & 15;
                float sum = sh.p2_red[0][r][jo] + sh.p2_red[1][r][jo] + sh.p2_red[2][r][jo] + sh.p2_red[3][r][jo]
                          + sh.p2_red[4][r][jo] + sh.p2_red[5][r][jo] + sh.p2_red[6][r][jo] + sh.p2_red[7][r][jo];
                dots[((size_t) r * (M + 1) + j0 + jo) * H + h] = sum;
            }
            __syncthreads();
        }

        // Remainder rows (M % 16, i.e., the 4 inject rows on site calls): 16 individual (j, h) dots
        // spread across 16 blocks -> <= 6.25% max imbalance, zero 3rd wave, zero dynamic arrays.
        const int m_rem = M - (n_full << 4);
        const int total_tail = m_rem * H;
        for (int t = blockIdx.x; t < total_tail; t += gridDim.x)
        {
            const int jr = t >> 2;
            const int h = t & 3;
            const int j = (n_full << 4) + jr;
            const int4* f_row8 = (const int4*) (fn + ((size_t) j * H + h) * D);
            const int4* nh_base8 = (const int4*) (normed_h + (size_t) h * D);
            const bool fits_reg = (D8 <= 256);
            const int4 fv_reg = (fits_reg && tid < D8) ? f_row8[tid] : make_int4(0, 0, 0, 0);

            for (int r0 = 0; r0 < R; r0 += 4)
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const bool v1 = (r0 + 1) < R;
                const bool v2 = (r0 + 2) < R;
                const bool v3 = (r0 + 3) < R;
                if (fits_reg)
                {
                    if (tid < D8)
                    {
                        a0 = gr_fdot8_i4(fv_reg, nh_base8[(size_t) (r0 + 0) * row_stride8 + tid], a0);
                        if (v1) a1 = gr_fdot8_i4(fv_reg, nh_base8[(size_t) (r0 + 1) * row_stride8 + tid], a1);
                        if (v2) a2 = gr_fdot8_i4(fv_reg, nh_base8[(size_t) (r0 + 2) * row_stride8 + tid], a2);
                        if (v3) a3 = gr_fdot8_i4(fv_reg, nh_base8[(size_t) (r0 + 3) * row_stride8 + tid], a3);
                    }
                }
                else
                {
                    for (int c = tid; c < D8; c += 256)
                    {
                        const int4 fv = f_row8[c];
                        a0 = gr_fdot8_i4(fv, nh_base8[(size_t) (r0 + 0) * row_stride8 + c], a0);
                        if (v1) a1 = gr_fdot8_i4(fv, nh_base8[(size_t) (r0 + 1) * row_stride8 + c], a1);
                        if (v2) a2 = gr_fdot8_i4(fv, nh_base8[(size_t) (r0 + 2) * row_stride8 + c], a2);
                        if (v3) a3 = gr_fdot8_i4(fv, nh_base8[(size_t) (r0 + 3) * row_stride8 + c], a3);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    a0 += __shfl_down_sync(0xffffffffu, a0, off);
                    a1 += __shfl_down_sync(0xffffffffu, a1, off);
                    a2 += __shfl_down_sync(0xffffffffu, a2, off);
                    a3 += __shfl_down_sync(0xffffffffu, a3, off);
                }
                if (lane == 0)
                {
                    sh.p2_red[warp][0][0] = a0;
                    sh.p2_red[warp][0][1] = a1;
                    sh.p2_red[warp][0][2] = a2;
                    sh.p2_red[warp][0][3] = a3;
                }
                __syncthreads();
                if (tid < 4 && (r0 + tid) < R)
                {
                    float sum = sh.p2_red[0][0][tid] + sh.p2_red[1][0][tid] + sh.p2_red[2][0][tid] + sh.p2_red[3][0][tid]
                              + sh.p2_red[4][0][tid] + sh.p2_red[5][0][tid] + sh.p2_red[6][0][tid] + sh.p2_red[7][0][tid];
                    dots[((size_t) (r0 + tid) * (M + 1) + j) * H + h] = sum;
                }
                __syncthreads();
            }
        }
    }

    gr_grid_barrier(gridDim.x, barrier);

    // -------------------------------------------------------------------------
    // Phase 3: double-buffered 32-col/block FP16 WMMA finalize (8 warps = 2/stream)
    // -------------------------------------------------------------------------
    const int n_tiles32 = D >> 5;
    if (blockIdx.x >= n_tiles32) return;

    const int tile_half = warp >> 2;     // 0 or 1 (16 cols each)
    const int h = warp & 3;              // 0..3
    const int qs = grp;                  // 0..3 quad within 16 cols
    const int kp = l8;                   // 0..7 k-pair within 16-k tile
    const int col_b = qs * 4;
    const int lr_stride = LR + 8;

    // Issue first two 128B upt loads per quad (k0 = 0, 16 -> 8 KB/CU) BEFORE computing t_sh.
    const int init_q0 = blockIdx.x * 8 + tile_half * 4;
    const int4* u_quad = (const int4*) (upt + (((size_t) h * D4 + init_q0 + qs) * LR) * 4);
    int4 u_cur0 = u_quad[kp];
    int4 u_cur1 = (LR >= 32) ? u_quad[8 + kp] : make_int4(0, 0, 0, 0);

    const float4* dots4 = (const float4*) dots;
    half* t_sh_h = (half*) sh.p3.t_sh;
    for (int idx = tid; idx < R * LR; idx += 256)
    {
        const int r = idx / LR;
        const int i = idx - r * LR;
        const float4 d4 = dots4[(size_t) r * (M + 1) + i];
        const float v = (d4.x + d4.y + d4.z + d4.w) * 0.25f;
        t_sh_h[(size_t) r * lr_stride + i] = __float2half_rn(v * sigmoidf_(v));
    }
    if (post && blockIdx.x == 0 && tid < R * H)
    {
        const int r = tid >> 2;
        const int hh = tid & 3;
        const float4 d4 = dots4[(size_t) r * (M + 1) + LR + hh];
        const float v = (d4.x + d4.y + d4.z + d4.w) * 0.25f;
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    for (int tile32 = blockIdx.x; tile32 < n_tiles32; tile32 += gridDim.x)
    {
        const int block_q0 = tile32 * 8 + tile_half * 4;
        if (tile32 > blockIdx.x)
        {
            u_quad = (const int4*) (upt + (((size_t) h * D4 + block_q0 + qs) * LR) * 4);
            u_cur0 = u_quad[kp];
            u_cur1 = (LR >= 32) ? u_quad[8 + kp] : make_int4(0, 0, 0, 0);
        }

        gr_float8_t g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int k0 = 0; k0 < LR; k0 += 32)
        {
            {
                const uint32_t p0 = __byte_perm(u_cur0.x, u_cur0.z, 0x5410u);
                const uint32_t p1 = __byte_perm(u_cur0.x, u_cur0.z, 0x7632u);
                const uint32_t p2 = __byte_perm(u_cur0.y, u_cur0.w, 0x5410u);
                const uint32_t p3 = __byte_perm(u_cur0.y, u_cur0.w, 0x7632u);
                ((uint32_t*) sh.p3.wk.u[0][warp][col_b + 0])[kp] = p0;
                ((uint32_t*) sh.p3.wk.u[0][warp][col_b + 1])[kp] = p1;
                ((uint32_t*) sh.p3.wk.u[0][warp][col_b + 2])[kp] = p2;
                ((uint32_t*) sh.p3.wk.u[0][warp][col_b + 3])[kp] = p3;
            }
            const bool has_k1 = (k0 + 16) < LR;
            if (has_k1)
            {
                const uint32_t p0 = __byte_perm(u_cur1.x, u_cur1.z, 0x5410u);
                const uint32_t p1 = __byte_perm(u_cur1.x, u_cur1.z, 0x7632u);
                const uint32_t p2 = __byte_perm(u_cur1.y, u_cur1.w, 0x5410u);
                const uint32_t p3 = __byte_perm(u_cur1.y, u_cur1.w, 0x7632u);
                ((uint32_t*) sh.p3.wk.u[1][warp][col_b + 0])[kp] = p0;
                ((uint32_t*) sh.p3.wk.u[1][warp][col_b + 1])[kp] = p1;
                ((uint32_t*) sh.p3.wk.u[1][warp][col_b + 2])[kp] = p2;
                ((uint32_t*) sh.p3.wk.u[1][warp][col_b + 3])[kp] = p3;
            }
            __syncwarp();

            int4 u_nxt0 = make_int4(0, 0, 0, 0);
            int4 u_nxt1 = make_int4(0, 0, 0, 0);
            if (k0 + 32 < LR)
            {
                u_nxt0 = u_quad[((k0 + 32) >> 1) + kp];
                if (k0 + 48 < LR)
                    u_nxt1 = u_quad[((k0 + 48) >> 1) + kp];
            }

            {
                const gr_half8_t a_v0 = (row < R) ? *(const gr_half8_t*) (&sh.p3.t_sh[(size_t) row * lr_stride + k0 + k0_lane]) : zero_h8;
                const gr_half8_t b_v0 = *(const gr_half8_t*) (&sh.p3.wk.u[0][warp][row][k0_lane]);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v0, a_v0, g_acc);
            }
            if (has_k1)
            {
                const gr_half8_t a_v1 = (row < R) ? *(const gr_half8_t*) (&sh.p3.t_sh[(size_t) row * lr_stride + k0 + 16 + k0_lane]) : zero_h8;
                const gr_half8_t b_v1 = *(const gr_half8_t*) (&sh.p3.wk.u[1][warp][row][k0_lane]);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v1, a_v1, g_acc);
            }
            __syncwarp();
            u_cur0 = u_nxt0;
            u_cur1 = u_nxt1;
        }

        __syncthreads();
        if (row < R)
        {
            const int warp_col0 = tile32 * 32 + tile_half * 16;
            const gr_half8_t nh = *(const gr_half8_t*) (normed_h + ((size_t) row * H + h) * D + warp_col0 + k0_lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                sh.p3.wk.o[tile_half][h][row][k0_lane + i] = sigmoidf_(g_acc[i]) * (float) nh[i];
        }
        __syncthreads();

        if (tid < R * 16)
        {
            const int r = tid >> 4;
            const int col_pair = tid & 15;
            const int th = col_pair >> 3;
            const int c0 = (col_pair & 7) << 1;
            const float v0 = (sh.p3.wk.o[th][0][r][c0] + sh.p3.wk.o[th][1][r][c0]
                            + sh.p3.wk.o[th][2][r][c0] + sh.p3.wk.o[th][3][r][c0]) * 0.25f;
            const float v1 = (sh.p3.wk.o[th][0][r][c0 + 1] + sh.p3.wk.o[th][1][r][c0 + 1]
                            + sh.p3.wk.o[th][2][r][c0 + 1] + sh.p3.wk.o[th][3][r][c0 + 1]) * 0.25f;
            const size_t pair_idx = (((size_t) r * D + tile32 * 32) >> 1) + col_pair;
            if constexpr (HALF_OUT)
                ((half2*) mixed)[pair_idx] = __floats2half2_rn(v0, v1);
            else
                ((float2*) mixed)[pair_idx] = make_float2(v0, v1);
        }
        if (tile32 + gridDim.x < n_tiles32)
            __syncthreads();
    }
#endif
}

static inline bool gr_rocm_fused_enabled()
{
    const char* e = std::getenv("EXL3_GR_ROCM_FUSED");
    return !(e && e[0] == '0');
}

static inline bool gr_rocm_fused_device_info(int device, int* out_num_cus)
{
    static int cached_cus[GR_MAX_DEVICES] = {};
    static bool known[GR_MAX_DEVICES] = {};
    if (device < 0 || device >= GR_MAX_DEVICES) return false;
    if (!known[device])
    {
        const auto* prop = at::cuda::getDeviceProperties(device);
        cached_cus[device] = (std::strncmp(prop->gcnArchName, "gfx12", 5) == 0) ? prop->multiProcessorCount : 0;
        known[device] = true;
    }
    *out_num_cus = cached_cus[device];
    return cached_cus[device] >= 4;
}

static inline int gr_rocm_fused_kernel_max_blocks(int device, int slot, const void* func)
{
    static int cached_max[GR_MAX_DEVICES][6] = {};
    static bool known[GR_MAX_DEVICES][6] = {};
    if (device < 0 || device >= GR_MAX_DEVICES || slot < 0 || slot >= 6) return 0;
    if (!known[device][slot])
    {
        int max_blocks = 0;
        cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, func, 256, 0);
        cached_max[device][slot] = (err == cudaSuccess && max_blocks >= 1) ? max_blocks : 0;
        known[device][slot] = true;
    }
    return cached_max[device][slot];
}

static inline bool gr_rocm_fused_kernel_resident(int device, int slot, const void* func)
{
    return gr_rocm_fused_kernel_max_blocks(device, slot, func) >= 1;
}

static inline bool gr_mix_fused_rocm_try
(
    int device,
    float* s_p,
    const float* ws_p,
    const half* fn_p,
    const half* up_p,
    const half* w_p,
    const void* yp_p,
    const float* pp_p,
    bool yp_half,
    bool fold_fast,
    float* dots_p,
    float* post_p,
    void* mix_p,
    bool hout,
    int M,
    int D,
    int LR,
    int R,
    float rms_eps,
    half* norm_p,
    int* barrier_p,
    cudaStream_t stream
)
{
    if (!gr_rocm_fused_enabled()) return false;
    if (R < 1 || R > 16 || D < 64 || (D & 63) != 0 || LR < 16 || (LR & 15) != 0) return false;
    if (((uintptr_t) s_p | (uintptr_t) ws_p | (uintptr_t) fn_p | (uintptr_t) up_p |
         (uintptr_t) w_p | (uintptr_t) yp_p | (uintptr_t) dots_p | (uintptr_t) mix_p) & 15)
        return false;

    int num_cus = 0;
    if (!gr_rocm_fused_device_info(device, &num_cus)) return false;
    const int grid_g = (num_cus / 4) * 4;
    if (grid_g < 4) return false;

    const int norm_mode = fold_fast ? (yp_half ? 2 : 3) : (ws_p ? 1 : 0);

    auto try_launch = [&](auto is_r1, auto half_tag, int slot) -> bool
    {
        constexpr bool H_OUT = decltype(half_tag)::value;
        if constexpr (decltype(is_r1)::value)
        {
            if (!gr_rocm_fused_kernel_resident(device, slot, (const void*) &gr_mix_fused_r1_rocm_kernel<H_OUT>))
                return false;
            gr_mix_fused_r1_rocm_kernel<H_OUT><<<grid_g, 256, 0, stream>>>
                (s_p, ws_p, fn_p, up_p, w_p, yp_p, pp_p, norm_p, dots_p, post_p, mix_p, barrier_p,
                 M, D, LR, rms_eps, norm_mode);
        }
        else
        {
            if (!gr_rocm_fused_kernel_resident(device, slot, (const void*) &gr_mix_fused_wmma_rocm_kernel<H_OUT>))
                return false;
            gr_mix_fused_wmma_rocm_kernel<H_OUT><<<grid_g, 256, 0, stream>>>
                (s_p, ws_p, fn_p, up_p, w_p, yp_p, pp_p, norm_p, dots_p, post_p, mix_p, barrier_p,
                 M, D, LR, R, rms_eps, norm_mode);
        }
        cuda_check(cudaPeekAtLastError());
        return true;
    };

    if (R == 1)
    {
        if (LR > 2048) return false;
        return hout ? try_launch(std::true_type{}, std::true_type{}, 0)
                    : try_launch(std::true_type{}, std::false_type{}, 1);
    }

    if ((size_t) R * (LR + 8) > 12288) return false;
    return hout ? try_launch(std::false_type{}, std::true_type{}, 2)
                : try_launch(std::false_type{}, std::false_type{}, 3);
}

// =============================================================================
// Native RDNA4 (gfx12) Exact Pre-Packed FP16 WMMA fused decode kernel for GatedResidual
// (R = 2..16, H = 4, D % 64 == 0, LR >= 16, LR % 16 == 0, R * (LR + 8) <= 4224).
//
// Pre-packed FP16 weights match the exact gfx1201 v_wmma_f32_16x16x16_f16 lane layout,
// eliminating ALL runtime __byte_perm transposes, LDS B-staging, and m_rem tail stalls
// at zero quality loss (exact FP16 parity vs gr_mix):
//   - fn_pk:  [n_full, H, D/16, 2(hw), 16(row), 8(k8)] half (M_pad = ceil16(M), zero-padded)
//             -> lane = hw * 16 + row loads 16B (8 halves) = 1 FP16 WMMA B operand
//   - upt_pk: [H, D/16, LR/16, 2(hw), 16(col), 8(k8)] half
//             -> lane = hw * 16 + col loads 16B (8 halves) = 1 FP16 WMMA B operand
// Static LDS = 12,544 B (19.1% of 64 KB CU LDS -> 3 WGs/CU = 192 WGs on R9700 ->
// single-wave 2-way K-split Phase 2 + single-wave 16-col/WG Phase 3 with 4-deep int4 bursts).
// =============================================================================

template <bool HALF_OUT>
__global__ __launch_bounds__(256, 3)
void gr_mix_fused_fp16_pk_rocm_kernel
(
    float* __restrict__ streams,           // (R, 4, D)
    const float* __restrict__ wstreams,    // (R, 4, D) or null
    const half* __restrict__ fn_pk,        // (n_full, 4, D/16, 2, 16, 8)
    const half* __restrict__ upt_pk,       // (4, D/16, LR/16, 2, 16, 8)
    const half* __restrict__ w,            // (4 * D)
    const void* __restrict__ y_prev,       // (R, D) or null
    const float* __restrict__ post_prev,   // (R, 4) or null
    half* __restrict__ normed_h,           // (R, 4, D) scratch
    float* __restrict__ dots,              // (R, M + 1, 4) scratch (K-half 0 or full)
    float* __restrict__ dots_split,        // (R, M + 1, 4) scratch (K-half 1 when K-split)
    float* __restrict__ post,              // (R, 4) or null
    void* __restrict__ mixed,              // (R, D) half or float
    int* __restrict__ barrier,             // (2) agent-scope sense-reversing barrier
    const int M,
    const int n_full,
    const int D,
    const int LR,
    const int R,
    const float rms_eps,
    const int norm_mode
)
{
#if defined(__GFX12__)
    constexpr int H = 4;
    constexpr int NWARPS = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;             // 0..31
    const int row = lane & 15;             // 0..15 (M/N lane index)
    const int hw = lane >> 4;              // 0..1  (K-half 0..7 vs 8..15)
    const int k0_lane = hw * 8;            // 0 or 8

    // 12,544 B total unioned static LDS (19.1% of 64 KB CU LDS -> allows 3 WGs/CU).
    __shared__ __align__(16) union {
        float sq[8];
        float p2_red[NWARPS][16][16];      // 8,192 B
        struct {
            float o[H][16][16];            // 4,096 B
            _Float16 t_sh[4224];           // 8,448 B (R * (LR + 8) <= 4224; R=16, LR=256 -> 4224)
        } p3;
    } sh;

    const gr_half8_t zero_h8 = {
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0,
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0
    };

    // -------------------------------------------------------------------------
    // Phase 1: optional fold_apply + exact FP32 RMSNorm -> normed_h[R, 4, D]
    // -------------------------------------------------------------------------
    gr_fused_norm_phase1(streams, wstreams, w, y_prev, post_prev, normed_h, sh.sq, R, D, rms_eps, norm_mode);
    gr_grid_barrier(gridDim.x, barrier);

    // -------------------------------------------------------------------------
    // Phase 2: 2-way K-split direct coalesced FP16 WMMA dots (zero LDS B,
    //          4-deep int4 prefetch burst, zero m_rem tail via M_pad padding)
    // -------------------------------------------------------------------------
    const int total_full_tiles = n_full * H;
    const int n_k16 = D >> 4;
    const bool do_ksplit = (dots_split != nullptr) && (gridDim.x > total_full_tiles)
                        && (n_k16 >= 2) && ((n_k16 & 1) == 0);
    {
        const size_t tile_stride_i4 = (size_t) n_k16 * 32;
        const int half_k16 = n_k16 >> 1;
        const int total_work = do_ksplit ? (total_full_tiles << 1) : total_full_tiles;

        for (int work = blockIdx.x; work < total_work; work += gridDim.x)
        {
            const int tile = do_ksplit ? (work >> 1) : work;
            const int kh   = do_ksplit ? (work & 1)  : 0;
            const int jb_idx = tile >> 2;
            const int h = tile & 3;
            const int j0 = jb_idx << 4;

            const int k16_begin = do_ksplit ? (kh * half_k16) : 0;
            const int k16_end   = do_ksplit ? (k16_begin + half_k16) : n_k16;

            const int4* fn_tile = (const int4*) fn_pk + (size_t) tile * tile_stride_i4;
            const half* nh_row = (row < R) ? (normed_h + ((size_t) row * H + h) * D + k0_lane) : nullptr;

            gr_float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            auto run_k16_step = [&](int k16_val, int4 w_val) {
                const gr_half8_t a_v = nh_row ? *(const gr_half8_t*) (nh_row + ((size_t) k16_val << 4)) : zero_h8;
                gr_half8_t b_v;
                __builtin_memcpy(&b_v, &w_val, sizeof(b_v));
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v, a_v, acc);
            };

            int k16 = k16_begin + warp;
            if (((k16_end - k16_begin) & 31) == 0)
            {
                // 4-deep int4 burst prefetch (D=2048 K-split k16_span=64 -> 2 bursts of 4 int4/warp).
                for (; k16 < k16_end; k16 += 4 * NWARPS)
                {
                    const int4* fn_w = fn_tile + (size_t) k16 * 32 + lane;
                    const int4 w0 = fn_w[0];
                    const int4 w1 = fn_w[256];
                    const int4 w2 = fn_w[512];
                    const int4 w3 = fn_w[768];
                    run_k16_step(k16 +  0, w0);
                    run_k16_step(k16 +  8, w1);
                    run_k16_step(k16 + 16, w2);
                    run_k16_step(k16 + 24, w3);
                }
            }
            else
            {
                int4 w_cur = (k16 < k16_end) ? fn_tile[(size_t) k16 * 32 + lane] : make_int4(0, 0, 0, 0);
                for (; k16 < k16_end; k16 += NWARPS)
                {
                    const int k16_nxt = k16 + NWARPS;
                    const int4 w_nxt = (k16_nxt < k16_end) ? fn_tile[(size_t) k16_nxt * 32 + lane] : make_int4(0, 0, 0, 0);
                    run_k16_step(k16, w_cur);
                    w_cur = w_nxt;
                }
            }

            if (row < R)
            {
                const int j_base = hw * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    sh.p2_red[warp][row][j_base + i] = acc[i];
            }
            __syncthreads();

            if (tid < R * 16)
            {
                const int r = tid >> 4;
                const int jo = tid & 15;
                if (j0 + jo < M)
                {
                    const float sum = sh.p2_red[0][r][jo] + sh.p2_red[1][r][jo] + sh.p2_red[2][r][jo] + sh.p2_red[3][r][jo]
                                    + sh.p2_red[4][r][jo] + sh.p2_red[5][r][jo] + sh.p2_red[6][r][jo] + sh.p2_red[7][r][jo];
                    float* dst = (kh == 0) ? dots : dots_split;
                    dst[((size_t) r * (M + 1) + j0 + jo) * H + h] = sum;
                }
            }
            __syncthreads();
        }
    }

    gr_grid_barrier(gridDim.x, barrier);

    // -------------------------------------------------------------------------
    // Phase 3: 16-col/WG (128 tiles @ D=2048 -> 1 single wave @ 192 WGs),
    //          2 K-halves x 4 streams/WG, exact FP16 t_sh + direct coalesced
    //          FP16 WMMA with 4-deep upt_pk prefetch overlapped with t_sh SiLU
    // -------------------------------------------------------------------------
    const int n_col16 = D >> 4;
    if (blockIdx.x >= n_col16) return;

    const int n_k16_up = LR >> 4;
    const int lr_stride = LR + 8;          // +16B (+4 banks) -> zero bank conflicts
    const size_t up_tile_stride_i4 = (size_t) n_k16_up * 32;

    const int kh = warp >> 2;              // 0 or 1 (K-half)
    const int h  = warp & 3;               // 0..3   (stream)
    const int k16_half  = (n_k16_up + 1) >> 1;
    const int k16_start = kh * k16_half;
    const int k16_end   = (kh == 0) ? k16_half : n_k16_up;
    const int k16_span  = k16_end - k16_start;
    const bool has_k4   = (k16_span >= 4);
    const bool fast_k8  = (k16_span == 8);
    const bool fast_k4  = (k16_span == 4);

    // Issue first 4 int4 upt_pk loads BEFORE computing t_sh so DRAM latency overlaps.
    const int4* u_base = (const int4*) upt_pk + ((size_t) h * n_col16 + blockIdx.x) * up_tile_stride_i4;
    int4 u0, u1, u2, u3;
    if (has_k4)
    {
        const int4* u_p = u_base + (size_t) k16_start * 32 + lane;
        u0 = u_p[0];
        u1 = u_p[32];
        u2 = u_p[64];
        u3 = u_p[96];
    }
    else
    {
        u0 = (k16_start + 0 < k16_end) ? u_base[(size_t) (k16_start + 0) * 32 + lane] : make_int4(0, 0, 0, 0);
        u1 = (k16_start + 1 < k16_end) ? u_base[(size_t) (k16_start + 1) * 32 + lane] : make_int4(0, 0, 0, 0);
        u2 = (k16_start + 2 < k16_end) ? u_base[(size_t) (k16_start + 2) * 32 + lane] : make_int4(0, 0, 0, 0);
        u3 = (k16_start + 3 < k16_end) ? u_base[(size_t) (k16_start + 3) * 32 + lane] : make_int4(0, 0, 0, 0);
    }

    const float4* dots4 = (const float4*) dots;
    const float4* dots_split4 = do_ksplit ? (const float4*) dots_split : nullptr;
    auto load_dot_mean = [&](int r, int i) -> float {
        const size_t idx = (size_t) r * (M + 1) + i;
        float4 d4 = dots4[idx];
        if (dots_split4)
        {
            const float4 ds = dots_split4[idx];
            d4.x += ds.x; d4.y += ds.y; d4.z += ds.z; d4.w += ds.w;
        }
        return (d4.x + d4.y + d4.z + d4.w) * 0.25f;
    };

    half* t_sh_h = (half*) sh.p3.t_sh;
    for (int idx = tid; idx < R * LR; idx += 256)
    {
        const int r = idx / LR;
        const int i = idx - r * LR;
        const float v = load_dot_mean(r, i);
        t_sh_h[(size_t) r * lr_stride + i] = __float2half_rn(v * sigmoidf_(v));
    }
    if (post && blockIdx.x == 0 && tid < R * H)
    {
        const int r = tid >> 2;
        const int hh = tid & 3;
        const float v = load_dot_mean(r, LR + hh);
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    const _Float16* t_row = (row < R) ? (sh.p3.t_sh + (size_t) row * lr_stride + k0_lane) : nullptr;

    for (int col16 = blockIdx.x; col16 < n_col16; col16 += gridDim.x)
    {
        if (col16 > blockIdx.x)
        {
            u_base = (const int4*) upt_pk + ((size_t) h * n_col16 + col16) * up_tile_stride_i4;
            if (has_k4)
            {
                const int4* u_p = u_base + (size_t) k16_start * 32 + lane;
                u0 = u_p[0];
                u1 = u_p[32];
                u2 = u_p[64];
                u3 = u_p[96];
            }
            else
            {
                u0 = (k16_start + 0 < k16_end) ? u_base[(size_t) (k16_start + 0) * 32 + lane] : make_int4(0, 0, 0, 0);
                u1 = (k16_start + 1 < k16_end) ? u_base[(size_t) (k16_start + 1) * 32 + lane] : make_int4(0, 0, 0, 0);
                u2 = (k16_start + 2 < k16_end) ? u_base[(size_t) (k16_start + 2) * 32 + lane] : make_int4(0, 0, 0, 0);
                u3 = (k16_start + 3 < k16_end) ? u_base[(size_t) (k16_start + 3) * 32 + lane] : make_int4(0, 0, 0, 0);
            }
        }

        gr_float8_t g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        auto run_up_step = [&](int k16_val, int4 u_val) {
            const gr_half8_t a_v = t_row ? *(const gr_half8_t*) (t_row + ((size_t) k16_val << 4)) : zero_h8;
            gr_half8_t b_v;
            __builtin_memcpy(&b_v, &u_val, sizeof(b_v));
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v, a_v, g_acc);
        };

        if (fast_k8)
        {
            const int4* u_p2 = u_base + (size_t) (k16_start + 4) * 32 + lane;
            const int4 u4 = u_p2[0];
            const int4 u5 = u_p2[32];
            const int4 u6 = u_p2[64];
            const int4 u7 = u_p2[96];
            run_up_step(k16_start + 0, u0);
            run_up_step(k16_start + 1, u1);
            run_up_step(k16_start + 2, u2);
            run_up_step(k16_start + 3, u3);
            run_up_step(k16_start + 4, u4);
            run_up_step(k16_start + 5, u5);
            run_up_step(k16_start + 6, u6);
            run_up_step(k16_start + 7, u7);
        }
        else if (fast_k4)
        {
            run_up_step(k16_start + 0, u0);
            run_up_step(k16_start + 1, u1);
            run_up_step(k16_start + 2, u2);
            run_up_step(k16_start + 3, u3);
        }
        else
        {
            for (int k16 = k16_start; k16 < k16_end; ++k16)
            {
                const int4 u_nxt = (k16 + 4 < k16_end) ? u_base[(size_t) (k16 + 4) * 32 + lane] : make_int4(0, 0, 0, 0);
                run_up_step(k16, u0);
                u0 = u1;
                u1 = u2;
                u2 = u3;
                u3 = u_nxt;
            }
        }

        if (kh == 1 && row < R)
        {
            float* o_dst = sh.p3.o[h][row] + k0_lane;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                o_dst[i] = g_acc[i];
        }
        __syncthreads();

        if (kh == 0 && row < R)
        {
            const int col0 = col16 << 4;
            const gr_half8_t nh = *(const gr_half8_t*) (normed_h + ((size_t) row * H + h) * D + col0 + k0_lane);
            float* o_dst = sh.p3.o[h][row] + k0_lane;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const float g_sum = g_acc[i] + o_dst[i];
                o_dst[i] = sigmoidf_(g_sum) * (float) nh[i];
            }
        }
        __syncthreads();

        if (tid < R * 8)
        {
            const int r = tid >> 3;
            const int col_pair = tid & 7;
            const int c0 = col_pair << 1;
            const float v0 = (sh.p3.o[0][r][c0] + sh.p3.o[1][r][c0]
                            + sh.p3.o[2][r][c0] + sh.p3.o[3][r][c0]) * 0.25f;
            const float v1 = (sh.p3.o[0][r][c0 + 1] + sh.p3.o[1][r][c0 + 1]
                            + sh.p3.o[2][r][c0 + 1] + sh.p3.o[3][r][c0 + 1]) * 0.25f;
            const size_t pair_idx = (((size_t) r * D + (col16 << 4)) >> 1) + col_pair;
            if constexpr (HALF_OUT)
                ((half2*) mixed)[pair_idx] = __floats2half2_rn(v0, v1);
            else
                ((float2*) mixed)[pair_idx] = make_float2(v0, v1);
        }
        if (col16 + gridDim.x < n_col16)
            __syncthreads();
    }
#endif
}

static inline bool gr_rocm_fp16_pk_enabled()
{
    const char* e = std::getenv("EXL3_GR_ROCM_FP16_PK");
    return !(e && e[0] == '0');
}

static inline bool gr_mix_fused_fp16_pk_rocm_try
(
    int device,
    float* s_p,
    const float* ws_p,
    const half* fn_pk_p,
    const half* up_pk_p,
    const half* w_p,
    const void* yp_p,
    const float* pp_p,
    bool yp_half,
    bool fold_fast,
    float* dots_p,
    float* dots_split_p,
    float* post_p,
    void* mix_p,
    bool hout,
    int M,
    int n_full,
    int D,
    int LR,
    int R,
    float rms_eps,
    half* norm_p,
    int* barrier_p,
    cudaStream_t stream
)
{
    if (!gr_rocm_fp16_pk_enabled()) return false;
    if (R < 2 || R > 16 || D < 64 || (D & 63) != 0 || LR < 16 || (LR & 15) != 0) return false;
    if ((size_t) R * (LR + 8) > 4224) return false;
    if (n_full <= 0 || fn_pk_p == nullptr || up_pk_p == nullptr) return false;

    const uintptr_t align_mask = (uintptr_t) s_p | (uintptr_t) ws_p | (uintptr_t) fn_pk_p
                               | (uintptr_t) up_pk_p | (uintptr_t) w_p | (uintptr_t) yp_p
                               | (uintptr_t) dots_p | (uintptr_t) dots_split_p | (uintptr_t) mix_p
                               | (uintptr_t) norm_p;
    if (align_mask & 15) return false;

    int num_cus = 0;
    if (!gr_rocm_fused_device_info(device, &num_cus)) return false;
    const int base_grid = (num_cus / 4) * 4;
    if (base_grid < 4) return false;

    const int norm_mode = fold_fast ? (yp_half ? 2 : 3) : (ws_p ? 1 : 0);

    auto try_launch = [&](auto half_tag, int slot) -> bool
    {
        constexpr bool H_OUT = decltype(half_tag)::value;
        const int max_blocks = gr_rocm_fused_kernel_max_blocks(device, slot, (const void*) &gr_mix_fused_fp16_pk_rocm_kernel<H_OUT>);
        if (max_blocks < 1) return false;
        const int blocks_per_cu = std::min(max_blocks, 3);
        const int grid_g = base_grid * blocks_per_cu;
        gr_mix_fused_fp16_pk_rocm_kernel<H_OUT><<<grid_g, 256, 0, stream>>>
            (s_p, ws_p, fn_pk_p, up_pk_p, w_p, yp_p, pp_p,
             norm_p, dots_p, dots_split_p, post_p, mix_p, barrier_p,
             M, n_full, D, LR, R, rms_eps, norm_mode);
        cuda_check(cudaPeekAtLastError());
        return true;
    };

    return hout ? try_launch(std::true_type{}, 4)
                : try_launch(std::false_type{}, 5);
}

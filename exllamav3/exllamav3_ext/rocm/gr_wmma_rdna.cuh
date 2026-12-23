#pragma once

// Native RDNA4 (gfx12) FP16 WMMA decode kernels for GatedResidual (R = 2..16, H = 4):
//   1. gr_dots_decode_wmma_rocm_kernel: computes dots[r, j, h] = normed_h[r, h, :] . fn[j, h, :]
//      with 128-byte coalesced fn loads into bank-free LDS sh_b (NWARPS=8 splitting D, JB=8 rows/block).
//   2. gr_finalize_decode_wmma_rocm_kernel: computes t = silu(mean_h(dots)), post = 2*sigmoid(...),
//      g = t @ upt, mixed = mean_h(sigmoid(g) * normed_h) using 16-byte coalesced upt loads and
//      bank-conflict-free 24-half-stride LDS transpose (4 warps = 1 warp/stream, 16 cols/block).

#if defined(__GFX12__)
using gr_half8_t = _Float16 __attribute__((ext_vector_type(8)));
using gr_float8_t = float __attribute__((ext_vector_type(8)));
#endif

template <int H, int NWARPS>
__global__ __launch_bounds__(NWARPS * 32)
void gr_dots_decode_wmma_rocm_kernel
(
    const half* __restrict__ normed_h,   // (R, H, D)
    const half* __restrict__ fn,         // (M, H, D)
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D,
    const int R
)
{
#if defined(__GFX12__)
    const int bid = blockIdx.x;
    const int jb_idx = bid / H;
    const int h = bid - jb_idx * H;
    const int j0 = jb_idx * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;           // 0..3
    const int l8 = lane & 7;             // 0..7 (8 x 16B = 128B full coalesced cacheline!)
    const int row = lane & 15;
    const int hw = lane >> 4;
    const int k0 = hw * 8;

    const int D8 = D >> 3;
    const size_t fn_row_stride8 = (size_t) H * D8;
    const int4* fn_base8 = (const int4*) (fn + ((size_t) j0 * H + h) * D);
    const half* nh_row = (row < R) ? (normed_h + ((size_t) row * H + h) * D) : nullptr;

    // 72 halves = 144B/row = 36 uint32 banks -> 16B aligned & 0 bank conflicts on both writes & ds_read_b128.
    __shared__ __align__(16) _Float16 sh_b[NWARPS][8][72];

    const gr_half8_t zero_h8 = {
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0,
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0
    };
    gr_float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_stride = NWARPS * 64;
    const int r0 = grp;
    const int r1 = grp + 4;
    const bool valid0 = (j0 + r0) < M;
    const bool valid1 = (j0 + r1) < M;
    const int4* f0_ptr = fn_base8 + (size_t) r0 * fn_row_stride8;
    const int4* f1_ptr = fn_base8 + (size_t) r1 * fn_row_stride8;

    int d0 = warp * 64;
    int4 v0 = make_int4(0, 0, 0, 0), v1 = make_int4(0, 0, 0, 0);
    if (d0 < D)
    {
        const int col8 = (d0 >> 3) + l8;
        v0 = valid0 ? f0_ptr[col8] : make_int4(0, 0, 0, 0);
        v1 = valid1 ? f1_ptr[col8] : make_int4(0, 0, 0, 0);
    }

    for (; d0 < D; d0 += k_stride)
    {
        ((int4*) sh_b[warp][r0])[l8] = v0;
        ((int4*) sh_b[warp][r1])[l8] = v1;
        __syncwarp();

        const int d_next = d0 + k_stride;
        if (d_next < D)
        {
            const int col8 = (d_next >> 3) + l8;
            v0 = valid0 ? f0_ptr[col8] : make_int4(0, 0, 0, 0);
            v1 = valid1 ? f1_ptr[col8] : make_int4(0, 0, 0, 0);
        }

        const _Float16* sb_row = (row < 8) ? sh_b[warp][row] : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const gr_half8_t a_v = nh_row ? *(const gr_half8_t*) (nh_row + d0 + ks * 16 + k0) : zero_h8;
            const gr_half8_t b_v = sb_row ? *(const gr_half8_t*) (sb_row + ks * 16 + k0) : zero_h8;
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v, a_v, acc);
        }
        __syncwarp();
    }

    __syncthreads();
    // Reuse sh_b (9216B) as reduction buffer [NWARPS][16][8] floats (4096B for NWARPS=8).
    float (*sh_red)[16][8] = reinterpret_cast<float (*)[16][8]>(sh_b);
    if (hw == 0 && row < R)
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            sh_red[warp][row][i] = acc[i];
    }
    __syncthreads();

    if (tid < R * 8)
    {
        const int r = tid >> 3;
        const int jo = tid & 7;
        const int j = j0 + jo;
        if (j < M)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w)
                sum += sh_red[w][r][jo];
            dots[((size_t) r * (M + 1) + j) * H + h] = sum;
        }
    }
#endif
}

template <int H, bool HALF_OUT>
__global__ __launch_bounds__(H * 32)
void gr_finalize_decode_wmma_rocm_kernel
(
    const half* __restrict__ normed_h,   // (R, H, D)
    const float* __restrict__ dots,      // (R, M + 1, H)
    const half* __restrict__ upt,        // (H, D / 4, LR, 4)
    float* __restrict__ post,            // (R, H) or null
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,
    const int R
)
{
#if defined(__GFX12__)
    const int block_q0 = blockIdx.x * 4;
    const int block_col0 = blockIdx.x * 16;
    const int tid = threadIdx.x;
    const int h = tid >> 5;
    const int lane = tid & 31;
    const int row = lane & 15;
    const int hw = lane >> 4;
    const int k_off = hw * 8;
    const int qs = lane >> 3;            // 0..3 quad within 16 cols
    const int kp = lane & 7;             // 0..7 k-pair within 16-k tile
    const int D4 = D >> 2;
    const int M = LR + (post ? H : 0);

    // Issue first 16-byte upt load before dots reduction + SiLU so DRAM latency overlaps.
    const int4* u_quad = (const int4*) (upt + (((size_t) h * D4 + block_q0 + qs) * LR) * 4);
    int4 u_cur = u_quad[kp];

    const int lr_stride = LR + 8;
    extern __shared__ half t_sh[];       // (R, lr_stride) half, 16B aligned per row (LR % 16 == 0)
    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += H * 32)
    {
        const int r = idx / LR;
        const int i = idx - r * LR;
        float4 d4 = dots4[(size_t) r * (M + 1) + i];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        t_sh[(size_t) r * lr_stride + i] = __float2half_rn(v * sigmoidf_(v));
    }
    if (post && blockIdx.x == 0 && tid < R * H)
    {
        const int r = tid / H;
        const int hh = tid - r * H;
        float4 d4 = dots4[(size_t) r * (M + 1) + LR + hh];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    // Share static LDS between per-warp transposed B staging (3 KB) and epilogue stream sum (4 KB).
    // Stride 24 halves (48B = 12 uint32 banks) is 16B-aligned and bank-conflict-free for RDNA4 ds_read_b128.
    __shared__ __align__(16) union {
        _Float16 u[H][16][24];
        float o[H][16][16];
    } sh;

    const gr_half8_t zero_h8 = {
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0,
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0
    };
    gr_float8_t g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int col_b = qs * 4;

    for (int k0 = 0; k0 < LR; k0 += 16)
    {
        const uint32_t p0 = __byte_perm(u_cur.x, u_cur.z, 0x5410u);
        const uint32_t p1 = __byte_perm(u_cur.x, u_cur.z, 0x7632u);
        const uint32_t p2 = __byte_perm(u_cur.y, u_cur.w, 0x5410u);
        const uint32_t p3 = __byte_perm(u_cur.y, u_cur.w, 0x7632u);
        ((uint32_t*) sh.u[h][col_b + 0])[kp] = p0;
        ((uint32_t*) sh.u[h][col_b + 1])[kp] = p1;
        ((uint32_t*) sh.u[h][col_b + 2])[kp] = p2;
        ((uint32_t*) sh.u[h][col_b + 3])[kp] = p3;
        __syncwarp();

        int4 u_nxt = make_int4(0, 0, 0, 0);
        if (k0 + 16 < LR)
            u_nxt = u_quad[((k0 + 16) >> 1) + kp];

        const gr_half8_t a_v = (row < R) ? *(const gr_half8_t*) (t_sh + (size_t) row * lr_stride + k0 + k_off) : zero_h8;
        const gr_half8_t b_v = *(const gr_half8_t*) (&sh.u[h][row][k_off]);
        g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v, a_v, g_acc);
        __syncwarp();
        u_cur = u_nxt;
    }

    __syncthreads();
    if (row < R)
    {
        const gr_half8_t nh = *(const gr_half8_t*) (normed_h + ((size_t) row * H + h) * D + block_col0 + k_off);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            sh.o[h][row][k_off + i] = sigmoidf_(g_acc[i]) * (float) nh[i];
    }
    __syncthreads();

    for (int idx = tid; idx < R * 16; idx += H * 32)
    {
        const int r = idx >> 4;
        const int col_l = idx & 15;
        const float out_v = (sh.o[0][r][col_l] + sh.o[1][r][col_l] + sh.o[2][r][col_l] + sh.o[3][r][col_l]) * inv_h;
        if constexpr (HALF_OUT)
            ((half*) mixed)[(size_t) r * D + block_col0 + col_l] = __float2half_rn(out_v);
        else
            ((float*) mixed)[(size_t) r * D + block_col0 + col_l] = out_v;
    }
#endif
}

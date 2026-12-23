#pragma once

// Native RDNA4 (gfx12) skinny-M FP16 WMMA GEMM for hgemm (1 <= M <= 16, K % 16 == 0, N % 64 == 0).
// Covers FP16 -> FP32 (where rocBLAS/hipBLASLt has no matrix-core kernels on gfx12, hitting DFlash2
// o_proj/down_proj/DFlashInputLayer.proj and Qwen4 FP16 projections) as well as small-M FP16 -> FP16.
// Loads B[K, N] in 100% coalesced 128-byte cachelines (64 contiguous FP16 columns per block) and
// splits K across workgroups when N / 64 < 128 to saturate all 64 CUs on R9700.

#include <cstring>

#if defined(__GFX12__)
using hsk_half8_t = _Float16 __attribute__((ext_vector_type(8)));
using hsk_float8_t = float __attribute__((ext_vector_type(8)));
#endif

static inline bool hgemm_skinny_is_gfx12(int device)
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

template <bool DIRECT_OUT, bool OUT_FP32>
__global__ __launch_bounds__(128)
void hgemm_skinny_wmma_gfx12_kernel
(
    const half* __restrict__ A,          // (M, K) row-major
    const half* __restrict__ B,          // (K, N) row-major
    void* __restrict__ C_or_ws,          // DIRECT_OUT: (M, c_stride_m) half/float; else: (splits, M, N) float
    const int M,
    const int K,
    const int N,
    const int k_per_split,
    const int64_t c_stride_m
)
{
#if defined(__GFX12__)
    const int n0 = blockIdx.x * 64;
    const int split = blockIdx.y;
    const int k_start = split * k_per_split;
    const int k_end = min(K, k_start + k_per_split);
    if (k_start >= k_end) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;           // 0..3, each handles 16 columns
    const int lane = tid & 31;
    const int row = lane & 15;
    const int hw = lane >> 4;
    const int k_off = hw * 8;

    // Cooperative B load coordinates: 128 threads = 16 k-rows x 8 int4-vectors (64 halves = 128B/row).
    const int rk = tid >> 3;             // 0..15
    const int cv = tid & 7;              // 0..7 -> cols cv*8 .. cv*8+7
    const int c_base = cv * 8;

    // Transposed B tile: sh_b[64 cols][24 halves] -> 16B aligned & 0 bank conflicts on RDNA4 ds_read_b128.
    __shared__ __align__(16) _Float16 sh_b[64][24];

    const hsk_half8_t zero_h8 = {
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0,
        (_Float16) 0, (_Float16) 0, (_Float16) 0, (_Float16) 0
    };
    hsk_float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const half* a_row = (row < M) ? (A + (size_t) row * K) : nullptr;
    const int4* b_base = (const int4*) (B + n0);
    const size_t b_row_stride4 = (size_t) (N >> 3);

    int4 b_cur = b_base[(size_t) (k_start + rk) * b_row_stride4 + cv];

    for (int k = k_start; k < k_end; k += 16)
    {
        const _Float16* bh = (const _Float16*) &b_cur;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            sh_b[c_base + j][rk] = bh[j];
        __syncthreads();

        int4 b_nxt = make_int4(0, 0, 0, 0);
        if (k + 16 < k_end)
            b_nxt = b_base[(size_t) (k + 16 + rk) * b_row_stride4 + cv];

        const hsk_half8_t a_v = a_row ? *(const hsk_half8_t*) (a_row + k + k_off) : zero_h8;
        const hsk_half8_t b_v = *(const hsk_half8_t*) (&sh_b[warp * 16 + row][k_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b_v, a_v, acc);
        __syncthreads();
        b_cur = b_nxt;
    }

    if (row < M)
    {
        const int col0 = n0 + warp * 16 + k_off;
        if constexpr (DIRECT_OUT)
        {
            if constexpr (OUT_FP32)
            {
                float* dst = (float*) C_or_ws + (size_t) row * c_stride_m + col0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = acc[i];
            }
            else
            {
                half* dst = (half*) C_or_ws + (size_t) row * c_stride_m + col0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = __float2half_rn(acc[i]);
            }
        }
        else
        {
            float* dst = (float*) C_or_ws + ((size_t) split * M + row) * N + col0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = acc[i];
        }
    }
#endif
}

static bool hgemm_skinny_wmma_try
(
    const half* a_ptr,
    const half* b_ptr,
    void* c_ptr,
    bool output_fp32,
    int size_m,
    int size_k,
    int size_n,
    int64_t c_stride_m,
    int device,
    cudaStream_t stream
)
{
    static int mode = -1;
    if (mode < 0)
    {
        const char* e = std::getenv("EXL3_ROCM_SKINNY_WMMA");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    if (!mode || !hgemm_skinny_is_gfx12(device)) return false;
    if (size_m < 1 || size_m > 16 || size_k < 64 || (size_k & 15) != 0 || (size_n & 63) != 0)
        return false;
    // Focus on FP32 output (where rocBLAS lacks matrix-core kernels on gfx12) and skinny-M FP16 matrices (>= 512 cols).
    if (!output_fp32 && size_n < 512) return false;
    if (((uintptr_t) a_ptr | (uintptr_t) b_ptr) & 15) return false;

    const int n_blocks = size_n >> 6;    // size_n / 64
    int splits = 1;
    // Target >= 128 blocks across 64 CUs, keeping >= 256 K-elements per split and 16-aligned split size.
    while (splits * n_blocks < 128 && splits < 16 && (size_k / (splits * 2)) >= 256)
        splits *= 2;
    const int k_per_split = ((size_k + splits - 1) / splits + 15) & ~15;
    splits = (size_k + k_per_split - 1) / k_per_split;

    if (splits == 1)
    {
        dim3 grid(n_blocks, 1);
        if (output_fp32)
            hgemm_skinny_wmma_gfx12_kernel<true, true><<<grid, 128, 0, stream>>>
                (a_ptr, b_ptr, c_ptr, size_m, size_k, size_n, k_per_split, c_stride_m);
        else
            hgemm_skinny_wmma_gfx12_kernel<true, false><<<grid, 128, 0, stream>>>
                (a_ptr, b_ptr, c_ptr, size_m, size_k, size_n, k_per_split, c_stride_m);
        cuda_check(cudaPeekAtLastError());
        return true;
    }

    float* ws = (float*) DevCtx::instance().get_ws(device);
    if (!ws || (size_t) splits * size_m * size_n * sizeof(float) > (size_t) WORKSPACE_SIZE)
        return false;

    dim3 grid(n_blocks, splits);
    hgemm_skinny_wmma_gfx12_kernel<false, true><<<grid, 128, 0, stream>>>
        (a_ptr, b_ptr, ws, size_m, size_k, size_n, k_per_split, c_stride_m);
    const int red_blocks = CEIL_DIVIDE(size_m * size_n, HGEMM_NARROW_THREADS);
    if (output_fp32)
        hgemm_narrow_reduce_kernel<float><<<red_blocks, HGEMM_NARROW_THREADS, 0, stream>>>
            (ws, (float*) c_ptr, size_m, size_n, splits, c_stride_m);
    else
        hgemm_narrow_reduce_kernel<half><<<red_blocks, HGEMM_NARROW_THREADS, 0, stream>>>
            (ws, (half*) c_ptr, size_m, size_n, splits, c_stride_m);
    cuda_check(cudaPeekAtLastError());
    return true;
}

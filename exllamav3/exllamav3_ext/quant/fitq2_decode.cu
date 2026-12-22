#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <cstring>
#include "fitq2_decode.cuh"

namespace fitq2 {

__host__ __device__ inline uint32_t word(const uint8_t* src, int i)
{
    // An int16 view can start at a two-byte offset.
    uint32_t value;
    memcpy(&value, src + 4 * i, sizeof(value));
    return value;
}

__host__ __device__ inline int fine(const uint8_t* plane, int t, int lane, int bits)
{
    if (!bits) return 0;
    if (bits != 3)
    {
        const int bit = t * bits;
        return (plane[4 * (bit / 8) + lane] >> (bit % 8)) & ((1 << bits) - 1);
    }
    const uint8_t* u = plane + (t / 8) * 12 + lane;
    const int i = t % 8;
    if (i < 6) return (u[4 * (i / 2)] >> (3 * (i % 2))) & 7;
    if (i == 6) return (u[0] >> 6) | ((u[4] >> 4) & 4);
    return (u[4] >> 7) | ((u[8] >> 5) & 6);
}

__host__ __device__ inline uint8_t decode(const uint8_t* tile, int p, Fitq2CodeDesc c)
{
    constexpr uint32_t k0[] = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423};
    constexpr uint32_t k1[] = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37};
    const int t = p / c.V, lane = p % 4, group = (p % c.V) / 4;
    const int end = c.kS * (t + 1), w = (end - 1) / 32;
    const uint64_t prev = word(tile, w ? w - 1 : c.coarse_words() - 1);
    const uint64_t pair = (prev << 32) | word(tile, w);
    const uint32_t x = (pair >> (32 * (w + 1) - end)) & (0xffffffffu >> (32 - c.L));
    const uint8_t a = (x * k0[t % 4]) >> (8 * lane);
    const uint8_t b = (x * k1[t % 4]) >> (8 * lane);
    if (c.V == 16)
    {
        const int v = (a >> (2 * group)) & 3;
        return c.family == Family::v16_lin ? v : (v & 1) + (v >> 1);
    }
    if (c.family == Family::u4_v8) return (a >> (4 * group)) & 15;
    const uint8_t u = group ? b : a;
    int coarse = (u & 15) + (u >> 4);
    if (c.family == Family::q3 || c.family == Family::q4) coarse += b & 15;
    if (c.family == Family::q4) coarse += b >> 4;
    return c.sc * coarse + c.delta * fine(tile + 4 * c.coarse_words(), t, lane, c.fine_bits);
}

// The rest of the extension builds with device flush-to-zero. Recover a tiny
// product in units of 2^-149. Two binary32 significands fit exactly in a double.
__device__ inline double magnitude(uint32_t bits)
{
    return bits < 0x800000 ? double(bits) * 0x1p-149 : double(__uint_as_float(bits));
}

__device__ inline float multiply(float a, float b)
{
    const float result = __fmul_rn(a, b);
    const uint32_t ax = __float_as_uint(a) & 0x7fffffffu, bx = __float_as_uint(b) & 0x7fffffffu;
    if (ax == 0 || bx == 0 || (ax >= 0x800000 && bx >= 0x800000 && (__float_as_uint(result) & 0x7fffffff)))
        return result;
    const double product = magnitude(ax) * magnitude(bx);
    const uint32_t sign = (__float_as_uint(a) ^ __float_as_uint(b)) & 0x80000000u;
    const uint32_t bits = product < 0x1p-126 ? __double2uint_rn(product * 0x1p149)
                                            : __float_as_uint(__double2float_rn(product));
    return __uint_as_float(sign | bits);
}

__host__ __device__ inline float rotated(uint8_t q, float centre, float unit, float scale)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return multiply(multiply(__fsub_rn(float(q), centre), unit), scale);
#else
    volatile float centered = float(q) - centre;
    volatile float normalized = centered * unit;
    return normalized * scale;
#endif
}

struct Input
{
    const uint8_t* src;
    const float* fp32;
    const at::Half* fp16;
    int64_t n, k;
    Fitq2CodeDesc code;
    float unit;

    template<typename T>
    __host__ __device__ void write(T* out, int64_t tile, int p) const
    {
        const int64_t row = tile % (n / 16) * 16 + p / 16;
        const int64_t col = tile / (n / 16) * 16 + p % 16;
        const uint8_t q = code.family == Family::plain8 ? src[row * k + col]
            : decode(src + tile * (4 * code.words()), p, code);
        if constexpr (std::is_same_v<T, uint8_t>)
            out[tile * 256 + p] = q;
        else
            out[row * k + col] = T(rotated(q, code.centre, unit, fp32 ? fp32[row] : float(fp16[row])));
    }
};

template<typename T>
__global__ void kernel(Input input, T* out)
{
    input.write(out, blockIdx.x, threadIdx.x);
}

template<typename T>
void run(at::Tensor src, at::Tensor scales, at::Tensor out, int id, float unit)
{
    const auto c = lookup(id);
    TORCH_CHECK(src.is_cpu() || src.is_cuda(), "Expected CPU or CUDA/HIP input");
    TORCH_CHECK(src.is_contiguous() && src.numel() && out.is_contiguous() && src.device() == out.device(),
                "Expected nonempty contiguous FITQ tensors on one device");
    at::assert_no_overlap(src, out);
    const bool plain = c.family == Family::plain8;
    if (plain)
    {
        TORCH_CHECK(src.dim() == 2 && src.scalar_type() == at::kByte && src.size(0) % 16 == 0 && src.size(1) % 16 == 0,
                    "Expected plain8 uint8 [N, K] with 16-aligned dimensions");
    }
    else
    {
        TORCH_CHECK(src.dim() == 3 && (src.scalar_type() == at::kInt || src.scalar_type() == at::kUInt32 ||
                    src.scalar_type() == at::kShort) && src.size(2) * src.element_size() == c.words() * 4,
                    "Expected [K/16, N/16, W] int32/uint32 or [K/16, N/16, 2W] int16 FITQ streams");
    }
    const int64_t n = plain ? src.size(0) : src.size(1) * 16;
    const int64_t k = plain ? src.size(1) : src.size(0) * 16;
    const int64_t tiles = (n / 16) * (k / 16);
    TORCH_CHECK(tiles <= INT32_MAX, "Too many FITQ tiles");
    TORCH_CHECK(std::isfinite(unit) && unit >= 0, "Invalid FITQ unit");
    TORCH_CHECK(!plain || unit == 0, "plain8 does not accept unit_override");
    if (unit == 0) std::memcpy(&unit, &c.unit_bits, sizeof(unit));
    Input input{static_cast<const uint8_t*>(src.data_ptr()), nullptr, nullptr, n, k, c, unit};
    if constexpr (std::is_same_v<T, uint8_t>)
    {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({k / 16, n / 16, 256}), "Expected q_out [K/16, N/16, 256]");
    }
    else
    {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({n, k}), "Expected rotated output [N, K]");
        TORCH_CHECK(scales.device() == src.device() && scales.is_contiguous() && scales.dim() == 1 && scales.size(0) == n,
                    "Expected contiguous s_row [N] on input device");
        at::assert_no_overlap(scales, out);
        TORCH_CHECK(scales.scalar_type() == at::kFloat || scales.scalar_type() == at::kHalf,
                    "Expected FP32 or FP16 s_row");
        if (scales.scalar_type() == at::kFloat) input.fp32 = scales.data_ptr<float>();
        else input.fp16 = scales.data_ptr<at::Half>();
    }
    T* dst = out.data_ptr<T>();
    if (src.is_cuda())
    {
        const c10::cuda::CUDAGuard guard(src.device());
        kernel<<<tiles, 256, 0, at::cuda::getCurrentCUDAStream()>>>(input, dst);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    else
    {
        for (int64_t tile = 0; tile < tiles; ++tile)
            for (int p = 0; p < 256; ++p) input.write(dst, tile, p);
    }
}

} // namespace fitq2

void fitq2_decode_tiles(at::Tensor streams, at::Tensor q_out, int code_id)
{
    fitq2::run<uint8_t>(streams, {}, q_out, code_id, 0);
}

void fitq2_reconstruct_rotated(at::Tensor input, at::Tensor scales, at::Tensor out, int code_id, float unit_override)
{
    fitq2::run<float>(input, scales, out, code_id, unit_override);
}

void fitq2_reconstruct_rotated_fp16(at::Tensor input, at::Tensor scales, at::Tensor out, int code_id, float unit_override)
{
    fitq2::run<at::Half>(input, scales, out, code_id, unit_override);
}

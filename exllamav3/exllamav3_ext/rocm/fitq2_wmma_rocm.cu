#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/Functions.h>
#include <c10/cuda/CUDAGuard.h>
#include "fitq2_wmma_rocm.cuh"
#include "fitq2_lane_rocm.cuh"

namespace fitq2
{
namespace
{
using Codes = std::make_integer_sequence<int, 16>;

template <int I, int Tiles>
__global__ void decode_slice(const uint8_t* __restrict__ src, uint8_t* __restrict__ out, u32 tn, u32 tk, u32 start,
                             u32 width)
{
#if defined(__GFX12__)
    // Adjacent N tiles keep both streams linear. Issue all independent
    // loads before the stores, with no tail predicates in the hot path.
    const u32 id = blockIdx.x * 8 + threadIdx.x / 32;
    const u32 k = id / (width / Tiles), n = id % (width / Tiles) * Tiles;
    if (k >= tk)
        return;
    const TileReader<I> reader(src, tn, tk);
    const int lane = threadIdx.x & 31;
    v2i values[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; i++)
        values[i] = reader.read(start + n + i, k);
#pragma unroll
    for (int i = 0; i < Tiles; i++)
    {
        size_t tile = (size_t)k * width + n + i;
        ((v2i*)out)[tile * 32 + (lane & 15) * 2 + (lane >> 4)] = values[i];
    }
#endif
}

struct Input
{
    const void* x;
    const u32* signs;
    u32 rows, k;
    bool half;
#if defined(__GFX12__)
    __device__ int read(u32 row, u32 col, float (&v)[4]) const
    {
        const size_t idx = (size_t)row * k + col;
#pragma unroll
        for (int i = 0; i < 4; i++)
            v[i] = half ? __half2float(((const __half*)x)[idx + i]) : ((const float*)x)[idx + i];
        rotate<true>(v, signs, col);
        int mx = 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
            mx = max(mx, __float_as_int(v[i]) & 0x7fffffff);
        return mx;
    }
#endif
};

struct Planes
{
    int8_t* hi;
    uint8_t* lo;
    int8_t* q8;
    float *sx, *cb16, *cb8;
};

__global__ void quant_blocks(Input x, Planes out)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + threadIdx.x / 32, nb = x.k / 128, lane = threadIdx.x & 31;
    if (id >= x.rows * nb)
        return;
    float v[4];
    int mx = x.read(id / nb, id % nb * 128 + lane * 4, v);
    const float peak = __int_as_float(lred(mx, true));
    const float s = peak > 0 ? peak / 32512.f : 1.f;
    int sa = 0, s8 = 0;
    u32 ph = 0, pl = 0, p8 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        int q = max(-32512, min(32512, (int)rintf(v[i] / s)));
        const int e = (q + 128) >> 8;
        sa += q;
        s8 += e;
        ph |= u32(q >> 8 & 255) << (8 * i);
        pl |= u32(q & 255) << (8 * i);
        p8 |= u32(e & 255) << (8 * i);
    }
    const size_t pos = (size_t)id * 32 + lane;
    ((u32*)out.hi)[pos] = ph;
    ((u32*)out.lo)[pos] = pl;
    ((u32*)out.q8)[pos] = p8;
    sa = lred(sa, false);
    s8 = lred(s8, false);
    if (!lane)
    {
        out.sx[id] = s;
        out.cb16[id] = s * sa;
        out.cb8[id] = s * 256.f * s8;
    }
#endif
}

struct HighBlocks
{
    int8_t* data;
    const u32* index;
    u32 count;
};

#if defined(__GFX12__)
__device__ int reduce_group(int value, bool maximum, int* shared)
{
    value = lred(value, maximum);
    int lane = threadIdx.x % 32;
    if (!lane)
        shared[threadIdx.x / 32] = value;
    __syncthreads();
    value = lred(lane < 8 ? shared[lane] : 0, maximum);
    __syncthreads();
    return value;
}
#endif

__global__ void quant_rows(Input x, int8_t* tile, float* sx, float* cs, HighBlocks high, int high_limit)
{
#if defined(__GFX12__)
    __shared__ int partial[8];
    u32 row = blockIdx.x;
    if (row >= ((x.rows + 15) / 16) * 16)
        return;
    if (row >= x.rows)
    {
        for (u32 col = threadIdx.x * 16; col < x.k; col += blockDim.x * 16)
        {
            size_t pos = ((size_t)(row / 16) * x.k / 16 + col / 16) * 256 + row % 16 * 16;
            memset(tile + pos, 0, 16);
            if (high.count)
                memset(high.data + pos, 0, 16);
        }
        return;
    }
    // Two passes keep temporary storage independent of K. High blocks use
    // balanced base-128 digits and share the same scale as ordinary blocks.
    float scale = 0;
    int sum = 0;
    for (int pass = 0; pass < 2; pass++)
    {
        float required = 0;
        for (u32 col = threadIdx.x * 4; col < x.k; col += 1024)
        {
            float v[4];
            float peak = __int_as_float(x.read(row, col, v));
            bool extra = false;
            for (u32 j = 0; j < high.count; j++)
                extra |= high.index[j] == col / 128;
            int limit = extra ? high_limit : 127;
            if (!pass)
                required = fmaxf(required, peak / limit);
            else
            {
                size_t pos = ((size_t)(row / 16) * x.k / 16 + col / 16) * 256 + row % 16 * 16 + col % 16;
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    int q = max(-limit, min(limit, (int)rintf(v[i] / scale)));
                    int h = extra ? (q + 64) >> 7 : 0;
                    sum += q;
                    tile[pos + i] = q - h * 128;
                    if (high.count)
                        high.data[pos + i] = h;
                }
            }
        }
        if (!pass)
        {
            scale = __int_as_float(reduce_group(__float_as_int(required), true, partial));
            if (scale == 0)
                scale = 1;
        }
    }
    sum = reduce_group(sum, false, partial);
    if (!threadIdx.x)
    {
        sx[row] = scale;
        cs[row] = sum;
    }
#endif
}

// Pass a compact plan in kernel arguments. Each group derives its exact
// interval of 128x128 units without a descriptor upload or stream sync.
struct Grp
{
    const uint8_t* src;
    const float* scale;
    const u32* signs;
    void* out;
    float unit, centre;
    u32 code, blocks, first, groups, base;
    bool split, half;
};
struct Batch
{
    Grp matrices[16];
    Planes x;
    u32 rows, nb, groups;
    float* parts;
    int* counts;
};

#if defined(__GFX12__)
template <int I>
__device__ __forceinline__ void decode_block(const Grp& g, u32 nb, u32 block, u32 b, v2i (&weights)[8])
{
    const TileReader<I> reader(g.src, g.blocks * 8, nb * 8);
#pragma unroll
    for (int i = 0; i < 8; i++)
        weights[i] = reader.read(block * 8 + threadIdx.x / 32, b * 8 + i);
}

template <int P, int... Is>
__device__ __forceinline__ void multiply(const Batch& batch, const Grp& g, u32 block, u32 begin, u32 end,
                                         float (&f)[P][8])
{
    const u32 r = threadIdx.x & 15, h = threadIdx.x >> 4 & 1, nb = batch.nb;
    const auto x = batch.x;
    const int8_t* plane = g.split ? x.hi : x.q8;
    const float* correction = g.split ? x.cb16 : x.cb8;
    for (u32 b = begin; b < end; b++)
    {
        // Reuse a decoded block while retiring one row fragment at a time.
        v2i weights[8];
        if constexpr (sizeof...(Is) == 1)
            (decode_block<Is>(g, nb, block, b, weights), ...);
        else
            ((g.code == Is ? decode_block<Is>(g, nb, block, b, weights) : void()), ...);
#pragma unroll
        for (int p = 0; p < P; p++)
        {
            u32 row = mn(p * 16 + r, batch.rows - 1);
            size_t off = ((size_t)row * nb + b) * 128 + h * 8;
            v8i acc = {}, low = {};
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                v2i a = *(const v2i*)(plane + off + i * 16);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], true, a, acc, false);
            }
            if (g.split)
            {
#pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    v2i z = *(const v2i*)(x.lo + off + i * 16);
                    low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], false, z, low, false);
                }
                acc = acc * 256 + low;
            }
            u32 idx = mn(p * 16 + r, batch.rows - 1) * nb + b;
            float s = x.sx[idx] * (g.split ? 1.f : 256.f);
            float c = correction[idx] * g.centre;
#pragma unroll
            for (int j = 0; j < 8; j++)
                f[p][j] += float(acc[j]) * s - c;
        }
    }
}

// Release each partial before publishing its ticket. The last group
// merges contributors in group order, independent of arrival order.
__device__ __forceinline__ bool merge(const Batch& batch, u32 id, u32 group, u32 first, u32 last, float (*part)[128],
                                      int& ready)
{
    if (first == last)
        return true;
    const u32 M = batch.rows, lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    auto buffer = [&](u32 q, u32 m) { return (float4*)(batch.parts + ((size_t)(id + q) * M + m) * 128) + lane; };
    for (u32 m = wave; m < M; m += 8)
        *buffer(group, m) = ((float4*)part[m])[lane];
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (!threadIdx.x)
    {
        ready =
            __scoped_atomic_fetch_add(batch.counts + id, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == last - first;
        if (ready)
            batch.counts[id] = 0;
    }
    __syncthreads();
    if (!ready)
        return false;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    const u32 shards = M < 8 ? 8 / M : 1, shard = M < 8 ? wave / M : 0;
    if (shard < shards)
        for (u32 m = M < 8 ? wave % M : wave; m < M; m += 8)
        {
            float4 a = {};
            const u32 count = last - first + 1, end = first + count * (shard + 1) / shards;
            for (u32 q = first + count * shard / shards; q < end; q += 8)
            {
                float4 e[8];
#pragma unroll
                for (int j = 0; j < 8; j++)
                    e[j] = *buffer(mn(q + j, end - 1), m);
#pragma unroll
                for (int j = 0; j < 8; j++)
                    if (q + j < end)
                    {
                        a.x += e[j].x;
                        a.y += e[j].y;
                        a.z += e[j].z;
                        a.w += e[j].w;
                    }
            }
            ((float4*)part[shards == 1 ? m : M + m * shards + shard])[lane] = a;
        }
    __syncthreads();
    if (shards > 1 && wave < M)
    {
        float4 a = {};
        for (u32 j = 0; j < shards; j++)
        {
            auto e = ((float4*)part[M + wave * shards + j])[lane];
            a.x += e.x;
            a.y += e.y;
            a.z += e.z;
            a.w += e.w;
        }
        ((float4*)part[wave])[lane] = a;
    }
    __syncthreads();
    return true;
}
#endif

template <int P, int... Is>
__global__ __launch_bounds__(256) void fitq2_gemv_kernel(const Batch batch, std::integer_sequence<int, Is...>)
{
#if defined(__GFX12__)
    if (blockIdx.x >= batch.groups)
        return;
    __shared__ float part[P * 16][128];
    __shared__ int ready;
    int index = 0;
    while (blockIdx.x >= batch.matrices[index].first + batch.matrices[index].groups)
        ++index;
    const Grp g = batch.matrices[index];
    const u32 group = blockIdx.x - g.first, nb = batch.nb, units = nb * g.blocks;
    const u32 start = (u64)units * group / g.groups, stop = (u64)units * (group + 1) / g.groups;
    const u32 lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    for (u32 u = start; u < stop;)
    {
        const u32 block = u / nb, b0 = block * nb, end = mn(b0 + nb, stop);
        float f[P][8] = {};
        // Hoist the code switch out of the hot decode loop. Sharing the
        // multiply body across codes keeps wider verify buckets spill-free.
        if constexpr (P == 1)
            ((g.code == Is ? multiply<P, Is>(batch, g, block, u - b0, end - b0, f) : void()), ...);
        else
            multiply<P, Is...>(batch, g, block, u - b0, end - b0, f);
#pragma unroll
        for (int p = 0; p < P; p++)
        {
            u32 m = p * 16 + (lane & 15);
            if (m < batch.rows)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    part[m][wave * 16 + (lane >> 4) * 8 + j] = f[p][j];
        }
        __syncthreads();
        const u32 first = (((u64)b0 + 1) * g.groups - 1) / units, last = (((u64)b0 + nb) * g.groups - 1) / units;
        if (merge(batch, g.base + block, group, first, last, part, ready))
        {
            const u32 col = block * 128 + lane * 4;
            for (u32 m = wave; m < batch.rows; m += 8)
            {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    v[j] = part[m][lane * 4 + j] * (g.unit * g.scale[col + j]);
                rotate<false>(v, g.signs, col);
                store_output(g.out, g.half, (size_t)m * g.blocks * 128 + col, v);
            }
        }
        __syncthreads();
        u = end;
    }
#endif
}
// Full pipeline. nhi K-blocks (list hb) carry a second activation plane: acc = (sum_hi w*hi) << 7, then += sum_all
// w*lo.
__global__ __launch_bounds__(256) void fitq2_igemm_kernel(const uint8_t* w, const int8_t* x, const int8_t* xh,
                                                          const u32* hb, u32 nhi, const float* sx, const float* cs,
                                                          const float* sr, const u32* sgn, void* y, bool half,
                                                          u32 rows, u32 tn, u32 tk, float unit, float centre)
{
#if defined(__GFX12__)
    const u32 tm = (rows + 15) / 16;
    __shared__ float ep[4][16][128];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, r = lane & 15, h = lane >> 4;
    const u32 gm = (tm + 3) / 4, id = blockIdx.x * 4 + (wave >> 1), bn = id / gm, bm = id % gm;
    if (blockIdx.x * 4 >= gm * (tn / 8))
        return;
    const bool on = bn * 8 < tn;
    const u32 n0 = bn * 8 + (wave & 1) * 4, m0 = bm * 4, off = r * 16 + h * 8;
    const size_t ws = (size_t)tn * 256;
    const uint8_t* wp = on ? w + (size_t)n0 * 256 : w;
    v8i acc[4][4] = {};
    auto pass = [&](const int8_t* xp, u32 kn, auto kidx)
    {
        v2i a[4], b[4], a2[4], b2[4];
        auto ld = [&](u32 q, v2i(&aa)[4], v2i(&bb)[4])
        {
            const u32 kx = q < kn ? q : 0, kw = kidx(kx);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                aa[i] = *(const v2i*)(xp + ((size_t)mn(i, tm - 1 - m0) * tk + kw) * 256 + off);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                bb[i] = *(const v2i*)(wp + kw * ws + i * 256 + off);
        };
        ld(0, a, b);
        ld(1, a2, b2);
        for (u32 q = 0; q < kn; ++q)
        {
            v2i an[4], bn2[4];
            ld(q + 2, an, bn2);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] =
                        __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, b[j], true, a[i], acc[i][j], false);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                a[i] = a2[i];
                a2[i] = an[i];
                b[i] = b2[i];
                b2[i] = bn2[i];
            }
        }
    };
    if (on)
    {
        if (nhi)
        {
            pass(xh + (size_t)m0 * tk * 256, nhi * 8,
                 [&](u32 q) { return mn(hb[q >> 3], tk / 8 - 1) * 8 + (q & 7); });
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] *= 128;
        }
        pass(x + (size_t)m0 * tk * 256, tk, [&](u32 q) { return q; });
    }
    // The epilogue alone uses LDS to join two 64-column wave fragments.
    const u32 c0 = bn * 128 + lane * 4;
    const float* srp = on ? sr + bn * 128 + (wave & 1) * 64 + 8 * h : sr;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (on)
        {
            const u32 m = (m0 + i) * 16 + r;
            const float c = cs[mn(m, rows - 1)] * centre, s1 = sx[mn(m, rows - 1)] * unit;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float* d = &ep[wave >> 1][r][(wave & 1) * 64 + j * 16 + 8 * h];
                float o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    o[e] = (float(acc[i][j][e]) - c) * (s1 * srp[j * 16 + e]);
                ((float4*)d)[0] = make_float4(o[0], o[1], o[2], o[3]);
                ((float4*)d)[1] = make_float4(o[4], o[5], o[6], o[7]);
            }
        }
        __syncthreads();
        if (on)
#pragma unroll
            for (int q = 0; q < 8; ++q)
            {
                const int row = q * 2 + (wave & 1);
                float4 t = ((float4*)ep[wave >> 1][row])[lane];
                float v[4] = {t.x, t.y, t.z, t.w};
                rotate<false>(v, sgn, c0);
                u32 m = (m0 + i) * 16 + row;
                if (m < rows)
                    store_output(y, half, (size_t)m * tn * 16 + c0, v);
            }
        __syncthreads();
    }
#endif
}

struct Context
{
    const at::Device device;
    const c10::cuda::CUDAGuard guard;
    const cudaStream_t stream;
    explicit Context(const Tensor& t)
        : device(t.device()), guard(device), stream(at::cuda::getCurrentCUDAStream().stream())
    {
        auto props = at::cuda::getCurrentDeviceProperties();
        TORCH_CHECK(std::string(props->gcnArchName).find("gfx12") == 0, "FITQ2 WMMA requires gfx12");
    }
    void check(const Tensor& t, at::ScalarType dtype, at::IntArrayRef shape, int align = 1) const
    {
        TORCH_CHECK(t.device() == device && t.is_contiguous() && t.scalar_type() == dtype && t.sizes() == shape &&
                        (uintptr_t)t.data_ptr() % align == 0,
                    "Expected contiguous ", dtype, " ", shape, " on ", device, " aligned to ", align);
    }
    const u32* signs(const Tensor& t, int n) const
    {
        if (!t.numel())
            return nullptr;
        check(t, t.scalar_type() == at::kInt ? at::kInt : at::kUInt32, {n / 32});
        return (const u32*)t.data_ptr();
    }
    Input input(const Tensor& x, const Tensor& sg) const
    {
        TORCH_CHECK(x.dim() == 2 && x.numel() > 0 && x.numel() <= INT_MAX && x.size(1) % 128 == 0,
                    "Expected [M,K] with K divisible by 128");
        check(x, x.scalar_type() == at::kHalf ? at::kHalf : at::kFloat, x.sizes());
        return {x.data_ptr(), signs(sg, x.size(1)), (u32)x.size(0), (u32)x.size(1), x.scalar_type() == at::kHalf};
    }
    void output(const Tensor& y, int m, int n) const
    {
        check(y, y.scalar_type() == at::kHalf ? at::kHalf : at::kFloat, {m, n}, 4 * y.element_size());
    }
    HighBlocks high_blocks(OptionalTensor high, OptionalTensor hb, const Tensor& tile, int k) const
    {
        TORCH_CHECK(k <= 65536, "K exceeds int32 accumulation range");
        TORCH_CHECK(high.has_value() == hb.has_value(), "Expected both high plane and block indices");
        if (!high)
            return {};
        check(*high, at::kChar, tile.sizes(), 8);
        at::assert_no_overlap(*high, tile);
        check(*hb, hb->scalar_type() == at::kInt ? at::kInt : at::kUInt32, {hb->numel()});
        TORCH_CHECK(hb->numel() <= k / 128, "Too many high blocks");
        return {high->data_ptr<int8_t>(), (const u32*)hb->data_ptr(), (u32)hb->numel()};
    }
};

struct Weights
{
    const uint8_t* src;
    u32 tn, tk, index;
    Fitq2CodeDesc code;
    Weights(const Context& ctx, const Tensor& t, int marker) : src((const uint8_t*)t.data_ptr()), code(lookup(marker))
    {
        TORCH_CHECK(t.numel() > 0, "Empty FITQ2 weights");
        if (code.family == Family::plain8)
        {
            TORCH_CHECK(t.dim() == 2 && t.size(0) % 16 == 0 && t.size(1) % 16 == 0, "Expected plain8 [N,K]");
            ctx.check(t, at::kByte, t.sizes(), 8);
            tn = t.size(0) / 16;
            tk = t.size(1) / 16;
        }
        else
        {
            TORCH_CHECK(t.dim() == 3 && t.size(2) * t.element_size() == code.words() * 4,
                        "Invalid FITQ2 stream width");
            auto type = t.scalar_type();
            ctx.check(t, type == at::kShort || type == at::kInt ? type : at::kUInt32, t.sizes(), 4);
            tk = t.size(0);
            tn = t.size(1);
        }
        TORCH_CHECK((u64)tn * tk <= INT_MAX, "Too many FITQ2 tiles");
        index = 0;
        while (FITQ2_CODE_TABLE[index].code_id != marker)
            ++index;
    }
};

template <int... Is>
void launch_slice(const Context& ctx, Weights w, Tensor out, int offset, int width, std::integer_sequence<int, Is...>)
{
    auto launch = [&](auto tag)
    {
        if (width % 8 == 0)
        {
            int groups = fitq2_pad_grid((w.tk * (width / 8) + 7) / 8, 8);
            decode_slice<decltype(tag)::value, 8>
                <<<groups, 256, 0, ctx.stream>>>(w.src, out.data_ptr<uint8_t>(), w.tn, w.tk, offset, width);
        }
        else
        {
            int groups = fitq2_pad_grid((w.tk * width + 7) / 8, 8);
            decode_slice<decltype(tag)::value, 1>
                <<<groups, 256, 0, ctx.stream>>>(w.src, out.data_ptr<uint8_t>(), w.tn, w.tk, offset, width);
        }
    };
    ((w.index == Is ? launch(std::integral_constant<int, Is>{}) : void()), ...);
}

Planes planes(const Context& ctx, int m, int k, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16, Tensor cb8)
{
    TORCH_CHECK(m >= 1 && m <= 64 && k > 0 && k % 128 == 0, "Expected 1..64 decode rows and K divisible by 128");
    ctx.check(hi, at::kChar, {m, k}, 8);
    ctx.check(lo, at::kByte, {m, k}, 8);
    ctx.check(q8, at::kChar, {m, k}, 8);
    for (auto& t : {sx, cb16, cb8})
        ctx.check(t, at::kFloat, {m, k / 128});
    return {hi.data_ptr<int8_t>(), lo.data_ptr<uint8_t>(), q8.data_ptr<int8_t>(),
            sx.data_ptr<float>(),  cb16.data_ptr<float>(), cb8.data_ptr<float>()};
}
} // namespace

void fitq2_decode_u8_slice(Tensor src, Tensor out, int code_id, int n_offset)
{
    Context ctx(src);
    Weights w(ctx, src, code_id);
    TORCH_CHECK(out.dim() == 3 && out.size(1) > 0 && n_offset >= 0 && n_offset % 16 == 0 &&
                    n_offset / 16 + out.size(1) <= w.tn,
                "Invalid column slice");
    ctx.check(out, at::kByte, {w.tk, out.size(1), 256}, 8);
    at::assert_no_overlap(src, out);
    launch_slice(ctx, w, out, n_offset / 16, out.size(1), Codes{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_rot_quant_decode(Tensor x, Tensor signs, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16,
                            Tensor cb8)
{
    Context ctx(x);
    auto in = ctx.input(x, signs);
    auto out = planes(ctx, in.rows, in.k, hi, lo, q8, sx, cb16, cb8);
    at::assert_no_overlap(hi, q8);
    at::assert_no_overlap(sx, cb16);
    at::assert_no_overlap(sx, cb8);
    at::assert_no_overlap(cb16, cb8);
    quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, ctx.stream>>>(in, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_rot_quant_tile_i8(Tensor x, Tensor signs, Tensor tile, Tensor sx, Tensor cs, OptionalTensor high,
                             OptionalTensor hb)
{
    Context ctx(x);
    auto in = ctx.input(x, signs);
    ctx.check(tile, at::kChar, {(in.rows + 15) / 16, in.k / 16, 256}, 8);
    ctx.check(sx, at::kFloat, {in.rows});
    ctx.check(cs, at::kFloat, {in.rows});
    at::assert_no_overlap(sx, cs);
    auto blocks = ctx.high_blocks(high, hb, tile, in.k);
    // Bound the worst unsigned-weight dot, including the high pass before
    // low digits cancel. Reserve 64 counts for balanced rounding.
    int limit = 127;
    if (blocks.count)
    {
        int count = blocks.count * 128;
        limit = std::min(16319, (INT_MAX / 255 - 127 * (int(in.k) - count)) / count - 64);
        TORCH_CHECK(limit >= 127, "High plane exceeds int32 accumulation range");
    }
    quant_rows<<<fitq2_pad_grid((in.rows + 15) / 16 * 16, 8), 256, 0, ctx.stream>>>(
        in, tile.data_ptr<int8_t>(), sx.data_ptr<float>(), cs.data_ptr<float>(), blocks, limit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_igemm_tiled(Tensor w, Tensor x, Tensor sx, Tensor cs, Tensor scales, Tensor signs, Tensor y, float unit,
                       float centre, OptionalTensor high, OptionalTensor hb)
{
    Context ctx(w);
    TORCH_CHECK(y.dim() == 2 && y.numel() && y.size(1) % 128 == 0 && w.dim() == 3 && w.size(0) > 0 &&
                    w.size(0) % 8 == 0,
                "Invalid GEMM dimensions");
    TORCH_CHECK(std::isfinite(unit) && unit > 0 && std::isfinite(centre), "Invalid FitQ2 dequantization parameters");
    const int m = y.size(0), n = y.size(1), tk = w.size(0);
    ctx.check(w, at::kByte, {tk, n / 16, 256}, 8);
    ctx.check(x, at::kChar, {(m + 15) / 16, tk, 256}, 8);
    ctx.check(sx, at::kFloat, {m});
    ctx.check(cs, at::kFloat, {m});
    ctx.check(scales, at::kFloat, {n});
    ctx.output(y, m, n);
    auto blocks = ctx.high_blocks(high, hb, x, tk * 16);
    auto sg = ctx.signs(signs, n);
    int groups = ((m + 63) / 64 * (n / 128) + 3) / 4;
    fitq2_igemm_kernel<<<fitq2_pad_grid(groups, 8), 256, 0, ctx.stream>>>(
        w.data_ptr<uint8_t>(), x.data_ptr<int8_t>(), blocks.data, blocks.index, blocks.count, sx.data_ptr<float>(),
        cs.data_ptr<float>(), scales.data_ptr<float>(), sg, y.data_ptr(), y.scalar_type() == at::kHalf, m, n / 16, tk,
        unit, centre);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_gemv_wmma(const Tensors& src, const Tensors& scales, const Tensors& signs, const std::vector<int>& codes,
                     const std::vector<float>& units, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16,
                     Tensor cb8, const Tensors& y, const std::vector<bool>& split, OptionalTensor parts,
                     OptionalTensor counts)
{
    Context ctx(hi);
    size_t size = src.size();
    TORCH_CHECK(size && size <= 16 && scales.size() == size && signs.size() == size && codes.size() == size &&
                    units.size() == size && y.size() == size && split.size() == size,
                "Expected 1..16 matching FITQ2 matrix descriptors");
    Batch batch{};
    TORCH_CHECK(hi.dim() == 2, "Expected [M,K] high plane");
    const int m = hi.size(0), k = hi.size(1);
    batch.rows = m;
    batch.nb = k / 128;
    batch.x = planes(ctx, m, k, hi, lo, q8, sx, cb16, cb8);
    double cost[16], total = 0;
    for (size_t j = 0; j < size; j++)
    {
        Weights w(ctx, src[j], codes[j]);
        TORCH_CHECK(w.tn % 8 == 0 && w.tk == k / 16, "Expected N divisible by 128 and shared K");
        const int n = w.tn * 16;
        ctx.check(scales[j], at::kFloat, {n});
        ctx.output(y[j], m, n);
        auto& g = batch.matrices[j];
        g.src = w.src;
        g.scale = scales[j].data_ptr<float>();
        g.signs = ctx.signs(signs[j], n);
        g.out = y[j].data_ptr();
        TORCH_CHECK(std::isfinite(units[j]) && units[j] > 0 && (w.index != 15 || units[j] == 1),
                    "Invalid FitQ2 unit");
        g.unit = units[j];
        g.centre = w.code.centre;
        g.code = w.index;
        g.blocks = n / 128;
        g.split = split[j];
        g.half = y[j].scalar_type() == at::kHalf;
        // Very low rates are limited by decoder work rather than bytes.
        cost[j] = double(g.blocks) * batch.nb * (w.index == 15 ? 64 : std::max(w.code.words(), 14));
        total += cost[j];
    }
    // 256 groups fill all wave slots. Long K benefits from an extra
    // 128 groups. Small expert lists spend more time merging
    // than reading weights beyond 128 groups (8192 units of 256 bytes).
    const int target = k >= 16384 ? 384 : (total <= 8192 ? 128 : 256);
    u32 slots = 0;
    for (size_t j = 0; j < size; j++)
    {
        auto& g = batch.matrices[j];
        double want = target * cost[j] / total;
        u32 ng = std::max(1L, std::lround(want));
        // Snap to whole blocks when the imbalance stays below 30%.
        if (ng >= g.blocks)
        {
            u32 snapped = std::lround(double(ng) / g.blocks) * g.blocks;
            if (std::abs(snapped / want - 1) < 0.3)
                ng = snapped;
        }
        else if (want * 2 >= g.blocks)
        {
            for (u32 d = 0; d <= ng * 3 / 10; d++)
            {
                if (g.blocks % (ng + d) == 0)
                {
                    ng += d;
                    break;
                }
                if (g.blocks % (ng - d) == 0)
                {
                    ng -= d;
                    break;
                }
            }
        }
        g.groups = std::min(ng, g.blocks * batch.nb);
        g.first = batch.groups;
        batch.groups += g.groups;
        g.base = slots;
        slots += g.blocks + g.groups;
    }
    int64_t elements = (int64_t)slots * m * 128;
    if (!parts)
        parts = at::empty({elements}, sx.options());
    if (!counts)
        counts = at::zeros({slots}, sx.options().dtype(at::kInt));
    TORCH_CHECK(parts->numel() >= elements && counts->numel() >= slots, "Insufficient FITQ2 merge workspace");
    ctx.check(*parts, at::kFloat, parts->sizes(), 16);
    ctx.check(*counts, at::kInt, counts->sizes());
    batch.parts = parts->data_ptr<float>();
    batch.counts = counts->data_ptr<int>();
    auto launch = [&](auto bucket)
    {
        fitq2_gemv_kernel<decltype(bucket)::value>
            <<<fitq2_pad_grid(batch.groups, 8), 256, 0, ctx.stream>>>(batch, Codes{});
    };
    if (m <= 16)
        launch(std::integral_constant<int, 1>{});
    else if (m <= 32)
        launch(std::integral_constant<int, 2>{});
    else if (m <= 48)
        launch(std::integral_constant<int, 3>{});
    else
        launch(std::integral_constant<int, 4>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace fitq2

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
    const int target = k >= 16384 ? 384 : (total <= 2048 ? 128 : 256);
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

// ---------------------------------------------------------------------------
// Stage D: Device-routed MoE decode and zero-sync grouped MoE prefill kernels
// ---------------------------------------------------------------------------
namespace
{
struct alignas(8) Fitq2ExpertDesc
{
    const uint8_t* src;
    const float* scale;
    const u32* signs;
    float unit;
    float centre;
    u32 code;
    u32 split;
};

struct TileTask
{
    u32 expert;
    u32 row_start;
    u32 row_count;
};

struct VerifyTask
{
    u32 expert;
    u32 row_start;
    u32 row_count;
    u32 is_shared;
};

#if defined(__GFX12__)
template <int I>
__device__ __forceinline__ void decode_expert_block(const uint8_t* src, u32 n_blocks, u32 nb, u32 block, u32 b,
                                                    v2i (&weights)[8])
{
    const TileReader<I> reader(src, n_blocks * 8, nb * 8);
#pragma unroll
    for (int i = 0; i < 8; i++)
        weights[i] = reader.read(block * 8 + threadIdx.x / 32, b * 8 + i);
}

template <int... Is>
__device__ __forceinline__ void decode_expert_any(const Fitq2ExpertDesc& d, u32 n_blocks, u32 nb, u32 block, u32 b,
                                                  v2i (&weights)[8], std::integer_sequence<int, Is...>)
{
    ((d.code == Is ? decode_expert_block<Is>(d.src, n_blocks, nb, block, b, weights) : void()), ...);
}

__device__ __forceinline__ float eval_gated_act(float g, float u, int act_type, float limit, bool gated)
{
    float a;
    if (act_type == 0) // silu
    {
        a = g / (1.f + expf(-g));
    }
    else if (act_type == 1) // gelu (tanh)
    {
        constexpr float k0 = 0.7978845608028654f;
        constexpr float k1 = 0.044715f;
        a = 0.5f * g * (1.f + tanhf(k0 * (g + k1 * g * g * g)));
    }
    else // relu2
    {
        float r = g > 0.f ? g : 0.f;
        a = gated ? (r * r) : (r * r);
    }
    if (limit > 0.f)
    {
        if (a > limit) a = limit;
        if (gated)
        {
            if (u > limit) u = limit;
            else if (u < -limit) u = -limit;
        }
    }
    return gated ? (a * u) : a;
}
#endif

// Dual-rotation input quant + optional shared-expert sigmoid gate in a single launch.
__global__ void fitq2_moe_quant_dual_kernel(Input in, const u32* __restrict__ sh_signs,
                                            const __half* __restrict__ sh_gate_w, Planes out,
                                            float* __restrict__ sh_scale)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const u32 lane = threadIdx.x & 31;
    const u32 nb = in.k / 128;
    const u32 total_r = in.rows * nb;
    if (id < 2 * total_r)
    {
        const bool is_sh = id >= total_r;
        const u32 lid = is_sh ? (id - total_r) : id;
        const u32 row = lid / nb;
        const u32 b = lid % nb;
        const u32 col = b * 128 + lane * 4;
        const size_t base = (size_t)row * in.k + col;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            v[i] = in.half ? __half2float(((const __half*)in.x)[base + i]) : ((const float*)in.x)[base + i];
        rotate<true>(v, is_sh ? sh_signs : in.signs, col);
        int mx = 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
            mx = max(mx, __float_as_int(v[i]) & 0x7fffffff);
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
    }
    else if (id < 2 * total_r + in.rows)
    {
        const u32 b = id - 2 * total_r;
        if (sh_gate_w)
        {
            float sum = 0.f;
            const size_t base = (size_t)b * in.k;
            for (u32 i = lane; i < in.k; i += 32)
            {
                float xv = in.half ? __half2float(((const __half*)in.x)[base + i])
                                   : ((const float*)in.x)[base + i];
                sum += xv * __half2float(sh_gate_w[i]);
            }
            for (int st = 1; st < 32; st *= 2)
                sum += xrow(sum, st);
            if (!lane)
                sh_scale[b] = 1.f / (1.f + expf(-sum));
        }
        else if (!lane)
        {
            sh_scale[b] = 1.f;
        }
    }
#endif
}

// Single-row-per-slot device-routed MoE WMMA kernel (decode B=1..16, optional fused shared expert).
// When DualProj=true: projects both gate (first half of out_blocks) and up (second half) from x[row].
// When DualProj=false: projects down from row [slot] and weights output by routing_weights or sh_scale.
template <bool DualProj, bool OutHalf>
__global__ __launch_bounds__(256) void fitq2_moe_decode_wmma_kernel(
    const Fitq2ExpertDesc* __restrict__ primary_descs, const Fitq2ExpertDesc* __restrict__ second_descs,
    const Fitq2ExpertDesc* __restrict__ sh_primary, const Fitq2ExpertDesc* __restrict__ sh_second,
    const int64_t* __restrict__ sel_experts, const void* __restrict__ rw_ptr, bool rw_half,
    const float* __restrict__ sh_scale, Planes x, void* __restrict__ out_a, void* __restrict__ out_b,
    float* __restrict__ parts, int* __restrict__ counts, u32 slots, u32 bsz_in, u32 top_k, u32 slots_per_tok,
    u32 n_blocks, u32 nb, u32 split_k)
{
#if defined(__GFX12__)
    const u32 total_out = (DualProj ? 2u : 1u) * slots * n_blocks;
    const u32 total_groups = total_out * split_k;
    if (blockIdx.x >= total_groups)
        return;

    const u32 out_id = blockIdx.x / split_k;
    const u32 k_slice = blockIdx.x % split_k;
    const bool is_second = DualProj && (out_id >= slots * n_blocks);
    const u32 local_id = is_second ? (out_id - slots * n_blocks) : out_id;
    const u32 slot = local_id / n_blocks;
    const u32 block = local_id % n_blocks;
    const u32 b_idx = slot / slots_per_tok;
    const u32 k_idx = slot % slots_per_tok;
    const bool is_sh = (sh_primary != nullptr) && (k_idx == top_k);
    const u32 routed_slot = b_idx * top_k + k_idx;
    const u32 row = OutHalf ? (is_sh ? (bsz_in + b_idx) : b_idx) : slot;

    const Fitq2ExpertDesc d = is_sh ? (is_second ? sh_second[0] : sh_primary[0])
                                    : (is_second ? second_descs : primary_descs)[(u32)sel_experts[routed_slot]];

    const u32 b_begin = nb * k_slice / split_k;
    const u32 b_end = nb * (k_slice + 1) / split_k;
    const u32 lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const u32 r = lane & 15, h = lane >> 4;
    const int8_t* plane = d.split ? x.hi : x.q8;
    const float* correction = d.split ? x.cb16 : x.cb8;

    float f[8] = {};
    for (u32 b = b_begin; b < b_end; b++)
    {
        v2i weights[8];
        decode_expert_any(d, n_blocks, nb, block, b, weights, Codes{});
        size_t off = ((size_t)row * nb + b) * 128 + h * 8;
        v8i acc = {}, low = {};
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            v2i a = *(const v2i*)(plane + off + i * 16);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], true, a, acc, false);
        }
        if (d.split)
        {
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                v2i z = *(const v2i*)(x.lo + off + i * 16);
                low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], false, z, low, false);
            }
            acc = acc * 256 + low;
        }
        u32 idx = row * nb + b;
        float s = x.sx[idx] * (d.split ? 1.f : 256.f);
        float c = correction[idx] * d.centre;
#pragma unroll
        for (int j = 0; j < 8; j++)
            f[j] += float(acc[j]) * s - c;
    }

    __shared__ float part[128];
    __shared__ int ready;
    if (r == 0)
    {
#pragma unroll
        for (int j = 0; j < 8; j++)
            part[wave * 16 + h * 8 + j] = f[j];
    }
    __syncthreads();

    if (split_k > 1)
    {
        if (wave == 0)
            ((float4*)(parts + ((size_t)out_id * split_k + k_slice) * 128))[lane] = ((const float4*)part)[lane];
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (!threadIdx.x)
        {
            ready = __scoped_atomic_fetch_add(counts + out_id, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) ==
                    (int)(split_k - 1);
            if (ready)
                counts[out_id] = 0;
        }
        __syncthreads();
        if (!ready)
            return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        if (wave == 0)
        {
            float4 sum = {};
            for (u32 q = 0; q < split_k; q++)
            {
                float4 e = ((const float4*)(parts + ((size_t)out_id * split_k + q) * 128))[lane];
                sum.x += e.x;
                sum.y += e.y;
                sum.z += e.z;
                sum.w += e.w;
            }
            ((float4*)part)[lane] = sum;
        }
        __syncthreads();
    }

    if (wave == 0)
    {
        const u32 col = block * 128 + lane * 4;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            v[j] = part[lane * 4 + j] * (d.unit * d.scale[col + j]);
        rotate<false>(v, d.signs, col);
        if constexpr (!DualProj)
        {
            if (is_sh)
            {
                float rw = sh_scale[b_idx];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    v[j] *= rw;
            }
            else if (rw_ptr)
            {
                float rw = rw_half ? __half2float(((const __half*)rw_ptr)[routed_slot])
                                   : ((const float*)rw_ptr)[routed_slot];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    v[j] *= rw;
            }
        }
        void* dst = is_second ? out_b : out_a;
        store_output(dst, OutHalf, (size_t)slot * n_blocks * 128 + col, v);
    }
#endif
}

// Fused gated activation + input Sylvester Hadamard rotation + decode-plane quantization.
// If sh_by_tail=true: rows >= sh_threshold use sh_signs (for grouped verify where shared sits at the tail).
// Otherwise: rows with (row % slots_per_tok == top_k) use sh_signs.
__global__ void fitq2_act_rot_quant_kernel(const __half* __restrict__ g_buf, const __half* __restrict__ u_buf,
                                           const u32* __restrict__ signs, const u32* __restrict__ sh_signs,
                                           bool has_sh, u32 slots_per_tok, u32 top_k, Planes out, u32 rows,
                                           u32 interm, int act_type, float act_limit, bool gated,
                                           bool sh_by_tail = false, u32 sh_threshold = 0)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const u32 nb = interm / 128;
    const u32 lane = threadIdx.x & 31;
    if (id >= rows * nb)
        return;
    const u32 row = id / nb;
    const u32 col = (id % nb) * 128 + lane * 4;
    const size_t base = (size_t)row * interm + col;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        float uv = __half2float(u_buf[base + i]);
        float gv = gated ? __half2float(g_buf[base + i]) : uv;
        v[i] = eval_gated_act(gv, uv, act_type, act_limit, gated);
    }
    const bool use_sh = has_sh && (sh_by_tail ? (row >= sh_threshold) : (row % slots_per_tok == top_k));
    const u32* sgn = use_sh ? sh_signs : signs;
    rotate<true>(v, sgn, col);
    int mx = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        mx = max(mx, __float_as_int(v[i]) & 0x7fffffff);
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

// Deterministic zero-atomic reduction over top_k routed slots for decode [B, top_k, H] -> [B, H].
__global__ void fitq2_moe_reduce_decode_kernel(const float* __restrict__ out_slots, float* __restrict__ out, u32 bsz,
                                               u32 top_k, u32 h_out)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const u32 nb = h_out / 128;
    const u32 lane = threadIdx.x & 31;
    if (id >= bsz * nb)
        return;
    const u32 b = id / nb;
    const u32 col4 = (id % nb) * 32 + lane;
    const u32 stride4 = h_out / 4;
    float4 acc = {};
    for (u32 k = 0; k < top_k; k++)
    {
        float4 e = ((const float4*)out_slots)[(size_t)(b * top_k + k) * stride4 + col4];
        acc.x += e.x;
        acc.y += e.y;
        acc.z += e.z;
        acc.w += e.w;
    }
    ((float4*)out)[(size_t)b * stride4 + col4] = acc;
#endif
}

// Build 64-row expert tiles on GPU (zero host sync).
__global__ void fitq2_moe_plan_tiles_kernel(const int64_t* __restrict__ offsets, TileTask* __restrict__ tasks,
                                            u32* __restrict__ num_tiles, u32 num_experts)
{
    if (threadIdx.x != 0)
        return;
    u32 count = 0;
    for (u32 e = 0; e < num_experts; e++)
    {
        u32 s = (u32)offsets[e], end = (u32)offsets[e + 1];
        for (u32 pos = s; pos < end; pos += 64)
        {
            u32 rc = (end - pos < 64) ? (end - pos) : 64;
            tasks[count++] = {e, pos, rc};
        }
    }
    *num_tiles = count;
}

// Grouped 64-row-tile MoE WMMA kernel for prefill/batched inference.
// IndirectIn=true: gate+up (optional dual projection), gathers pre-quantized input rows via token_sorted.
// IndirectIn=false: down projection on contiguous rows [r0..r0+rc), weights output by weight_sorted.
template <bool DualProj, bool IndirectIn, bool OutHalf, bool AllowSplit>
__global__ __launch_bounds__(256) void fitq2_moe_grouped_wmma_kernel(
    const TileTask* __restrict__ tasks, const u32* __restrict__ num_tiles_ptr,
    const Fitq2ExpertDesc* __restrict__ primary_descs, const Fitq2ExpertDesc* __restrict__ second_descs,
    const int64_t* __restrict__ token_sorted, const void* __restrict__ weight_sorted, bool weight_half, Planes x,
    void* __restrict__ out_a, void* __restrict__ out_b, u32 n_blocks, u32 nb)
{
#if defined(__GFX12__)
    const u32 num_tiles = *num_tiles_ptr;
    const u32 total_per_proj = num_tiles * n_blocks;
    const u32 total_groups = (DualProj ? 2u : 1u) * total_per_proj;
    if (blockIdx.x >= total_groups)
        return;

    const bool is_second = DualProj && (blockIdx.x >= total_per_proj);
    const u32 local_id = is_second ? (blockIdx.x - total_per_proj) : blockIdx.x;
    const u32 tile_id = local_id / n_blocks;
    const u32 block = local_id % n_blocks;
    const TileTask task = tasks[tile_id];
    const u32 rc = task.row_count;
    const u32 r0 = task.row_start;
    const Fitq2ExpertDesc d = (is_second ? second_descs : primary_descs)[task.expert];

    __shared__ u32 sm_tok[64];
    if constexpr (IndirectIn)
    {
        if (threadIdx.x < rc)
            sm_tok[threadIdx.x] = (u32)token_sorted[r0 + threadIdx.x];
        __syncthreads();
    }

    const u32 lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const u32 r = lane & 15, h = lane >> 4;
    const bool use_split = AllowSplit && (d.split != 0);
    const int8_t* plane = use_split ? x.hi : x.q8;
    const float* correction = use_split ? x.cb16 : x.cb8;
    const u32 np = (rc + 15) / 16;

    float f[4][8] = {};
    for (u32 b = 0; b < nb; b++)
    {
        v2i weights[8];
        decode_expert_any(d, n_blocks, nb, block, b, weights, Codes{});
#pragma unroll
        for (int p = 0; p < 4; p++)
        {
            if ((u32)p >= np)
                break;
            u32 local_m = mn((u32)p * 16 + r, rc - 1);
            u32 row = IndirectIn ? sm_tok[local_m] : (r0 + local_m);
            size_t off = ((size_t)row * nb + b) * 128 + h * 8;
            v8i acc = {};
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                v2i a = *(const v2i*)(plane + off + i * 16);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], true, a, acc, false);
            }
            if constexpr (AllowSplit)
            {
                if (use_split)
                {
                    v8i low = {};
#pragma unroll
                    for (int i = 0; i < 8; i++)
                    {
                        v2i z = *(const v2i*)(x.lo + off + i * 16);
                        low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], false, z, low, false);
                    }
                    acc = acc * 256 + low;
                }
            }
            u32 idx = row * nb + b;
            float s = x.sx[idx] * (use_split ? 1.f : 256.f);
            float c = correction[idx] * d.centre;
#pragma unroll
            for (int j = 0; j < 8; j++)
                f[p][j] += float(acc[j]) * s - c;
        }
    }

    __shared__ float part[64][128];
#pragma unroll
    for (int p = 0; p < 4; p++)
    {
        u32 m = (u32)p * 16 + r;
        if (m < rc)
        {
#pragma unroll
            for (int j = 0; j < 8; j++)
                part[m][wave * 16 + h * 8 + j] = f[p][j];
        }
    }
    __syncthreads();

    const u32 col = block * 128 + lane * 4;
    void* dst = is_second ? out_b : out_a;
    for (u32 m = wave; m < rc; m += 8)
    {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            v[j] = part[m][lane * 4 + j] * (d.unit * d.scale[col + j]);
        rotate<false>(v, d.signs, col);
        if constexpr (!IndirectIn)
        {
            float rw = weight_half ? __half2float(((const __half*)weight_sorted)[r0 + m])
                                   : ((const float*)weight_sorted)[r0 + m];
#pragma unroll
            for (int j = 0; j < 4; j++)
                v[j] *= rw;
        }
        store_output(dst, OutHalf, (size_t)(r0 + m) * n_blocks * 128 + col, v);
    }
#endif
}

// Deterministic zero-atomic gather-reduce for prefill: out[t, c] = sum_k out_slots[inv_order[t*top_k + k], c].
__global__ void fitq2_moe_scatter_reduce_kernel(const float* __restrict__ out_slots,
                                                const int64_t* __restrict__ inv_order, float* __restrict__ out,
                                                u32 num_tokens, u32 top_k, u32 valid_slots, u32 h_out)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const u32 nb = h_out / 128;
    const u32 lane = threadIdx.x & 31;
    if (id >= num_tokens * nb)
        return;
    const u32 t = id / nb;
    const u32 col4 = (id % nb) * 32 + lane;
    const u32 stride4 = h_out / 4;
    float4 acc = {};
    for (u32 k = 0; k < top_k; k++)
    {
        u32 slot = (u32)inv_order[(size_t)t * top_k + k];
        if (slot < valid_slots)
        {
            float4 e = ((const float4*)out_slots)[(size_t)slot * stride4 + col4];
            acc.x += e.x;
            acc.y += e.y;
            acc.z += e.z;
            acc.w += e.w;
        }
    }
    ((float4*)out)[(size_t)t * stride4 + col4] = acc;
#endif
}

// Single-workgroup GPU expert grouper for multi-token verify & batched decode (bsz 2..16, E <= 512).
// Groups repeated expert picks across tokens so each active expert (and optional shared expert) is read once.
__global__ void fitq2_moe_group_small_kernel(const int64_t* __restrict__ sel_experts,
                                             const void* __restrict__ rw_ptr, bool rw_half,
                                             const float* __restrict__ sh_scale, VerifyTask* __restrict__ tasks,
                                             u32* __restrict__ num_tasks, u32* __restrict__ tok_sorted,
                                             float* __restrict__ w_sorted, u32* __restrict__ inv_order, u32 bsz,
                                             u32 top_k, u32 num_experts, bool has_sh)
{
#if defined(__GFX12__)
    __shared__ u32 counts[513];
    __shared__ u32 offsets[514];
    __shared__ u32 cursor[513];
    const u32 tid = threadIdx.x;
    const u32 total_e = num_experts + (has_sh ? 1u : 0u);
    for (u32 i = tid; i < total_e; i += blockDim.x)
        counts[i] = 0;
    __syncthreads();

    const u32 routed_n = bsz * top_k;
    for (u32 i = tid; i < routed_n; i += blockDim.x)
        atomicAdd(&counts[(u32)sel_experts[i]], 1u);
    if (has_sh && tid == 0)
        counts[num_experts] = bsz;
    __syncthreads();

    // Parallel wave-ballot + 8-warp prefix scan over total_e <= 513 entries (replaces serial thread-0 loop).
    __shared__ u32 w_cnt[16];
    __shared__ u32 w_act[16];
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5;
    u32 c0 = (tid < total_e) ? counts[tid] : 0u;
    u32 c1 = (tid + 256u < total_e) ? counts[tid + 256u] : 0u;
    u32 a0 = c0 ? 1u : 0u;
    u32 a1 = c1 ? 1u : 0u;
    auto warp_scan = [](u32 v, u32 lane_id) {
        for (int st = 1; st < 32; st <<= 1)
        {
            u32 n = __shfl_up_sync(0xffffffffu, v, st);
            if (lane_id >= (u32)st)
                v += n;
        }
        return v;
    };
    u32 sc0 = warp_scan(c0, lane), sa0 = warp_scan(a0, lane);
    u32 sc1 = warp_scan(c1, lane), sa1 = warp_scan(a1, lane);
    if (lane == 31u)
    {
        w_cnt[warp] = sc0;
        w_act[warp] = sa0;
        w_cnt[8u + warp] = sc1;
        w_act[8u + warp] = sa1;
    }
    __syncthreads();
    if (tid == 0)
    {
        u32 sum_c = 0u, sum_a = 0u;
        for (int w = 0; w < 16; w++)
        {
            u32 tc = w_cnt[w], ta = w_act[w];
            w_cnt[w] = sum_c;
            w_act[w] = sum_a;
            sum_c += tc;
            sum_a += ta;
        }
        // Tail element e == 512 (only possible when num_experts == 512 && has_sh)
        if (total_e == 513u)
        {
            u32 c_last = counts[512];
            offsets[512] = sum_c;
            cursor[512] = sum_c;
            if (c_last > 0u)
            {
                tasks[sum_a++] = {512u, sum_c, c_last, 1u};
                sum_c += c_last;
            }
        }
        offsets[total_e] = sum_c;
        *num_tasks = sum_a;
    }
    __syncthreads();
    if (tid < total_e)
    {
        u32 off0 = w_cnt[warp] + sc0 - c0;
        offsets[tid] = off0;
        cursor[tid] = off0;
        if (c0 > 0u)
        {
            u32 t_idx = w_act[warp] + sa0 - 1u;
            tasks[t_idx] = {tid, off0, c0, (has_sh && tid == num_experts) ? 1u : 0u};
        }
    }
    if (tid + 256u < total_e && tid + 256u < 512u)
    {
        u32 e1 = tid + 256u;
        u32 off1 = w_cnt[8u + warp] + sc1 - c1;
        offsets[e1] = off1;
        cursor[e1] = off1;
        if (c1 > 0u)
        {
            u32 t_idx = w_act[8u + warp] + sa1 - 1u;
            tasks[t_idx] = {e1, off1, c1, (has_sh && e1 == num_experts) ? 1u : 0u};
        }
    }
    __syncthreads();

    const u32 slots_per_tok = top_k + (has_sh ? 1u : 0u);
    for (u32 i = tid; i < routed_n; i += blockDim.x)
    {
        u32 b = i / top_k;
        u32 k = i % top_k;
        u32 e = (u32)sel_experts[i];
        u32 dst = atomicAdd(&cursor[e], 1u);
        tok_sorted[dst] = b;
        w_sorted[dst] = rw_half ? __half2float(((const __half*)rw_ptr)[i]) : ((const float*)rw_ptr)[i];
        inv_order[b * slots_per_tok + k] = dst;
    }
    if (has_sh && tid < bsz)
    {
        u32 dst = offsets[num_experts] + tid;
        tok_sorted[dst] = bsz + tid; // shared-rotated input plane row
        w_sorted[dst] = sh_scale[tid];
        inv_order[tid * slots_per_tok + top_k] = dst;
    }
#endif
}

#if defined(__GFX12__)
template <int CodeI, bool UseSplit, bool IndirectIn>
__device__ __forceinline__ void verify_wmma_loop(const Fitq2ExpertDesc& d, const Planes& x, u32 n_blocks, u32 nb,
                                                 u32 block, u32 row, u32 h, float (&f)[8])
{
    const TileReader<CodeI> reader(d.src, n_blocks * 8, nb * 8);
    const u32 wave = threadIdx.x >> 5;
    const int8_t* plane = UseSplit ? x.hi : x.q8;
    const float* correction = UseSplit ? x.cb16 : x.cb8;
    const float s_mult = UseSplit ? 1.f : 256.f;
    for (u32 b = 0; b < nb; b++)
    {
        v2i weights[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            weights[i] = reader.read(block * 8 + wave, b * 8 + i);
        size_t off = ((size_t)row * nb + b) * 128 + h * 8;
        v8i acc = {};
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            v2i a = *(const v2i*)(plane + off + i * 16);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], true, a, acc, false);
        }
        if constexpr (UseSplit)
        {
            v8i low = {};
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                v2i z = *(const v2i*)(x.lo + off + i * 16);
                low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], false, z, low, false);
            }
            acc = acc * 256 + low;
        }
        u32 idx = row * nb + b;
        float s = x.sx[idx] * s_mult;
        float c = correction[idx] * d.centre;
#pragma unroll
        for (int j = 0; j < 8; j++)
            f[j] += float(acc[j]) * s - c;
    }
}
#endif

// Single-tile (<=16 rows) expert-grouped WMMA kernel for DFlash2 verify & batched decode (2..16 tokens).
// Decodes each active expert once into Wave32 registers and multiplies all matching tokens in one WMMA pass.
template <bool DualProj, bool IndirectIn, bool OutHalf, bool AllowSplit>
__global__ __launch_bounds__(256) void fitq2_moe_verify_wmma_kernel(
    const VerifyTask* __restrict__ tasks, const u32* __restrict__ num_tasks_ptr,
    const Fitq2ExpertDesc* __restrict__ primary_descs, const Fitq2ExpertDesc* __restrict__ second_descs,
    const Fitq2ExpertDesc* __restrict__ sh_primary, const Fitq2ExpertDesc* __restrict__ sh_second,
    const u32* __restrict__ tok_sorted, const float* __restrict__ w_sorted, Planes x, void* __restrict__ out_a,
    void* __restrict__ out_b, u32 n_blocks, u32 nb)
{
#if defined(__GFX12__)
    const u32 num_tasks = *num_tasks_ptr;
    const u32 total_per_proj = num_tasks * n_blocks;
    const u32 total_groups = (DualProj ? 2u : 1u) * total_per_proj;
    if (blockIdx.x >= total_groups)
        return;

    const bool is_second = DualProj && (blockIdx.x >= total_per_proj);
    const u32 local_id = is_second ? (blockIdx.x - total_per_proj) : blockIdx.x;
    const u32 tile_id = local_id / n_blocks;
    const u32 block = local_id % n_blocks;
    const VerifyTask task = tasks[tile_id];
    const u32 rc = task.row_count;
    const u32 r0 = task.row_start;
    const Fitq2ExpertDesc d = task.is_shared
                                  ? (is_second ? sh_second[0] : sh_primary[0])
                                  : (is_second ? second_descs : primary_descs)[task.expert];

    __shared__ u32 sm_tok[16];
    if constexpr (IndirectIn)
    {
        if (threadIdx.x < rc)
            sm_tok[threadIdx.x] = tok_sorted[r0 + threadIdx.x];
        __syncthreads();
    }

    const u32 lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const u32 r = lane & 15, h = lane >> 4;
    const bool use_split = AllowSplit && (d.split != 0);
    const u32 local_m = mn(r, rc - 1);
    const u32 row = IndirectIn ? sm_tok[local_m] : (r0 + local_m);

    float f[8] = {};
    if (!use_split)
    {
        if (d.code == 6)
            verify_wmma_loop<6, false, IndirectIn>(d, x, n_blocks, nb, block, row, h, f);
        else if (d.code == 8)
            verify_wmma_loop<8, false, IndirectIn>(d, x, n_blocks, nb, block, row, h, f);
        else if (d.code == 7)
            verify_wmma_loop<7, false, IndirectIn>(d, x, n_blocks, nb, block, row, h, f);
        else if (d.code == 11)
            verify_wmma_loop<11, false, IndirectIn>(d, x, n_blocks, nb, block, row, h, f);
        else
        {
            for (u32 b = 0; b < nb; b++)
            {
                v2i weights[8];
                decode_expert_any(d, n_blocks, nb, block, b, weights, Codes{});
                size_t off = ((size_t)row * nb + b) * 128 + h * 8;
                v8i acc = {};
#pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    v2i a = *(const v2i*)(x.q8 + off + i * 16);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], true, a, acc, false);
                }
                u32 idx = row * nb + b;
                float s = x.sx[idx] * 256.f;
                float c = x.cb8[idx] * d.centre;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    f[j] += float(acc[j]) * s - c;
            }
        }
    }
    else if constexpr (AllowSplit)
    {
        if (d.code == 11)
            verify_wmma_loop<11, true, IndirectIn>(d, x, n_blocks, nb, block, row, h, f);
        else
        {
            for (u32 b = 0; b < nb; b++)
            {
                v2i weights[8];
                decode_expert_any(d, n_blocks, nb, block, b, weights, Codes{});
                size_t off = ((size_t)row * nb + b) * 128 + h * 8;
                v8i acc = {}, low = {};
#pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    v2i a = *(const v2i*)(x.hi + off + i * 16);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], true, a, acc, false);
                }
#pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    v2i z = *(const v2i*)(x.lo + off + i * 16);
                    low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, weights[i], false, z, low, false);
                }
                acc = acc * 256 + low;
                u32 idx = row * nb + b;
                float s = x.sx[idx];
                float c = x.cb16[idx] * d.centre;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    f[j] += float(acc[j]) * s - c;
            }
        }
    }

    __shared__ float part[16][128];
    if (r < rc)
    {
#pragma unroll
        for (int j = 0; j < 8; j++)
            part[r][wave * 16 + h * 8 + j] = f[j];
    }
    __syncthreads();

    const u32 col = block * 128 + lane * 4;
    void* dst = is_second ? out_b : out_a;
    for (u32 m = wave; m < rc; m += 8)
    {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            v[j] = part[m][lane * 4 + j] * (d.unit * d.scale[col + j]);
        rotate<false>(v, d.signs, col);
        if constexpr (!IndirectIn)
        {
            float rw = w_sorted[r0 + m];
#pragma unroll
            for (int j = 0; j < 4; j++)
                v[j] *= rw;
        }
        store_output(dst, OutHalf, (size_t)(r0 + m) * n_blocks * 128 + col, v);
    }
#endif
}

// Deterministic zero-atomic gather-reduce for grouped verify (u32 inv_order).
__global__ void fitq2_moe_verify_reduce_kernel(const float* __restrict__ out_slots,
                                               const u32* __restrict__ inv_order, float* __restrict__ out, u32 bsz,
                                               u32 slots_per_tok, u32 h_out)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const u32 nb = h_out / 128;
    const u32 lane = threadIdx.x & 31;
    if (id >= bsz * nb)
        return;
    const u32 t = id / nb;
    const u32 col4 = (id % nb) * 32 + lane;
    const u32 stride4 = h_out / 4;
    float4 acc = {};
    for (u32 k = 0; k < slots_per_tok; k++)
    {
        u32 slot = inv_order[(size_t)t * slots_per_tok + k];
        float4 e = ((const float4*)out_slots)[(size_t)slot * stride4 + col4];
        acc.x += e.x;
        acc.y += e.y;
        acc.z += e.z;
        acc.w += e.w;
    }
    ((float4*)out)[(size_t)t * stride4 + col4] = acc;
#endif
}

struct MoeScratch
{
    Tensor hi_gu, lo_gu, q8_gu, sx_gu, cb16_gu, cb8_gu;
    Tensor g_buf, u_buf;
    Tensor hi_d, lo_d, q8_d, sx_d, cb16_d, cb8_d;
    Tensor out_slots;
    Tensor parts, counts;
    Tensor tasks, num_tiles;
    Tensor sel_zeros, sh_scale;
    Tensor v_tasks, v_tok, v_w, v_inv;
    Tensor gemv_parts, gemv_counts;
    int64_t gu_mk = 0, gu_mb = 0, act_mi = 0, d_mb = 0, out_mh = 0, parts_elems = 0, counts_slots = 0, task_cap = 0;
    int64_t gemv_parts_elems = 0, gemv_counts_slots = 0, sel_zeros_cap = 0, sh_scale_cap = 0;
    int64_t v_task_cap = 0, v_slot_cap = 0;
    uint64_t epoch = 0;

    Planes ensure_gu(const at::TensorOptions& opt, int64_t rows, int64_t k)
    {
        int64_t mk = rows * k, mb = rows * (k / 128);
        if (gu_mk < mk)
        {
            hi_gu = at::empty({mk}, opt.dtype(at::kChar));
            lo_gu = at::empty({mk}, opt.dtype(at::kByte));
            q8_gu = at::empty({mk}, opt.dtype(at::kChar));
            gu_mk = mk;
            ++epoch;
        }
        if (gu_mb < mb)
        {
            sx_gu = at::empty({mb}, opt.dtype(at::kFloat));
            cb16_gu = at::empty({mb}, opt.dtype(at::kFloat));
            cb8_gu = at::empty({mb}, opt.dtype(at::kFloat));
            gu_mb = mb;
            ++epoch;
        }
        return {hi_gu.data_ptr<int8_t>(), lo_gu.data_ptr<uint8_t>(), q8_gu.data_ptr<int8_t>(),
                sx_gu.data_ptr<float>(),  cb16_gu.data_ptr<float>(), cb8_gu.data_ptr<float>()};
    }

    Planes ensure_down(const at::TensorOptions& opt, int64_t slots, int64_t interm, bool gated)
    {
        int64_t mi = slots * interm, mb = slots * (interm / 128);
        if (act_mi < mi)
        {
            g_buf = at::empty({mi}, opt.dtype(at::kHalf));
            u_buf = at::empty({mi}, opt.dtype(at::kHalf));
            hi_d = at::empty({mi}, opt.dtype(at::kChar));
            lo_d = at::empty({mi}, opt.dtype(at::kByte));
            q8_d = at::empty({mi}, opt.dtype(at::kChar));
            act_mi = mi;
            ++epoch;
        }
        if (d_mb < mb)
        {
            sx_d = at::empty({mb}, opt.dtype(at::kFloat));
            cb16_d = at::empty({mb}, opt.dtype(at::kFloat));
            cb8_d = at::empty({mb}, opt.dtype(at::kFloat));
            d_mb = mb;
            ++epoch;
        }
        (void)gated;
        return {hi_d.data_ptr<int8_t>(), lo_d.data_ptr<uint8_t>(), q8_d.data_ptr<int8_t>(),
                sx_d.data_ptr<float>(),  cb16_d.data_ptr<float>(), cb8_d.data_ptr<float>()};
    }

    void ensure_out(const at::TensorOptions& opt, int64_t slots, int64_t h_out)
    {
        int64_t mh = slots * h_out;
        if (out_mh < mh)
        {
            out_slots = at::empty({mh}, opt.dtype(at::kFloat));
            out_mh = mh;
            ++epoch;
        }
    }

    void ensure_merge(const at::TensorOptions& opt, int64_t out_blocks, int64_t split_k)
    {
        int64_t elems = out_blocks * split_k * 128;
        if (parts_elems < elems)
        {
            parts = at::empty({elems}, opt.dtype(at::kFloat));
            parts_elems = elems;
            ++epoch;
        }
        if (counts_slots < out_blocks)
        {
            counts = at::zeros({out_blocks}, opt.dtype(at::kInt));
            counts_slots = out_blocks;
            ++epoch;
        }
    }

    void ensure_tasks(const at::TensorOptions& opt, int64_t max_tiles)
    {
        if (task_cap < max_tiles)
        {
            tasks = at::empty({max_tiles * (int64_t)sizeof(TileTask)}, opt.dtype(at::kByte));
            task_cap = max_tiles;
            ++epoch;
        }
        if (!num_tiles.defined())
        {
            num_tiles = at::empty({1}, opt.dtype(at::kInt));
            ++epoch;
        }
    }

    int64_t* ensure_sel_zeros(const at::TensorOptions& opt, int64_t n)
    {
        if (sel_zeros_cap < n)
        {
            sel_zeros = at::zeros({n}, opt.dtype(at::kLong));
            sel_zeros_cap = n;
            ++epoch;
        }
        return sel_zeros.data_ptr<int64_t>();
    }

    float* ensure_sh_scale(const at::TensorOptions& opt, int64_t n)
    {
        if (sh_scale_cap < n)
        {
            sh_scale = at::empty({n}, opt.dtype(at::kFloat));
            sh_scale_cap = n;
            ++epoch;
        }
        return sh_scale.data_ptr<float>();
    }

    void ensure_verify(const at::TensorOptions& opt, int64_t max_tasks, int64_t max_slots)
    {
        if (v_task_cap < max_tasks)
        {
            v_tasks = at::empty({max_tasks * (int64_t)sizeof(VerifyTask)}, opt.dtype(at::kByte));
            v_task_cap = max_tasks;
            ++epoch;
        }
        if (!num_tiles.defined())
        {
            num_tiles = at::empty({1}, opt.dtype(at::kInt));
            ++epoch;
        }
        if (v_slot_cap < max_slots)
        {
            v_tok = at::empty({max_slots}, opt.dtype(at::kInt));
            v_w = at::empty({max_slots}, opt.dtype(at::kFloat));
            v_inv = at::empty({max_slots}, opt.dtype(at::kInt));
            v_slot_cap = max_slots;
            ++epoch;
        }
    }

    void ensure_gemv(const at::TensorOptions& opt, int64_t slots, int64_t m)
    {
        int64_t elems = slots * m * 128;
        if (gemv_parts_elems < elems)
        {
            gemv_parts = at::empty({elems}, opt.dtype(at::kFloat));
            gemv_parts_elems = elems;
            ++epoch;
        }
        if (gemv_counts_slots < slots)
        {
            gemv_counts = at::zeros({slots}, opt.dtype(at::kInt));
            gemv_counts_slots = slots;
            ++epoch;
        }
    }
};

// Fused sigmoid(x[b] . w) * src[b, c] + dst[b, c] -> dst[b, c] (one workgroup per row b when H<=4096, or block-grid).
__global__ void fitq2_add_sigmoid_gate_kernel(const float* __restrict__ src, const void* __restrict__ x, bool x_half,
                                              const __half* __restrict__ gate_w, float* __restrict__ dst, u32 bsz,
                                              u32 k_in, u32 h_out)
{
#if defined(__GFX12__)
    const u32 b = blockIdx.x;
    if (b >= bsz)
        return;
    float scale = 1.f;
    if (gate_w)
    {
        float sum = 0.f;
        for (u32 i = threadIdx.x; i < k_in; i += blockDim.x)
        {
            float xv = x_half ? __half2float(((const __half*)x)[(size_t)b * k_in + i])
                              : ((const float*)x)[(size_t)b * k_in + i];
            sum += xv * __half2float(gate_w[i]);
        }
        // Wave + block reduction
        for (int st = 1; st < 32; st *= 2)
            sum += xrow(sum, st);
        __shared__ float sm[8];
        if ((threadIdx.x & 31) == 0)
            sm[threadIdx.x >> 5] = sum;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            float tot = 0.f;
            for (int w = 0; w < 8; w++)
                tot += sm[w];
            sm[0] = 1.f / (1.f + expf(-tot));
        }
        __syncthreads();
        scale = sm[0];
    }
    const u32 stride4 = h_out / 4;
    for (u32 c4 = threadIdx.x; c4 < stride4; c4 += blockDim.x)
    {
        float4 s = ((const float4*)src)[(size_t)b * stride4 + c4];
        float4 d = ((const float4*)dst)[(size_t)b * stride4 + c4];
        d.x += s.x * scale;
        d.y += s.y * scale;
        d.z += s.z * scale;
        d.w += s.w * scale;
        ((float4*)dst)[(size_t)b * stride4 + c4] = d;
    }
#endif
}

MoeScratch& moe_scratch(int dev_idx)
{
    static MoeScratch pool[16];
    TORCH_CHECK(dev_idx >= 0 && dev_idx < 16, "Unsupported GPU device index");
    return pool[dev_idx];
}
} // namespace

uint64_t fitq2_moe_scratch_epoch(int device_index)
{
    int dev = device_index;
    if (dev < 0)
        C10_CUDA_CHECK(cudaGetDevice(&dev));
    return moe_scratch(dev).epoch;
}

uint64_t fitq2_moe_scratch_reserve(int max_m, int num_experts, int top_k, int max_inter,
                                   int max_k, int max_h, int max_gemv_slots, int device_index)
{
    if (max_m <= 0)
    {
        const char* env = std::getenv("EXL3_FITQ2_MOE_SCRATCH_MAX_M");
        max_m = (env && env[0]) ? std::atoi(env) : 2048;
    }
    TORCH_CHECK(max_m >= 1 && max_m <= 8192, "fitq2_moe_scratch_reserve: max_m must be in [1, 8192]");
    TORCH_CHECK(num_experts >= 1 && num_experts <= 4096, "fitq2_moe_scratch_reserve: invalid num_experts");
    TORCH_CHECK(top_k >= 1 && top_k <= 32, "fitq2_moe_scratch_reserve: top_k must be in [1, 32]");
    TORCH_CHECK(max_inter >= 128 && max_inter % 128 == 0,
                "fitq2_moe_scratch_reserve: max_inter must be >= 128 and 128-aligned");

    const int64_t eff_k = max_k > 0 ? (((int64_t)max_k + 127) / 128 * 128) : std::max<int64_t>(max_inter, 4096);
    const int64_t eff_h = max_h > 0 ? (((int64_t)max_h + 127) / 128 * 128) : std::max<int64_t>(max_inter, 4096);

    int dev = device_index;
    if (dev < 0)
        C10_CUDA_CHECK(cudaGetDevice(&dev));
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported GPU device index");
    const c10::cuda::CUDAGuard guard((c10::DeviceIndex)dev);
    auto opt = at::TensorOptions().device(at::Device(at::kCUDA, (c10::DeviceIndex)dev));
    auto& sc = moe_scratch(dev);

    const int64_t decode_m = std::min<int64_t>(max_m, 16);
    const int64_t gu_rows = std::max<int64_t>(max_m, 2 * decode_m);
    const int64_t slots_decode = decode_m * (top_k + 1);
    const int64_t slots_prefill = (int64_t)max_m * top_k;
    const int64_t max_slots = std::max(slots_decode, slots_prefill);

    sc.ensure_gu(opt, gu_rows, eff_k);
    sc.ensure_down(opt, max_slots, max_inter, true);
    sc.ensure_out(opt, max_slots, eff_h);
    sc.ensure_merge(opt, 512, 2);
    const int64_t max_tiles = slots_prefill / 64 + std::min<int64_t>(slots_prefill, num_experts);
    sc.ensure_tasks(opt, std::max<int64_t>(1, max_tiles));
    sc.ensure_sel_zeros(opt, std::max<int64_t>(1, decode_m));
    sc.ensure_sh_scale(opt, std::max<int64_t>(1, decode_m));
    const int64_t v_tasks = std::min<int64_t>(decode_m * top_k, num_experts) + 1;
    sc.ensure_verify(opt, std::max<int64_t>(1, v_tasks), std::max<int64_t>(1, slots_decode));
    const int64_t gemv_m = std::min<int64_t>(max_m, 64);
    const int64_t gemv_slots = max_gemv_slots > 0 ? max_gemv_slots : std::max<int64_t>(1024, (eff_h / 128) * 4 + 512);
    sc.ensure_gemv(opt, gemv_slots, gemv_m);
    return sc.epoch;
}

Tensor fitq2_build_expert_table(const Tensors& src, const Tensors& scales, const Tensors& signs,
                                const std::vector<int>& codes, const std::vector<float>& units,
                                const std::vector<bool>& split, int k, int n)
{
    size_t e = src.size();
    TORCH_CHECK(e > 0 && scales.size() == e && signs.size() == e && codes.size() == e && units.size() == e &&
                    split.size() == e,
                "Expected matching non-empty expert descriptor lists");
    TORCH_CHECK(k > 0 && k % 128 == 0 && n > 0 && n % 128 == 0, "Expected K and N divisible by 128");
    Context ctx(src[0]);
    std::vector<Fitq2ExpertDesc> host(e);
    for (size_t i = 0; i < e; i++)
    {
        Weights w(ctx, src[i], codes[i]);
        TORCH_CHECK((int)w.tk * 16 == k && (int)w.tn * 16 == n, "Expert shape mismatch in table");
        ctx.check(scales[i], at::kFloat, {n});
        TORCH_CHECK(std::isfinite(units[i]) && units[i] > 0 && (w.index != 15 || units[i] == 1),
                    "Invalid FitQ2 unit");
        host[i] = {w.src, scales[i].data_ptr<float>(), ctx.signs(signs[i], n), units[i], w.code.centre, w.index,
                   split[i] ? 1u : 0u};
    }
    Tensor cpu = at::empty({(int64_t)(e * sizeof(Fitq2ExpertDesc))}, at::TensorOptions().dtype(at::kByte));
    memcpy(cpu.data_ptr(), host.data(), e * sizeof(Fitq2ExpertDesc));
    return cpu.to(ctx.device);
}

void fitq2_moe_decode(Tensor x, Tensor selected_experts, Tensor routing_weights, OptionalTensor gate_table,
                      Tensor up_table, Tensor down_table, Tensor sign_in_gu, Tensor sign_in_down, Tensor out,
                      int num_experts, int k_in, int interm, int h_out, int act_type, float act_limit,
                      OptionalTensor sh_gate_table, OptionalTensor sh_up_table, OptionalTensor sh_down_table,
                      OptionalTensor sh_sign_in_gu, OptionalTensor sh_sign_in_down, OptionalTensor sh_gate_w)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 16 && x.size(1) == k_in,
                "Expected x [1..16, K_in]");
    TORCH_CHECK(k_in % 128 == 0 && interm % 128 == 0 && h_out % 128 == 0, "Expected 128-aligned MoE dims");
    TORCH_CHECK(act_type >= 0 && act_type <= 2, "Unsupported FitQ2 MoE activation");
    const int bsz = x.size(0);
    TORCH_CHECK(selected_experts.dim() == 2 && selected_experts.size(0) == bsz && selected_experts.is_contiguous() &&
                    selected_experts.scalar_type() == at::kLong && selected_experts.device() == ctx.device,
                "Expected contiguous int64 selected_experts [B, top_k]");
    const int top_k = selected_experts.size(1);
    TORCH_CHECK(top_k >= 1 && top_k <= 32, "Expected 1 <= top_k <= 32");
    TORCH_CHECK(routing_weights.dim() == 2 && routing_weights.sizes() == selected_experts.sizes() &&
                    routing_weights.is_contiguous() && routing_weights.device() == ctx.device &&
                    (routing_weights.scalar_type() == at::kHalf || routing_weights.scalar_type() == at::kFloat),
                "Expected contiguous half/float routing_weights [B, top_k]");
    const int64_t tbl_bytes = (int64_t)num_experts * sizeof(Fitq2ExpertDesc);
    const bool gated = gate_table.has_value() && gate_table->numel() > 0;
    if (gated)
        ctx.check(*gate_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(up_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(down_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(out, at::kFloat, {bsz, h_out}, 16);

    const bool has_sh = sh_up_table.has_value() && sh_up_table->numel() > 0;
    const Fitq2ExpertDesc* sh_gate_ptr = nullptr;
    const Fitq2ExpertDesc* sh_up_ptr = nullptr;
    const Fitq2ExpertDesc* sh_down_ptr = nullptr;
    const u32* sgn_sh_gu = nullptr;
    const u32* sgn_sh_down = nullptr;
    const __half* sh_gate_w_ptr = nullptr;
    if (has_sh)
    {
        const int64_t one_bytes = (int64_t)sizeof(Fitq2ExpertDesc);
        if (gated)
        {
            TORCH_CHECK(sh_gate_table.has_value() && sh_gate_table->numel() == one_bytes,
                        "Expected 1-expert sh_gate_table");
            ctx.check(*sh_gate_table, at::kByte, {one_bytes}, 8);
            sh_gate_ptr = (const Fitq2ExpertDesc*)sh_gate_table->data_ptr();
        }
        ctx.check(*sh_up_table, at::kByte, {one_bytes}, 8);
        TORCH_CHECK(sh_down_table.has_value() && sh_down_table->numel() == one_bytes,
                    "Expected 1-expert sh_down_table");
        ctx.check(*sh_down_table, at::kByte, {one_bytes}, 8);
        sh_up_ptr = (const Fitq2ExpertDesc*)sh_up_table->data_ptr();
        sh_down_ptr = (const Fitq2ExpertDesc*)sh_down_table->data_ptr();
        if (sh_sign_in_gu.has_value())
            sgn_sh_gu = ctx.signs(*sh_sign_in_gu, k_in);
        if (sh_sign_in_down.has_value())
            sgn_sh_down = ctx.signs(*sh_sign_in_down, interm);
        if (sh_gate_w.has_value() && sh_gate_w->numel() > 0)
        {
            TORCH_CHECK(sh_gate_w->device() == ctx.device && sh_gate_w->is_contiguous() &&
                            sh_gate_w->scalar_type() == at::kHalf && sh_gate_w->numel() == k_in,
                        "Expected contiguous half sh_gate_w of K_in elements");
            sh_gate_w_ptr = (const __half*)sh_gate_w->data_ptr();
        }
    }

    auto in = ctx.input(x, sign_in_gu);
    const u32* sgn_down = ctx.signs(sign_in_down, interm);
    const int slots_per_tok = top_k + (has_sh ? 1 : 0);
    const int slots = bsz * slots_per_tok;
    auto& sc = moe_scratch(ctx.device.index());
    auto opt = x.options();
    Planes x_gu = sc.ensure_gu(opt, has_sh ? (2 * bsz) : bsz, k_in);
    Planes x_d = sc.ensure_down(opt, slots, interm, gated);
    sc.ensure_out(opt, slots, h_out);
    float* sh_scale_ptr = has_sh ? sc.ensure_sh_scale(opt, bsz) : nullptr;

    // 1. Rotate and quantize input (plus shared rotation & sigmoid gate if fused).
    const u32 nb_in = k_in / 128;
    if (has_sh)
    {
        const u32 q_waves = (u32)(2 * bsz * nb_in + bsz);
        fitq2_moe_quant_dual_kernel<<<fitq2_pad_grid((q_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
            in, sgn_sh_gu, sh_gate_w_ptr, x_gu, sh_scale_ptr);
    }
    else
    {
        quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, ctx.stream>>>(in, x_gu);
    }

    const u32 n_blocks_i = interm / 128;
    const u32 n_blocks_h = h_out / 128;
    const u32 nb_d = interm / 128;
    const auto* gate_ptr = gated ? (const Fitq2ExpertDesc*)gate_table->data_ptr() : nullptr;
    const auto* up_ptr = (const Fitq2ExpertDesc*)up_table.data_ptr();
    const auto* down_ptr = (const Fitq2ExpertDesc*)down_table.data_ptr();
    const int64_t* sel_ptr = selected_experts.data_ptr<int64_t>();

    // Multi-token path (bsz 2..16, E <= 512): group repeated expert picks on device so each active expert
    // (and optional shared expert) is read once and multiplied across all matching tokens in one WMMA pass.
    if (bsz >= 2 && num_experts <= 512)
    {
        const int max_tasks = std::min(bsz * top_k, num_experts) + (has_sh ? 1 : 0);
        sc.ensure_verify(opt, max_tasks, slots);
        fitq2_moe_group_small_kernel<<<1, 256, 0, ctx.stream>>>(
            sel_ptr, routing_weights.data_ptr(), routing_weights.scalar_type() == at::kHalf, sh_scale_ptr,
            (VerifyTask*)sc.v_tasks.data_ptr(), (u32*)sc.num_tiles.data_ptr(), (u32*)sc.v_tok.data_ptr(),
            sc.v_w.data_ptr<float>(), (u32*)sc.v_inv.data_ptr(), (u32)bsz, (u32)top_k, (u32)num_experts, has_sh);

        const u32 gu_grid = (u32)((gated ? 2 : 1) * max_tasks) * n_blocks_i;
        if (gated)
        {
            fitq2_moe_verify_wmma_kernel<true, true, true, true><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), gate_ptr, up_ptr,
                sh_gate_ptr, sh_up_ptr, (const u32*)sc.v_tok.data_ptr(), nullptr, x_gu, sc.g_buf.data_ptr(),
                sc.u_buf.data_ptr(), n_blocks_i, nb_in);
        }
        else
        {
            fitq2_moe_verify_wmma_kernel<false, true, true, true><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), up_ptr, nullptr,
                sh_up_ptr, nullptr, (const u32*)sc.v_tok.data_ptr(), nullptr, x_gu, sc.u_buf.data_ptr(), nullptr,
                n_blocks_i, nb_in);
        }

        const u32 act_waves = (u32)slots * n_blocks_i;
        fitq2_act_rot_quant_kernel<<<fitq2_pad_grid((act_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
            (const __half*)sc.g_buf.data_ptr(), (const __half*)sc.u_buf.data_ptr(), sgn_down, sgn_sh_down, has_sh,
            slots_per_tok, top_k, x_d, slots, interm, act_type, act_limit, gated, true, (u32)(bsz * top_k));

        const u32 dn_grid = (u32)max_tasks * n_blocks_h;
        fitq2_moe_verify_wmma_kernel<false, false, false, true><<<fitq2_pad_grid(dn_grid, 8), 256, 0, ctx.stream>>>(
            (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), down_ptr, nullptr,
            sh_down_ptr, nullptr, nullptr, sc.v_w.data_ptr<float>(), x_d, sc.out_slots.data_ptr(), nullptr,
            n_blocks_h, nb_d);

        const u32 red_waves = (u32)bsz * n_blocks_h;
        fitq2_moe_verify_reduce_kernel<<<fitq2_pad_grid((red_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
            sc.out_slots.data_ptr<float>(), (const u32*)sc.v_inv.data_ptr(), out.data_ptr<float>(), (u32)bsz,
            (u32)slots_per_tok, h_out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // 2. Single-token device-routed gate + up WMMA (+ optional fused shared expert).
    const u32 gu_out_blocks = (gated ? 2u : 1u) * (u32)slots * n_blocks_i;
    u32 sk_gu = 1;
    while (sk_gu * gu_out_blocks < 256 && sk_gu * 2 <= nb_in && nb_in % (sk_gu * 2) == 0)
        sk_gu *= 2;
    if (sk_gu > 1)
        sc.ensure_merge(opt, gu_out_blocks, sk_gu);
    if (gated)
    {
        fitq2_moe_decode_wmma_kernel<true, true><<<fitq2_pad_grid(gu_out_blocks * sk_gu, 8), 256, 0, ctx.stream>>>(
            gate_ptr, up_ptr, sh_gate_ptr, sh_up_ptr, sel_ptr, nullptr, false, sh_scale_ptr, x_gu,
            sc.g_buf.data_ptr(), sc.u_buf.data_ptr(), sk_gu > 1 ? sc.parts.data_ptr<float>() : nullptr,
            sk_gu > 1 ? sc.counts.data_ptr<int>() : nullptr, slots, bsz, top_k, slots_per_tok, n_blocks_i, nb_in,
            sk_gu);
    }
    else
    {
        fitq2_moe_decode_wmma_kernel<false, true><<<fitq2_pad_grid(gu_out_blocks * sk_gu, 8), 256, 0, ctx.stream>>>(
            up_ptr, nullptr, sh_up_ptr, nullptr, sel_ptr, nullptr, false, sh_scale_ptr, x_gu, sc.u_buf.data_ptr(),
            nullptr, sk_gu > 1 ? sc.parts.data_ptr<float>() : nullptr,
            sk_gu > 1 ? sc.counts.data_ptr<int>() : nullptr, slots, bsz, top_k, slots_per_tok, n_blocks_i, nb_in,
            sk_gu);
    }

    // 3. Fused gated activation + Hadamard rotation + quantization for down_proj.
    const u32 act_waves = (u32)slots * n_blocks_i;
    fitq2_act_rot_quant_kernel<<<fitq2_pad_grid((act_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        (const __half*)sc.g_buf.data_ptr(), (const __half*)sc.u_buf.data_ptr(), sgn_down, sgn_sh_down, has_sh,
        slots_per_tok, top_k, x_d, slots, interm, act_type, act_limit, gated);

    // 4. Device-routed weighted down WMMA (target 256 workgroups = 2048 waves across 64 CUs).
    const u32 dn_out_blocks = (u32)slots * n_blocks_h;
    u32 sk_dn = 1;
    while (sk_dn * dn_out_blocks < 256 && sk_dn * 2 <= nb_d && nb_d % (sk_dn * 2) == 0)
        sk_dn *= 2;
    if (sk_dn > 1)
        sc.ensure_merge(opt, dn_out_blocks, sk_dn);
    fitq2_moe_decode_wmma_kernel<false, false><<<fitq2_pad_grid(dn_out_blocks * sk_dn, 8), 256, 0, ctx.stream>>>(
        down_ptr, nullptr, sh_down_ptr, nullptr, sel_ptr, routing_weights.data_ptr(),
        routing_weights.scalar_type() == at::kHalf, sh_scale_ptr, x_d, sc.out_slots.data_ptr(), nullptr,
        sk_dn > 1 ? sc.parts.data_ptr<float>() : nullptr, sk_dn > 1 ? sc.counts.data_ptr<int>() : nullptr, slots, bsz,
        top_k, slots_per_tok, n_blocks_h, nb_d, sk_dn);

    // 5. Deterministic zero-atomic sum across all slots (routed + optional shared).
    const u32 red_waves = (u32)bsz * n_blocks_h;
    fitq2_moe_reduce_decode_kernel<<<fitq2_pad_grid((red_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        sc.out_slots.data_ptr<float>(), out.data_ptr<float>(), bsz, slots_per_tok, h_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_moe_prefill(Tensor x, Tensor token_sorted, Tensor weight_sorted, Tensor inv_order, Tensor expert_offsets,
                       OptionalTensor gate_table, Tensor up_table, Tensor down_table, Tensor sign_in_gu,
                       Tensor sign_in_down, Tensor out, int num_experts, int top_k, int k_in, int interm, int h_out,
                       int act_type, float act_limit, bool allow_split_gu, bool allow_split_dn)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(1) == k_in, "Expected x [M, K_in]");
    TORCH_CHECK(k_in % 128 == 0 && interm % 128 == 0 && h_out % 128 == 0, "Expected 128-aligned MoE dims");
    TORCH_CHECK(act_type >= 0 && act_type <= 2, "Unsupported FitQ2 MoE activation");
    const int64_t m = x.size(0);
    const int64_t total_a = m * top_k;
    ctx.check(token_sorted, at::kLong, {total_a});
    ctx.check(inv_order, at::kLong, {total_a});
    TORCH_CHECK(weight_sorted.dim() == 1 && weight_sorted.size(0) == total_a && weight_sorted.is_contiguous() &&
                    weight_sorted.device() == ctx.device &&
                    (weight_sorted.scalar_type() == at::kHalf || weight_sorted.scalar_type() == at::kFloat),
                "Expected contiguous half/float weight_sorted [A]");
    TORCH_CHECK(expert_offsets.dim() == 1 && expert_offsets.size(0) >= num_experts + 1 &&
                    expert_offsets.is_contiguous() && expert_offsets.scalar_type() == at::kLong &&
                    expert_offsets.device() == ctx.device,
                "Expected contiguous int64 expert_offsets [>= E+1]");
    const int64_t tbl_bytes = (int64_t)num_experts * sizeof(Fitq2ExpertDesc);
    const bool gated = gate_table.has_value() && gate_table->numel() > 0;
    if (gated)
        ctx.check(*gate_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(up_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(down_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(out, at::kFloat, {m, h_out}, 16);

    auto in = ctx.input(x, sign_in_gu);
    const u32* sgn_down = ctx.signs(sign_in_down, interm);
    auto& sc = moe_scratch(ctx.device.index());
    auto opt = x.options();
    Planes x_gu = sc.ensure_gu(opt, m, k_in);
    Planes x_d = sc.ensure_down(opt, total_a, interm, gated);
    sc.ensure_out(opt, total_a, h_out);
    const int64_t max_tiles = total_a / 64 + std::min<int64_t>(total_a, num_experts);
    sc.ensure_tasks(opt, max_tiles);

    // 1. Plan 64-row expert tiles on GPU (zero host sync) and quantize x once.
    fitq2_moe_plan_tiles_kernel<<<1, 256, 0, ctx.stream>>>(
        expert_offsets.data_ptr<int64_t>(), (TileTask*)sc.tasks.data_ptr(), (u32*)sc.num_tiles.data_ptr(),
        (u32)num_experts);
    quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, ctx.stream>>>(in, x_gu);

    // 2. Grouped gate + up WMMA across all active experts in one launch.
    const u32 n_blocks_i = interm / 128;
    const u32 nb_in = k_in / 128;
    const auto* gate_ptr = gated ? (const Fitq2ExpertDesc*)gate_table->data_ptr() : nullptr;
    const auto* up_ptr = (const Fitq2ExpertDesc*)up_table.data_ptr();
    const auto* down_ptr = (const Fitq2ExpertDesc*)down_table.data_ptr();
    const u32 gu_grid = (u32)((gated ? 2 : 1) * max_tiles * n_blocks_i);
    if (gated)
    {
        if (allow_split_gu)
            fitq2_moe_grouped_wmma_kernel<true, true, true, true><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), gate_ptr, up_ptr,
                token_sorted.data_ptr<int64_t>(), nullptr, false, x_gu, sc.g_buf.data_ptr(), sc.u_buf.data_ptr(),
                n_blocks_i, nb_in);
        else
            fitq2_moe_grouped_wmma_kernel<true, true, true, false><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), gate_ptr, up_ptr,
                token_sorted.data_ptr<int64_t>(), nullptr, false, x_gu, sc.g_buf.data_ptr(), sc.u_buf.data_ptr(),
                n_blocks_i, nb_in);
    }
    else
    {
        if (allow_split_gu)
            fitq2_moe_grouped_wmma_kernel<false, true, true, true><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), up_ptr, nullptr,
                token_sorted.data_ptr<int64_t>(), nullptr, false, x_gu, sc.u_buf.data_ptr(), nullptr, n_blocks_i,
                nb_in);
        else
            fitq2_moe_grouped_wmma_kernel<false, true, true, false><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), up_ptr, nullptr,
                token_sorted.data_ptr<int64_t>(), nullptr, false, x_gu, sc.u_buf.data_ptr(), nullptr, n_blocks_i,
                nb_in);
    }

    // 3. Fused gated activation + Hadamard rotation + quantization for all routed assignments.
    const u32 act_waves = (u32)(total_a * n_blocks_i);
    fitq2_act_rot_quant_kernel<<<fitq2_pad_grid((act_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        (const __half*)sc.g_buf.data_ptr(), (const __half*)sc.u_buf.data_ptr(), sgn_down, nullptr, false, 1, 1, x_d,
        (u32)total_a, interm, act_type, act_limit, gated);

    // 4. Grouped weighted down WMMA across all active experts in one launch.
    const u32 n_blocks_h = h_out / 128;
    const u32 nb_d = interm / 128;
    const u32 dn_grid = (u32)(max_tiles * n_blocks_h);
    if (allow_split_dn)
        fitq2_moe_grouped_wmma_kernel<false, false, false, true><<<fitq2_pad_grid(dn_grid, 8), 256, 0, ctx.stream>>>(
            (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), down_ptr, nullptr, nullptr,
            weight_sorted.data_ptr(), weight_sorted.scalar_type() == at::kHalf, x_d, sc.out_slots.data_ptr(), nullptr,
            n_blocks_h, nb_d);
    else
        fitq2_moe_grouped_wmma_kernel<false, false, false, false><<<fitq2_pad_grid(dn_grid, 8), 256, 0, ctx.stream>>>(
            (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), down_ptr, nullptr, nullptr,
            weight_sorted.data_ptr(), weight_sorted.scalar_type() == at::kHalf, x_d, sc.out_slots.data_ptr(), nullptr,
            n_blocks_h, nb_d);

    // 5. Deterministic zero-atomic gather-reduce back into token order.
    const u32 red_waves = (u32)(m * n_blocks_h);
    fitq2_moe_scatter_reduce_kernel<<<fitq2_pad_grid((red_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        sc.out_slots.data_ptr<float>(), inv_order.data_ptr<int64_t>(), out.data_ptr<float>(), (u32)m, (u32)top_k,
        (u32)total_a, h_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_shared_mlp_decode(Tensor x, OptionalTensor gate_table, Tensor up_table, Tensor down_table,
                             Tensor sign_in_gu, Tensor sign_in_down, OptionalTensor shared_gate_w, Tensor out_accum,
                             int k_in, int interm, int h_out, int act_type, float act_limit)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 16 && x.size(1) == k_in,
                "Expected x [1..16, K_in]");
    TORCH_CHECK(k_in % 128 == 0 && interm % 128 == 0 && h_out % 128 == 0, "Expected 128-aligned MLP dims");
    TORCH_CHECK(act_type >= 0 && act_type <= 2, "Unsupported FitQ2 MLP activation");
    const int bsz = x.size(0);
    const int64_t tbl_bytes = (int64_t)sizeof(Fitq2ExpertDesc);
    const bool gated = gate_table.has_value() && gate_table->numel() > 0;
    if (gated)
        ctx.check(*gate_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(up_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(down_table, at::kByte, {tbl_bytes}, 8);
    ctx.check(out_accum, at::kFloat, {bsz, h_out}, 16);
    const __half* gate_w_ptr = nullptr;
    if (shared_gate_w.has_value() && shared_gate_w->numel() > 0)
    {
        TORCH_CHECK(shared_gate_w->device() == ctx.device && shared_gate_w->is_contiguous() &&
                        shared_gate_w->scalar_type() == at::kHalf && shared_gate_w->numel() == k_in,
                    "Expected contiguous half shared_gate_w of K_in elements");
        gate_w_ptr = (const __half*)shared_gate_w->data_ptr();
    }

    auto in = ctx.input(x, sign_in_gu);
    const u32* sgn_down = ctx.signs(sign_in_down, interm);
    auto& sc = moe_scratch(ctx.device.index());
    auto opt = x.options();
    Planes x_gu = sc.ensure_gu(opt, bsz, k_in);
    Planes x_d = sc.ensure_down(opt, bsz, interm, gated);
    sc.ensure_out(opt, bsz, h_out);
    int64_t* sel_ptr = sc.ensure_sel_zeros(opt, bsz);

    // 1. Rotate + quantize x once.
    quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, ctx.stream>>>(in, x_gu);

    // 2. Gate + up WMMA (high split_k for full R9700 occupancy on small shared MLP).
    const u32 n_blocks_i = interm / 128;
    const u32 nb_in = k_in / 128;
    const u32 gu_out_blocks = (gated ? 2u : 1u) * (u32)bsz * n_blocks_i;
    u32 sk_gu = 1;
    while (sk_gu * gu_out_blocks < 256 && sk_gu * 2 <= nb_in && nb_in % (sk_gu * 2) == 0)
        sk_gu *= 2;
    if (sk_gu > 1)
        sc.ensure_merge(opt, gu_out_blocks, sk_gu);
    const auto* gate_ptr = gated ? (const Fitq2ExpertDesc*)gate_table->data_ptr() : nullptr;
    const auto* up_ptr = (const Fitq2ExpertDesc*)up_table.data_ptr();
    const auto* down_ptr = (const Fitq2ExpertDesc*)down_table.data_ptr();
    if (gated)
    {
        fitq2_moe_decode_wmma_kernel<true, true><<<fitq2_pad_grid(gu_out_blocks * sk_gu, 8), 256, 0, ctx.stream>>>(
            gate_ptr, up_ptr, nullptr, nullptr, sel_ptr, nullptr, false, nullptr, x_gu, sc.g_buf.data_ptr(),
            sc.u_buf.data_ptr(), sk_gu > 1 ? sc.parts.data_ptr<float>() : nullptr,
            sk_gu > 1 ? sc.counts.data_ptr<int>() : nullptr, bsz, bsz, 1, 1, n_blocks_i, nb_in, sk_gu);
    }
    else
    {
        fitq2_moe_decode_wmma_kernel<false, true><<<fitq2_pad_grid(gu_out_blocks * sk_gu, 8), 256, 0, ctx.stream>>>(
            up_ptr, nullptr, nullptr, nullptr, sel_ptr, nullptr, false, nullptr, x_gu, sc.u_buf.data_ptr(), nullptr,
            sk_gu > 1 ? sc.parts.data_ptr<float>() : nullptr, sk_gu > 1 ? sc.counts.data_ptr<int>() : nullptr, bsz,
            bsz, 1, 1, n_blocks_i, nb_in, sk_gu);
    }

    // 3. Fused activation + input Hadamard + quantization.
    const u32 act_waves = (u32)bsz * n_blocks_i;
    fitq2_act_rot_quant_kernel<<<fitq2_pad_grid((act_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        (const __half*)sc.g_buf.data_ptr(), (const __half*)sc.u_buf.data_ptr(), sgn_down, nullptr, false, 1, 1, x_d,
        bsz, interm, act_type, act_limit, gated);

    // 4. Down WMMA into sc.out_slots (unweighted).
    const u32 n_blocks_h = h_out / 128;
    const u32 nb_d = interm / 128;
    const u32 dn_out_blocks = (u32)bsz * n_blocks_h;
    u32 sk_dn = 1;
    while (sk_dn * dn_out_blocks < 128 && sk_dn * 2 <= nb_d && nb_d % (sk_dn * 2) == 0)
        sk_dn *= 2;
    if (sk_dn > 1)
        sc.ensure_merge(opt, dn_out_blocks, sk_dn);
    fitq2_moe_decode_wmma_kernel<false, false><<<fitq2_pad_grid(dn_out_blocks * sk_dn, 8), 256, 0, ctx.stream>>>(
        down_ptr, nullptr, nullptr, nullptr, sel_ptr, nullptr, false, nullptr, x_d, sc.out_slots.data_ptr(), nullptr,
        sk_dn > 1 ? sc.parts.data_ptr<float>() : nullptr, sk_dn > 1 ? sc.counts.data_ptr<int>() : nullptr, bsz, bsz, 1,
        1, n_blocks_h, nb_d, sk_dn);

    // 5. Sigmoid-gated residual accumulate directly into out_accum.
    fitq2_add_sigmoid_gate_kernel<<<bsz, 256, 0, ctx.stream>>>(
        sc.out_slots.data_ptr<float>(), x.data_ptr(), x.scalar_type() == at::kHalf, gate_w_ptr,
        out_accum.data_ptr<float>(), bsz, k_in, h_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Fitq2GemvPlan::Fitq2GemvPlan(const Tensors& src, const Tensors& scales, const Tensors& signs, Tensor sign_in,
                             const std::vector<int>& codes, const std::vector<float>& units,
                             const std::vector<bool>& split, const std::vector<bool>& out_is_fp32)
{
    static_assert(sizeof(Grp) <= 80, "Fitq2GemvPlan grp_storage too small");
    size_t size = src.size();
    TORCH_CHECK(size >= 1 && size <= 16 && scales.size() == size && signs.size() == size && codes.size() == size &&
                    units.size() == size && split.size() == size && out_is_fp32.size() == size,
                "Expected 1..16 matching FitQ2 matrix descriptors");
    Context ctx(src[0]);
    device_index = ctx.device.index();
    num_matrices = (int)size;
    Weights w0(ctx, src[0], codes[0]);
    k = (int)w0.tk * 16;
    TORCH_CHECK(k > 0 && k % 128 == 0, "Expected K divisible by 128");
    nb = k / 128;
    sign_in_ptr = ctx.signs(sign_in, k);
    keep_refs.push_back(sign_in);

    Grp* grps = reinterpret_cast<Grp*>(grp_storage);
    memset(grp_storage, 0, sizeof(grp_storage));
    double cost[16], total = 0;
    out_features.resize(size);
    out_fp32 = out_is_fp32;
    for (size_t j = 0; j < size; j++)
    {
        Weights w(ctx, src[j], codes[j]);
        TORCH_CHECK(w.tn % 8 == 0 && (int)w.tk * 16 == k, "Expected N divisible by 128 and shared K");
        int n = (int)w.tn * 16;
        out_features[j] = n;
        ctx.check(scales[j], at::kFloat, {n});
        TORCH_CHECK(std::isfinite(units[j]) && units[j] > 0 && (w.index != 15 || units[j] == 1),
                    "Invalid FitQ2 unit");
        auto& g = grps[j];
        g.src = w.src;
        g.scale = scales[j].data_ptr<float>();
        g.signs = ctx.signs(signs[j], n);
        g.out = nullptr;
        g.unit = units[j];
        g.centre = w.code.centre;
        g.code = w.index;
        g.blocks = n / 128;
        g.split = split[j];
        g.half = !out_is_fp32[j];
        cost[j] = double(g.blocks) * nb * (w.index == 15 ? 64 : std::max(w.code.words(), 14));
        total += cost[j];
        keep_refs.push_back(src[j]);
        keep_refs.push_back(scales[j]);
        keep_refs.push_back(signs[j]);
    }
    const char* sk_env = std::getenv("EXL3_FITQ2_MAX_SK");
    const u32 max_sk_cfg = (sk_env && sk_env[0]) ? (u32)std::max(1, std::atoi(sk_env)) : 4u;
    const int target = k >= 16384 ? 384 : (total <= 2048 ? 128 : 256);
    u32 sl = 0, grp_sum = 0;
    for (size_t j = 0; j < size; j++)
    {
        auto& g = grps[j];
        double want = target * cost[j] / total;
        u32 ng = std::max(1L, std::lround(want));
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
                if (g.blocks % (ng + d) == 0) { ng += d; break; }
                if (g.blocks % (ng - d) == 0) { ng -= d; break; }
            }
        }
        u32 sk_cap = (g.blocks >= 16) ? std::min<u32>((u32)nb, max_sk_cfg) : (u32)nb;
        g.groups = std::min(ng, g.blocks * sk_cap);
        g.first = grp_sum;
        grp_sum += g.groups;
        g.base = sl;
        sl += g.blocks + g.groups;
    }
    groups = (int)grp_sum;
    slots = (int)sl;
}

void Fitq2GemvPlan::run_into(Tensor x, const Tensors& y_list)
{
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 64 && x.size(1) == k && x.is_contiguous() &&
                    x.device().is_cuda() && x.device().index() == device_index &&
                    (x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat),
                "Fitq2GemvPlan: invalid input x");
    TORCH_CHECK((int)y_list.size() == num_matrices, "Fitq2GemvPlan: output count mismatch");
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int m = (int)x.size(0);
    auto& sc = moe_scratch(device_index);
    auto opt = x.options();
    Planes planes_x = sc.ensure_gu(opt, m, k);
    sc.ensure_gemv(opt, slots, m);

    Input in{x.data_ptr(), (const u32*)sign_in_ptr, (u32)m, (u32)k, x.scalar_type() == at::kHalf};
    quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, stream>>>(in, planes_x);

    Batch batch{};
    memcpy(batch.matrices, grp_storage, num_matrices * sizeof(Grp));
    for (int j = 0; j < num_matrices; j++)
    {
        TORCH_CHECK(y_list[j].is_contiguous() && y_list[j].device().index() == device_index &&
                        y_list[j].dim() == 2 && y_list[j].size(0) == m && y_list[j].size(1) == out_features[j] &&
                        y_list[j].scalar_type() == (out_fp32[j] ? at::kFloat : at::kHalf),
                    "Fitq2GemvPlan: output tensor mismatch");
        batch.matrices[j].out = y_list[j].data_ptr();
    }
    batch.x = planes_x;
    batch.rows = m;
    batch.nb = nb;
    batch.groups = groups;
    batch.parts = sc.gemv_parts.data_ptr<float>();
    batch.counts = sc.gemv_counts.data_ptr<int>();

    auto launch = [&](auto bucket)
    {
        fitq2_gemv_kernel<decltype(bucket)::value>
            <<<fitq2_pad_grid(batch.groups, 8), 256, 0, stream>>>(batch, Codes{});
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

Tensors Fitq2GemvPlan::run(Tensor x)
{
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 64, "Fitq2GemvPlan: expected x [1..64, K]");
    const int m = (int)x.size(0);
    auto opt = x.options();
    Tensors outs;
    outs.reserve(num_matrices);
    for (int j = 0; j < num_matrices; j++)
        outs.push_back(at::empty({m, out_features[j]}, opt.dtype(out_fp32[j] ? at::kFloat : at::kHalf)));
    run_into(x, outs);
    return outs;
}
} // namespace fitq2

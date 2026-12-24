#include <cstdlib>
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
    __device__ __forceinline__ void load4(size_t idx, float (&v)[4]) const
    {
        if (half)
        {
            const __half* p = (const __half*)x + idx;
            if (((uintptr_t)p & 7u) == 0u)
            {
                const uint2 raw = *(const uint2*)p;
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                v[0] = f0.x;
                v[1] = f0.y;
                v[2] = f1.x;
                v[3] = f1.y;
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    v[i] = __half2float(p[i]);
            }
        }
        else
        {
            const float* p = (const float*)x + idx;
            if (((uintptr_t)p & 15u) == 0u)
            {
                const float4 f = *(const float4*)p;
                v[0] = f.x;
                v[1] = f.y;
                v[2] = f.z;
                v[3] = f.w;
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    v[i] = p[i];
            }
        }
    }
    __device__ int read(u32 row, u32 col, float (&v)[4]) const
    {
        load4((size_t)row * k + col, v);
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

#if defined(__GFX12__)
__device__ __forceinline__ int abs_max4(const float (&v)[4])
{
    int mx = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        mx = max(mx, __float_as_int(v[i]) & 0x7fffffff);
    return mx;
}

__device__ __forceinline__ void quant_store_block(const float (&v)[4], int mx, u32 id, u32 lane, const Planes& out)
{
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
#endif

__global__ void quant_blocks(Input x, Planes out)
{
#if defined(__GFX12__)
    const u32 id = blockIdx.x * 8 + threadIdx.x / 32, nb = x.k / 128, lane = threadIdx.x & 31;
    if (id >= x.rows * nb)
        return;
    float v[4];
    int mx = x.read(id / nb, id % nb * 128 + lane * 4, v);
    quant_store_block(v, mx, id, lane, out);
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
    bool split, half, tiled_plain8;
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
    if constexpr (I == 15)
    {
        if (g.tiled_plain8)
        {
            const u32 lane = threadIdx.x & 31u;
            const u32 n_tile = block * 8u + (threadIdx.x >> 5);
            const u32 off = (lane & 15u) * 16u + (lane >> 4) * 8u;
#pragma unroll
            for (int i = 0; i < 8; i++)
                weights[i] = *(const v2i*)(g.src + ((size_t)n_tile * (nb * 8u) + (b * 8u + i)) * 256u + off);
            return;
        }
    }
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
    // For P == 1 (1..16 rows) and single compile-time code, burst 4 tiles at a time
    // (2 halves per K-block) so 4 tiles stay in flight while halving unrolled code size and VGPRs.
    if constexpr (P == 1 && sizeof...(Is) == 1)
    {
        constexpr int CodeI = (0 + ... + Is);
        if (begin >= end)
            return;
        const u32 tn = g.blocks * 8u;
        const u32 n_tile = block * 8u + (threadIdx.x >> 5);
        const u32 row = mn(r, batch.rows - 1);
        const float s_mult = g.split ? 1.f : 256.f;
        const TileReader<CodeI> reader(g.src, tn, nb * 8u);
        for (u32 b = begin; b < end; b++)
        {
            const size_t off = ((size_t)row * nb + b) * 128 + h * 8;
            const u32 k_base = b * 8u;
            v8i acc = {}, low = {};
#pragma unroll 1
            for (int half_b = 0; half_b < 2; half_b++)
            {
                const u32 k0 = k_base + half_b * 4u;
                const size_t off_h = off + (size_t)(half_b * 64);
                if constexpr (CodeI == 15)
                {
                    const u32 p8_off = r * 16u + h * 8u;
                    v2i w[4];
                    if (g.tiled_plain8)
                    {
#pragma unroll
                        for (int t = 0; t < 4; t++)
                            w[t] = *(const v2i*)(g.src + ((size_t)n_tile * (nb * 8u) + (k0 + t)) * 256u + p8_off);
                    }
                    else
                    {
#pragma unroll
                        for (int t = 0; t < 4; t++)
                            w[t] = reader.read(n_tile, k0 + t);
                    }
#pragma unroll
                    for (int t = 0; t < 4; t++)
                    {
                        v2i a = *(const v2i*)(plane + off_h + t * 16);
                        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w[t], true, a, acc, false);
                        if (g.split)
                        {
                            v2i z = *(const v2i*)(x.lo + off_h + t * 16);
                            low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w[t], false, z, low, false);
                        }
                    }
                }
                else
                {
                    typename TileReader<CodeI>::Raw raw[4];
#pragma unroll
                    for (int t = 0; t < 4; t++)
                        reader.load(n_tile, k0 + t, raw[t]);
#pragma unroll
                    for (int t = 0; t < 4; t++)
                    {
                        v2i w = reader.decode(raw[t]);
                        v2i a = *(const v2i*)(plane + off_h + t * 16);
                        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, true, a, acc, false);
                        if (g.split)
                        {
                            v2i z = *(const v2i*)(x.lo + off_h + t * 16);
                            low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, false, z, low, false);
                        }
                    }
                }
            }
            if (g.split)
                acc = acc * 256 + low;
            u32 idx = row * nb + b;
            float s = x.sx[idx] * s_mult;
            float c = correction[idx] * g.centre;
#pragma unroll
            for (int j = 0; j < 8; j++)
                f[0][j] += float(acc[j]) * s - c;
        }
    }
    else
    {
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
            u32 q = first + count * shard / shards;
            for (; q + 4 <= end; q += 4)
            {
                float4 e0 = *buffer(q + 0, m);
                float4 e1 = *buffer(q + 1, m);
                float4 e2 = *buffer(q + 2, m);
                float4 e3 = *buffer(q + 3, m);
                a.x += e0.x + e1.x + e2.x + e3.x;
                a.y += e0.y + e1.y + e2.y + e3.y;
                a.z += e0.z + e1.z + e2.z + e3.z;
                a.w += e0.w + e1.w + e2.w + e3.w;
            }
            for (; q < end; q++)
            {
                float4 e = *buffer(q, m);
                a.x += e.x;
                a.y += e.y;
                a.z += e.z;
                a.w += e.w;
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

// Dedicated high-occupancy (<= 64 VGPR, 8,196 B LDS) N-major plain8 [tn, tk, 256] WMMA GEMV for M=1..16.
// Reads L2-resident quantized activations (batch.x) with zero __syncthreads() in the K-loop and
// software-pipelined 4-tile sequential DRAM bursts overlapped with v_wmma_i32_16x16x16_iu8.
template <bool Split>
__global__ __launch_bounds__(256, 4) void fitq2_plain8_tiled_gemv_wmma_kernel(const Batch batch)
{
#if defined(__GFX12__)
    if (blockIdx.x >= batch.groups)
        return;
    __shared__ float part[16][128];
    __shared__ int ready;

    int index = 0;
    while (blockIdx.x >= batch.matrices[index].first + batch.matrices[index].groups)
        ++index;
    const Grp g = batch.matrices[index];
    const u32 group = blockIdx.x - g.first;
    const u32 nb = batch.nb;
    const u32 units = nb * g.blocks;
    const u32 start = (u64)units * group / g.groups;
    const u32 stop = (u64)units * (group + 1) / g.groups;
    const u32 m = batch.rows;
    const u32 lane = threadIdx.x & 31u;
    const u32 wave = threadIdx.x >> 5;
    const u32 r = lane & 15u;
    const u32 h = lane >> 4;
    const u32 row_m = mn(r, m - 1u);
    const u32 tile_off = r * 16u + h * 8u;
    const bool use_split = Split && g.split;
    const int8_t* plane = use_split ? batch.x.hi : batch.x.q8;
    const float* correction = use_split ? batch.x.cb16 : batch.x.cb8;
    const float s_mult = use_split ? 1.f : 256.f;

    for (u32 u = start; u < stop;)
    {
        const u32 block = u / nb;
        const u32 b0 = block * nb;
        const u32 end = mn(b0 + nb, stop);
        const u32 b_begin = u - b0;
        const u32 b_end = end - b0;
        const u32 n_tile = block * 8u + wave;
        float f[8] = {};

        if (b_begin < b_end)
        {
            const uint8_t* w_wave = g.src + ((size_t)n_tile * (nb * 8u) + b_begin * 8u) * 256u;
            v2i cur[4];
#pragma unroll
            for (int t = 0; t < 4; t++)
                cur[t] = *(const v2i*)((w_wave + (size_t)t * 256u) + tile_off);
            w_wave += 1024u;

            u32 a_off = (row_m * nb + b_begin) * 128u + h * 8u;
            u32 idx = row_m * nb + b_begin;
            for (u32 b = b_begin; b < b_end; b++)
            {
                v8i acc = {};
                v8i low = {};

                // Prefetch tiles 4..7 of K-block b while WMMA-ing tiles 0..3 (cur).
                v2i nxt[4];
#pragma unroll
                for (int t = 0; t < 4; t++)
                    nxt[t] = *(const v2i*)((w_wave + (size_t)t * 256u) + tile_off);
                w_wave += 1024u;

#pragma unroll
                for (int t = 0; t < 4; t++)
                {
                    v2i a = *(const v2i*)((plane + (size_t)t * 16u) + a_off);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, cur[t], true, a, acc, false);
                }
                if constexpr (Split)
                {
                    if (use_split)
                    {
#pragma unroll
                        for (int t = 0; t < 4; t++)
                        {
                            v2i z = *(const v2i*)((batch.x.lo + (size_t)t * 16u) + a_off);
                            low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, cur[t], false, z, low, false);
                        }
                    }
                }

                // Prefetch tiles 0..3 of K-block b+1 (if any) while WMMA-ing tiles 4..7 (nxt).
                if (b + 1u < b_end)
                {
#pragma unroll
                    for (int t = 0; t < 4; t++)
                        cur[t] = *(const v2i*)((w_wave + (size_t)t * 256u) + tile_off);
                    w_wave += 1024u;
                }

#pragma unroll
                for (int t = 0; t < 4; t++)
                {
                    v2i a = *(const v2i*)((plane + (size_t)(64u + t * 16u)) + a_off);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, nxt[t], true, a, acc, false);
                }
                if constexpr (Split)
                {
                    if (use_split)
                    {
#pragma unroll
                        for (int t = 0; t < 4; t++)
                        {
                            v2i z = *(const v2i*)((batch.x.lo + (size_t)(64u + t * 16u)) + a_off);
                            low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, nxt[t], false, z, low, false);
                        }
                        acc = acc * 256 + low;
                    }
                }

                const float s = batch.x.sx[idx] * s_mult;
                const float c = correction[idx] * g.centre;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    f[j] += float(acc[j]) * s - c;
                a_off += 128u;
                idx += 1u;
            }
        }

        if (r < m)
        {
#pragma unroll
            for (int j = 0; j < 8; j++)
                part[r][wave * 16u + h * 8u + j] = f[j];
        }
        __syncthreads();
        const u32 first = (((u64)b0 + 1) * g.groups - 1) / units;
        const u32 last = (((u64)b0 + nb) * g.groups - 1) / units;
        if (merge(batch, g.base + block, group, first, last, part, ready))
        {
            const u32 col = block * 128u + lane * 4u;
            for (u32 row = wave; row < m; row += 8u)
            {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    v[j] = part[row][lane * 4u + j] * (g.unit * g.scale[col + j]);
                rotate<false>(v, g.signs, col);
                store_output(g.out, g.half, (size_t)row * g.blocks * 128u + col, v);
            }
        }
        __syncthreads();
        u = end;
    }
#endif
}

// Dedicated high-occupancy (< 80 VGPR, < 4 KB I-cache) fq6 (index 14) WMMA GEMV for M=1..16.
// Uses 4-tile burst TileReader<14> loads overlapped with v_wmma_i32_16x16x16_iu8 and L2-resident batch.x.
template <bool Split>
__global__ __launch_bounds__(256, 4) void fitq2_fq6_gemv_wmma_kernel(const Batch batch)
{
#if defined(__GFX12__)
    if (blockIdx.x >= batch.groups)
        return;
    __shared__ float part[16][128];
    __shared__ int ready;

    int index = 0;
    while (blockIdx.x >= batch.matrices[index].first + batch.matrices[index].groups)
        ++index;
    const Grp g = batch.matrices[index];
    const u32 group = blockIdx.x - g.first;
    const u32 nb = batch.nb;
    const u32 units = nb * g.blocks;
    const u32 start = (u64)units * group / g.groups;
    const u32 stop = (u64)units * (group + 1) / g.groups;
    const u32 m = batch.rows;
    const u32 lane = threadIdx.x & 31u;
    const u32 wave = threadIdx.x >> 5;
    const u32 r = lane & 15u;
    const u32 h = lane >> 4;
    const u32 row_m = mn(r, m - 1u);
    const bool use_split = Split && g.split;
    const int8_t* plane = use_split ? batch.x.hi : batch.x.q8;
    const float* correction = use_split ? batch.x.cb16 : batch.x.cb8;
    const float s_mult = use_split ? 1.f : 256.f;
    const TileReader<14> reader(g.src, g.blocks * 8u, nb * 8u);

    for (u32 u = start; u < stop;)
    {
        const u32 block = u / nb;
        const u32 b0 = block * nb;
        const u32 end = mn(b0 + nb, stop);
        const u32 b_begin = u - b0;
        const u32 b_end = end - b0;
        const u32 n_tile = block * 8u + wave;
        float f[8] = {};

        for (u32 b = b_begin; b < b_end; b++)
        {
            const u32 off = (row_m * nb + b) * 128u + h * 8u;
            const u32 k_base = b * 8u;
            v8i acc = {};
            v8i low = {};
#pragma unroll 1
            for (int half_b = 0; half_b < 2; half_b++)
            {
                const u32 k0 = k_base + (u32)(half_b * 4);
                const u32 off_h = off + (u32)(half_b * 64);
                typename TileReader<14>::Raw raw[4];
#pragma unroll
                for (int t = 0; t < 4; t++)
                    reader.load(n_tile, k0 + (u32)t, raw[t]);
#pragma unroll
                for (int t = 0; t < 4; t++)
                {
                    v2i w = reader.decode(raw[t]);
                    v2i a = *(const v2i*)((plane + (size_t)t * 16u) + off_h);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, true, a, acc, false);
                    if constexpr (Split)
                    {
                        if (use_split)
                        {
                            v2i z = *(const v2i*)((batch.x.lo + (size_t)t * 16u) + off_h);
                            low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, false, z, low, false);
                        }
                    }
                }
            }
            if constexpr (Split)
            {
                if (use_split)
                    acc = acc * 256 + low;
            }
            const u32 idx = row_m * nb + b;
            const float s = batch.x.sx[idx] * s_mult;
            const float c = correction[idx] * g.centre;
#pragma unroll
            for (int j = 0; j < 8; j++)
                f[j] += float(acc[j]) * s - c;
        }

        if (r < m)
        {
#pragma unroll
            for (int j = 0; j < 8; j++)
                part[r][wave * 16u + h * 8u + j] = f[j];
        }
        __syncthreads();
        const u32 first = (((u64)b0 + 1) * g.groups - 1) / units;
        const u32 last = (((u64)b0 + nb) * g.groups - 1) / units;
        if (merge(batch, g.base + block, group, first, last, part, ready))
        {
            const u32 col = block * 128u + lane * 4u;
            for (u32 row = wave; row < m; row += 8u)
            {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    v[j] = part[row][lane * 4u + j] * (g.unit * g.scale[col + j]);
                rotate<false>(v, g.signs, col);
                store_output(g.out, g.half, (size_t)row * g.blocks * 128u + col, v);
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
    bool tiled_plain8 = false;
    Weights(const Context& ctx, const Tensor& t, int marker) : src((const uint8_t*)t.data_ptr()), code(lookup(marker))
    {
        TORCH_CHECK(t.numel() > 0, "Empty FITQ2 weights");
        if (code.family == Family::plain8)
        {
            if (t.dim() == 3)
            {
                TORCH_CHECK(t.size(0) > 0 && t.size(1) > 0 && t.size(2) == 256,
                            "Expected plain8 [N,K] or tiled [tn,tk,256]");
                ctx.check(t, at::kByte, t.sizes(), 8);
                tn = t.size(0);
                tk = t.size(1);
                tiled_plain8 = true;
            }
            else
            {
                TORCH_CHECK(t.dim() == 2 && t.size(0) % 16 == 0 && t.size(1) % 16 == 0,
                            "Expected plain8 [N,K] or tiled [tn,tk,256]");
                ctx.check(t, at::kByte, t.sizes(), 8);
                tn = t.size(0) / 16;
                tk = t.size(1) / 16;
            }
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

struct GemvSchedule
{
    u32 groups;
    u32 slots;
};

GemvSchedule schedule_gemv_groups(Grp* grps, const double* cost, size_t size, double total, int k, u32 nb,
                                  u32 max_sk = 0, bool cap_small = false)
{
    // 256 groups fill all wave slots. Long K benefits from an extra
    // 128 groups. Small expert lists spend more time merging
    // than reading weights beyond 128 groups (8192 units of 256 bytes).
    const int target = k >= 16384 ? 384 : (total <= 2048 ? 128 : 256);
    u32 grp_sum = 0, slots = 0;
    for (size_t j = 0; j < size; j++)
    {
        auto& g = grps[j];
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
                if (ng > d && g.blocks % (ng - d) == 0)
                {
                    ng -= d;
                    break;
                }
            }
        }
        u32 sk_cap = (max_sk && (cap_small || g.blocks >= 16)) ? std::min(nb, max_sk) : nb;
        g.groups = std::min(ng, g.blocks * sk_cap);
        g.first = grp_sum;
        grp_sum += g.groups;
        g.base = slots;
        slots += g.blocks + g.groups;
    }
    return {grp_sum, slots};
}

void launch_gemv_bucket(const Batch& batch, int m, cudaStream_t stream)
{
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
    if (w.tiled_plain8)
    {
        out.copy_(src.narrow(0, n_offset / 16, out.size(1)).transpose(0, 1));
        return;
    }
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
        g.tiled_plain8 = w.tiled_plain8;
        // Very low rates are limited by decoder work rather than bytes.
        cost[j] = double(g.blocks) * batch.nb * (w.index == 15 ? 64 : std::max(w.code.words(), 14));
        total += cost[j];
    }
    const auto sched = schedule_gemv_groups(batch.matrices, cost, size, total, k, batch.nb);
    batch.groups = sched.groups;
    const u32 slots = sched.slots;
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
    launch_gemv_bucket(batch, m, ctx.stream);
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
        a = r * r;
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
        in.load4(base, v);
        rotate<true>(v, is_sh ? sh_signs : in.signs, col);
        quant_store_block(v, abs_max4(v), id, lane, out);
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
// If sh_by_head=true: rows < sh_threshold use sh_signs (for grouped verify where shared sits at the head).
// Otherwise: rows with (row % slots_per_tok == top_k) use sh_signs.
__global__ void fitq2_act_rot_quant_kernel(const __half* __restrict__ g_buf, const __half* __restrict__ u_buf,
                                           const u32* __restrict__ signs, const u32* __restrict__ sh_signs,
                                           bool has_sh, u32 slots_per_tok, u32 top_k, Planes out, u32 rows,
                                           u32 interm, int act_type, float act_limit, bool gated,
                                           bool sh_by_head = false, u32 sh_threshold = 0)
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
    const bool use_sh = has_sh && (sh_by_head ? (row < sh_threshold) : (row % slots_per_tok == top_k));
    const u32* sgn = use_sh ? sh_signs : signs;
    rotate<true>(v, sgn, col);
    quant_store_block(v, abs_max4(v), id, lane, out);
#endif
}

// Deterministic zero-atomic reduction over routed (+ optional shared) slots into [num_tokens, h_out].
template <typename IdxT, bool Indirect, bool CheckValid>
__global__ void fitq2_moe_reduce_kernel(const float* __restrict__ out_slots,
                                        const IdxT* __restrict__ inv_order, float* __restrict__ out,
                                        u32 num_tokens, u32 slots_per_tok, u32 valid_slots, u32 h_out)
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
    for (u32 k = 0; k < slots_per_tok; k++)
    {
        u32 slot;
        if constexpr (Indirect)
            slot = (u32)inv_order[(size_t)t * slots_per_tok + k];
        else
            slot = t * slots_per_tok + k;
        if (!CheckValid || slot < valid_slots)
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
// IndirectIn=true: gate+up (optional dual projection), gathers pre-quantized input rows via token_sorted (fp16 out).
// IndirectIn=false: down projection on contiguous rows [r0..r0+rc), weights output by weight_sorted (fp32 out).
template <bool DualProj, bool IndirectIn, bool AllowSplit>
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
        store_output(dst, IndirectIn, (size_t)(r0 + m) * n_blocks * 128 + col, v);
    }
#endif
}

// Fused MoE verify prep kernel (bsz 2..16, E <= 512):
// - blockIdx.x == 0: groups routed experts on device (scheduling shared expert FIRST at tasks[0], rows [0..bsz))
//   and computes shared-expert sigmoid gate directly into w_sorted[0..bsz) with zero inter-WG race.
// - blockIdx.x >= 1: rotates and quantizes routed (+ optional shared) input planes into x_gu.
__global__ void fitq2_moe_prep_verify_kernel(Input in, const u32* __restrict__ sh_signs,
                                             const __half* __restrict__ sh_gate_w, Planes x_gu,
                                             const int64_t* __restrict__ sel_experts,
                                             const void* __restrict__ rw_ptr, bool rw_half,
                                             VerifyTask* __restrict__ tasks, u32* __restrict__ num_tasks,
                                             u32* __restrict__ tok_sorted, float* __restrict__ w_sorted,
                                             u32* __restrict__ inv_order, u32 bsz, u32 top_k, u32 num_experts,
                                             bool has_sh)
{
#if defined(__GFX12__)
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5;
    if (blockIdx.x > 0u)
    {
        const u32 nb = in.k / 128u;
        const u32 total_r = in.rows * nb;
        const u32 total_q = has_sh ? (2u * total_r) : total_r;
        const u32 id = (blockIdx.x - 1u) * 8u + warp;
        if (id >= total_q)
            return;
        const bool is_sh = has_sh && (id >= total_r);
        const u32 lid = is_sh ? (id - total_r) : id;
        const u32 row = lid / nb;
        const u32 b = lid % nb;
        const u32 col = b * 128u + lane * 4u;
        float v[4];
        in.load4((size_t)row * in.k + col, v);
        rotate<true>(v, is_sh ? sh_signs : in.signs, col);
        quant_store_block(v, abs_max4(v), id, lane, x_gu);
        return;
    }

    __shared__ u32 counts[512];
    __shared__ u32 cursor[512];
    __shared__ u32 w_cnt[16];
    __shared__ u32 w_act[16];
    for (u32 i = tid; i < num_experts; i += 256u)
        counts[i] = 0u;
    __syncthreads();

    const u32 routed_n = bsz * top_k;
    for (u32 i = tid; i < routed_n; i += 256u)
        atomicAdd(&counts[(u32)sel_experts[i]], 1u);
    __syncthreads();

    // Parallel 8-warp prefix scan over routed experts 0..num_experts-1 (<= 512).
    // Shared expert (if present) is scheduled FIRST at tasks[0], rows [0..bsz) to avoid tail-wave stalls.
    const u32 c0 = (tid < num_experts) ? counts[tid] : 0u;
    const u32 c1 = (tid + 256u < num_experts) ? counts[tid + 256u] : 0u;
    const u32 a0 = c0 ? 1u : 0u;
    const u32 a1 = c1 ? 1u : 0u;
    auto warp_scan = [](u32 v, u32 lane_id) {
        for (int st = 1; st < 32; st <<= 1)
        {
            u32 n = __shfl_up_sync(0xffffffffu, v, st);
            if (lane_id >= (u32)st)
                v += n;
        }
        return v;
    };
    const u32 sc0 = warp_scan(c0, lane), sa0 = warp_scan(a0, lane);
    const u32 sc1 = warp_scan(c1, lane), sa1 = warp_scan(a1, lane);
    if (lane == 31u)
    {
        w_cnt[warp] = sc0;
        w_act[warp] = sa0;
        w_cnt[8u + warp] = sc1;
        w_act[8u + warp] = sa1;
    }
    __syncthreads();
    if (tid == 0u)
    {
        u32 sum_c = has_sh ? bsz : 0u;
        u32 sum_a = has_sh ? 1u : 0u;
        if (has_sh)
            tasks[0] = {num_experts, 0u, bsz, 1u};
        for (int w = 0; w < 16; w++)
        {
            u32 tc = w_cnt[w], ta = w_act[w];
            w_cnt[w] = sum_c;
            w_act[w] = sum_a;
            sum_c += tc;
            sum_a += ta;
        }
        *num_tasks = sum_a;
    }
    __syncthreads();
    if (tid < num_experts)
    {
        const u32 off0 = w_cnt[warp] + sc0 - c0;
        cursor[tid] = off0;
        if (c0 > 0u)
            tasks[w_act[warp] + sa0 - 1u] = {tid, off0, c0, 0u};
    }
    if (tid + 256u < num_experts)
    {
        const u32 e1 = tid + 256u;
        const u32 off1 = w_cnt[8u + warp] + sc1 - c1;
        cursor[e1] = off1;
        if (c1 > 0u)
            tasks[w_act[8u + warp] + sa1 - 1u] = {e1, off1, c1, 0u};
    }
    __syncthreads();

    const u32 slots_per_tok = top_k + (has_sh ? 1u : 0u);
    for (u32 i = tid; i < routed_n; i += 256u)
    {
        const u32 b = i / top_k;
        const u32 k = i % top_k;
        const u32 e = (u32)sel_experts[i];
        const u32 dst = atomicAdd(&cursor[e], 1u);
        tok_sorted[dst] = b;
        w_sorted[dst] = rw_half ? __half2float(((const __half*)rw_ptr)[i]) : ((const float*)rw_ptr)[i];
        inv_order[b * slots_per_tok + k] = dst;
    }
    if (has_sh)
    {
        if (tid < bsz)
        {
            tok_sorted[tid] = bsz + tid; // shared-rotated input plane row
            inv_order[tid * slots_per_tok + top_k] = tid;
        }
        const bool w_aligned = (((uintptr_t)sh_gate_w & 7u) == 0u);
        for (u32 b = warp; b < bsz; b += 8u)
        {
            if (sh_gate_w)
            {
                float sum = 0.f;
                const size_t base = (size_t)b * in.k;
                for (u32 i = lane * 4u; i < in.k; i += 128u)
                {
                    float xv[4];
                    in.load4(base + i, xv);
                    if (w_aligned)
                    {
                        const uint2 raw_w = *(const uint2*)(sh_gate_w + i);
                        const __half2* wh2 = reinterpret_cast<const __half2*>(&raw_w);
                        const float2 wf0 = __half22float2(wh2[0]);
                        const float2 wf1 = __half22float2(wh2[1]);
                        sum += xv[0] * wf0.x + xv[1] * wf0.y + xv[2] * wf1.x + xv[3] * wf1.y;
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 4; j++)
                            sum += xv[j] * __half2float(sh_gate_w[i + j]);
                    }
                }
                for (int st = 1; st < 32; st *= 2)
                    sum += xrow(sum, st);
                if (!lane)
                    w_sorted[b] = 1.f / (1.f + expf(-sum));
            }
            else if (!lane)
            {
                w_sorted[b] = 1.f;
            }
        }
    }
#endif
}

#if defined(__GFX12__)
template <int I>
__device__ __forceinline__ v2i decode_expert_tile(const uint8_t* src, u32 n_blocks, u32 nb, u32 n_tile, u32 k_tile)
{
    const TileReader<I> reader(src, n_blocks * 8u, nb * 8u);
    return reader.read(n_tile, k_tile);
}

template <int... Is>
__device__ __forceinline__ v2i decode_expert_tile_any(const Fitq2ExpertDesc& d, u32 n_blocks, u32 nb, u32 n_tile,
                                                      u32 k_tile, std::integer_sequence<int, Is...>)
{
    v2i w = {};
    ((d.code == Is ? (void)(w = decode_expert_tile<Is>(d.src, n_blocks, nb, n_tile, k_tile)) : void()), ...);
    return w;
}

// 4-tile burst WMMA loop for hot expert codes: issues 4 independent tile loads per half K-block
// for maximum memory-level parallelism followed by unrolled decode + v_wmma_i32_16x16x16_iu8.
template <int CodeI, bool UseSplit>
__device__ __forceinline__ void verify_wmma_loop(const Fitq2ExpertDesc& d, const Planes& x, u32 n_blocks, u32 nb,
                                                 u32 b_begin, u32 b_end, u32 block, u32 row, u32 h, float (&f)[8])
{
    if (b_begin >= b_end)
        return;
    const u32 wave = threadIdx.x >> 5;
    const int8_t* plane = UseSplit ? x.hi : x.q8;
    const float* correction = UseSplit ? x.cb16 : x.cb8;
    const float s_mult = UseSplit ? 1.f : 256.f;
    const TileReader<CodeI> reader(d.src, n_blocks * 8u, nb * 8u);
    const u32 n_tile = block * 8u + wave;

    for (u32 b = b_begin; b < b_end; b++)
    {
        const u32 off = (row * nb + b) * 128u + h * 8u;
        const u32 k_base = b * 8u;
        v8i acc = {};
        v8i low = {};
#pragma unroll 1
        for (int half_b = 0; half_b < 2; half_b++)
        {
            const u32 k0 = k_base + (u32)(half_b * 4);
            const u32 off_h = off + (u32)(half_b * 64);
            typename TileReader<CodeI>::Raw raw[4];
#pragma unroll
            for (int t = 0; t < 4; t++)
                reader.load(n_tile, k0 + (u32)t, raw[t]);
#pragma unroll
            for (int t = 0; t < 4; t++)
            {
                v2i w = reader.decode(raw[t]);
                v2i a = *(const v2i*)((plane + (size_t)t * 16u) + off_h);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, true, a, acc, false);
                if constexpr (UseSplit)
                {
                    v2i z = *(const v2i*)((x.lo + (size_t)t * 16u) + off_h);
                    low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, false, z, low, false);
                }
            }
        }
        if constexpr (UseSplit)
            acc = acc * 256 + low;
        const u32 idx = row * nb + b;
        const float s = x.sx[idx] * s_mult;
        const float c = correction[idx] * d.centre;
#pragma unroll
        for (int j = 0; j < 8; j++)
            f[j] += float(acc[j]) * s - c;
    }
}

// Compact non-unrolled fallback covering all 16 FitQ 2.0 codes (instantiated ONCE per kernel -> zero spills, < 4 KB).
__device__ __forceinline__ void verify_wmma_loop_generic(const Fitq2ExpertDesc& d, const Planes& x, u32 n_blocks,
                                                         u32 nb, u32 b_begin, u32 b_end, u32 block, u32 row, u32 h,
                                                         float (&f)[8])
{
    const u32 wave = threadIdx.x >> 5;
    const u32 n_tile = block * 8u + wave;
    const bool use_split = d.split != 0u;
    const int8_t* plane = use_split ? x.hi : x.q8;
    const float* correction = use_split ? x.cb16 : x.cb8;
    const float s_mult = use_split ? 1.f : 256.f;
    for (u32 b = b_begin; b < b_end; b++)
    {
        const u32 off = (row * nb + b) * 128u + h * 8u;
        const u32 k_base = b * 8u;
        v8i acc = {};
        v8i low = {};
#pragma unroll 1
        for (int i = 0; i < 8; i++)
        {
            v2i w = decode_expert_tile_any(d, n_blocks, nb, n_tile, k_base + i, Codes{});
            v2i a = *(const v2i*)(plane + off + (u32)i * 16u);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, true, a, acc, false);
            if (use_split)
            {
                v2i z = *(const v2i*)(x.lo + off + (u32)i * 16u);
                low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, false, z, low, false);
            }
        }
        if (use_split)
            acc = acc * 256 + low;
        const u32 idx = row * nb + b;
        const float s = x.sx[idx] * s_mult;
        const float c = correction[idx] * d.centre;
#pragma unroll
        for (int j = 0; j < 8; j++)
            f[j] += float(acc[j]) * s - c;
    }
}

__device__ __forceinline__ void verify_wmma_dispatch(const Fitq2ExpertDesc& d, const Planes& x, u32 n_blocks, u32 nb,
                                                     u32 b_begin, u32 b_end, u32 block, u32 row, u32 h, float (&f)[8])
{
    if (!d.split)
    {
        if (d.code == 9)
            verify_wmma_loop<9, false>(d, x, n_blocks, nb, b_begin, b_end, block, row, h, f);
        else if (d.code == 11)
            verify_wmma_loop<11, false>(d, x, n_blocks, nb, b_begin, b_end, block, row, h, f);
        else
            verify_wmma_loop_generic(d, x, n_blocks, nb, b_begin, b_end, block, row, h, f);
    }
    else
    {
        if (d.code == 14)
            verify_wmma_loop<14, true>(d, x, n_blocks, nb, b_begin, b_end, block, row, h, f);
        else
            verify_wmma_loop_generic(d, x, n_blocks, nb, b_begin, b_end, block, row, h, f);
    }
}
#endif

// Single-tile (<=16 rows) expert-grouped WMMA kernel for DFlash2 verify & batched decode (2..16 tokens).
// Schedules tile_id outermost so tasks[0] (shared expert) launches in Wave 0 across all projections and splits.
// When SplitK2=true (gate+up only): splits K into 2 halves and writes raw unrotated FP32 partials for
// deterministic zero-atomic merge inside fitq2_verify_merge_act_rot_quant_kernel.
template <bool DualProj, bool IndirectIn, bool SplitK2 = false>
__global__ __launch_bounds__(256) void fitq2_moe_verify_wmma_kernel(
    const VerifyTask* __restrict__ tasks, const u32* __restrict__ num_tasks_ptr,
    const Fitq2ExpertDesc* __restrict__ primary_descs, const Fitq2ExpertDesc* __restrict__ second_descs,
    const Fitq2ExpertDesc* __restrict__ sh_primary, const Fitq2ExpertDesc* __restrict__ sh_second,
    const u32* __restrict__ tok_sorted, const float* __restrict__ w_sorted, Planes x, void* __restrict__ out_a,
    void* __restrict__ out_b, u32 n_blocks, u32 nb, u32 total_slots = 0u)
{
#if defined(__GFX12__)
    const u32 num_tasks = *num_tasks_ptr;
    const u32 per_sk = (DualProj ? 2u : 1u) * n_blocks;
    const u32 per_task = (SplitK2 ? 2u : 1u) * per_sk;
    const u32 total_groups = num_tasks * per_task;
    if (blockIdx.x >= total_groups)
        return;

    const u32 tile_id = blockIdx.x / per_task;
    const u32 rem = blockIdx.x % per_task;
    u32 sk = 0u;
    u32 rem2 = rem;
    if constexpr (SplitK2)
    {
        sk = rem / per_sk;
        rem2 = rem % per_sk;
    }
    const bool is_second = DualProj && (rem2 >= n_blocks);
    const u32 block = is_second ? (rem2 - n_blocks) : rem2;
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

    const u32 lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    const u32 r = lane & 15u, h = lane >> 4;
    const u32 local_m = mn(r, rc - 1u);
    const u32 row = IndirectIn ? sm_tok[local_m] : (r0 + local_m);
    const u32 b_begin = SplitK2 ? (sk ? (nb >> 1) : 0u) : 0u;
    const u32 b_end = SplitK2 ? (sk ? nb : (nb >> 1)) : nb;

    float f[8] = {};
    verify_wmma_dispatch(d, x, n_blocks, nb, b_begin, b_end, block, row, h, f);

    __shared__ float part[16][128];
    if (r < rc)
    {
#pragma unroll
        for (int j = 0; j < 8; j++)
            part[r][wave * 16u + h * 8u + j] = f[j];
    }
    __syncthreads();

    const u32 col = block * 128u + lane * 4u;
    void* dst = is_second ? out_b : out_a;
    if constexpr (SplitK2)
    {
        for (u32 m = wave; m < rc; m += 8u)
        {
            const size_t row_idx = (size_t)sk * total_slots + (r0 + m);
            *(float4*)((float*)dst + row_idx * n_blocks * 128u + col) = ((const float4*)part[m])[lane];
        }
    }
    else
    {
        for (u32 m = wave; m < rc; m += 8u)
        {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                v[j] = part[m][lane * 4u + j] * (d.unit * d.scale[col + j]);
            rotate<false>(v, d.signs, col);
            if constexpr (!IndirectIn)
            {
                float rw = w_sorted[r0 + m];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    v[j] *= rw;
            }
            store_output(dst, IndirectIn, (size_t)(r0 + m) * n_blocks * 128u + col, v);
        }
    }
#endif
}

// Deterministic split_k=2 merge + output scale/Had128 + FP16 parity round + gated activation + down-input Had128/quant.
// Halves Hadamard epilogue work vs merging after rotation and matches SK=1/R=1 FP16 gate/up inputs with zero atomics.
__global__ __launch_bounds__(256) void fitq2_verify_merge_act_rot_quant_kernel(
    const VerifyTask* __restrict__ tasks, const u32* __restrict__ num_tasks_ptr,
    const Fitq2ExpertDesc* __restrict__ gate_descs, const Fitq2ExpertDesc* __restrict__ up_descs,
    const Fitq2ExpertDesc* __restrict__ sh_gate, const Fitq2ExpertDesc* __restrict__ sh_up,
    const float* __restrict__ g_part, const float* __restrict__ u_part,
    const u32* __restrict__ sgn_down, const u32* __restrict__ sgn_sh_down, Planes x_d,
    u32 total_slots, u32 n_blocks, int act_type, float act_limit)
{
#if defined(__GFX12__)
    const u32 num_tasks = *num_tasks_ptr;
    if (blockIdx.x >= num_tasks * n_blocks)
        return;

    const u32 tile_id = blockIdx.x / n_blocks;
    const u32 block = blockIdx.x % n_blocks;
    const VerifyTask task = tasks[tile_id];
    const u32 rc = task.row_count;
    const u32 r0 = task.row_start;
    const u32 lane = threadIdx.x & 31u;
    const u32 wave = threadIdx.x >> 5;
    if (wave >= rc)
        return;

    const Fitq2ExpertDesc dg = task.is_shared ? sh_gate[0] : gate_descs[task.expert];
    const Fitq2ExpertDesc du = task.is_shared ? sh_up[0] : up_descs[task.expert];
    const u32* sgn_d = task.is_shared ? sgn_sh_down : sgn_down;
    const u32 interm = n_blocks * 128u;
    const u32 col = block * 128u + lane * 4u;

    float gs[4], us[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
    {
        gs[j] = dg.unit * dg.scale[col + j];
        us[j] = du.unit * du.scale[col + j];
    }

    for (u32 m = wave; m < rc; m += 8u)
    {
        const u32 slot = r0 + m;
        const size_t off0 = (size_t)slot * interm + col;
        const size_t off1 = (size_t)(total_slots + slot) * interm + col;
        const float4 g0 = *(const float4*)(g_part + off0);
        const float4 g1 = *(const float4*)(g_part + off1);
        const float4 u0 = *(const float4*)(u_part + off0);
        const float4 u1 = *(const float4*)(u_part + off1);
        float vg[4] = {(g0.x + g1.x) * gs[0], (g0.y + g1.y) * gs[1],
                       (g0.z + g1.z) * gs[2], (g0.w + g1.w) * gs[3]};
        float vu[4] = {(u0.x + u1.x) * us[0], (u0.y + u1.y) * us[1],
                       (u0.z + u1.z) * us[2], (u0.w + u1.w) * us[3]};
        rotate<false>(vg, dg.signs, col);
        rotate<false>(vu, du.signs, col);
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            vg[j] = __half2float(__float2half_rn(vg[j]));
            vu[j] = __half2float(__float2half_rn(vu[j]));
        }
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            v[j] = eval_gated_act(vg[j], vu[j], act_type, act_limit, true);
        rotate<true>(v, sgn_d, col);
        quant_store_block(v, abs_max4(v), slot * n_blocks + block, lane, x_d);
    }
#endif
}

struct MoeScratch
{
    uint64_t epoch = 1;
    Tensor hi_gu, lo_gu, q8_gu, sx_gu, cb16_gu, cb8_gu;
    Tensor g_buf, u_buf;
    Tensor hi_d, lo_d, q8_d, sx_d, cb16_d, cb8_d;
    Tensor out_slots;
    Tensor parts, counts;
    Tensor tasks, num_tiles;
    Tensor sh_scale;
    Tensor v_tasks, v_tok, v_w, v_inv, v_gu_parts;
    Tensor gemv_parts, gemv_counts;
    int64_t gu_mk = 0, gu_mb = 0, act_mi = 0, d_mb = 0, out_mh = 0, parts_elems = 0, counts_slots = 0, task_cap = 0;
    int64_t gemv_parts_elems = 0, gemv_counts_slots = 0, sh_scale_cap = 0;
    int64_t v_task_cap = 0, v_slot_cap = 0, v_gu_parts_elems = 0;

    Planes ensure_gu(const at::TensorOptions& opt, int64_t rows, int64_t k)
    {
        int64_t mk = rows * k, mb = rows * (k / 128);
        if (gu_mk < mk)
        {
            hi_gu = at::empty({mk}, opt.dtype(at::kChar));
            lo_gu = at::empty({mk}, opt.dtype(at::kByte));
            q8_gu = at::empty({mk}, opt.dtype(at::kChar));
            gu_mk = mk;
            epoch++;
        }
        if (gu_mb < mb)
        {
            sx_gu = at::empty({mb}, opt.dtype(at::kFloat));
            cb16_gu = at::empty({mb}, opt.dtype(at::kFloat));
            cb8_gu = at::empty({mb}, opt.dtype(at::kFloat));
            gu_mb = mb;
            epoch++;
        }
        return {hi_gu.data_ptr<int8_t>(), lo_gu.data_ptr<uint8_t>(), q8_gu.data_ptr<int8_t>(),
                sx_gu.data_ptr<float>(),  cb16_gu.data_ptr<float>(), cb8_gu.data_ptr<float>()};
    }

    Planes ensure_down(const at::TensorOptions& opt, int64_t slots, int64_t interm)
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
            epoch++;
        }
        if (d_mb < mb)
        {
            sx_d = at::empty({mb}, opt.dtype(at::kFloat));
            cb16_d = at::empty({mb}, opt.dtype(at::kFloat));
            cb8_d = at::empty({mb}, opt.dtype(at::kFloat));
            d_mb = mb;
            epoch++;
        }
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
            epoch++;
        }
    }

    void ensure_merge(const at::TensorOptions& opt, int64_t out_blocks, int64_t split_k)
    {
        int64_t elems = out_blocks * split_k * 128;
        if (parts_elems < elems)
        {
            parts = at::empty({elems}, opt.dtype(at::kFloat));
            parts_elems = elems;
            epoch++;
        }
        if (counts_slots < out_blocks)
        {
            counts = at::zeros({out_blocks}, opt.dtype(at::kInt));
            counts_slots = out_blocks;
            epoch++;
        }
    }

    void ensure_tasks(const at::TensorOptions& opt, int64_t max_tiles)
    {
        if (task_cap < max_tiles)
        {
            tasks = at::empty({max_tiles * (int64_t)sizeof(TileTask)}, opt.dtype(at::kByte));
            task_cap = max_tiles;
            epoch++;
        }
        if (!num_tiles.defined())
        {
            num_tiles = at::empty({1}, opt.dtype(at::kInt));
            epoch++;
        }
    }

    float* ensure_sh_scale(const at::TensorOptions& opt, int64_t n)
    {
        if (sh_scale_cap < n)
        {
            sh_scale = at::empty({n}, opt.dtype(at::kFloat));
            sh_scale_cap = n;
            epoch++;
        }
        return sh_scale.data_ptr<float>();
    }

    void ensure_verify(const at::TensorOptions& opt, int64_t max_tasks, int64_t max_slots)
    {
        if (v_task_cap < max_tasks)
        {
            v_tasks = at::empty({max_tasks * (int64_t)sizeof(VerifyTask)}, opt.dtype(at::kByte));
            v_task_cap = max_tasks;
            epoch++;
        }
        if (!num_tiles.defined())
        {
            num_tiles = at::empty({1}, opt.dtype(at::kInt));
            epoch++;
        }
        if (v_slot_cap < max_slots)
        {
            v_tok = at::empty({max_slots}, opt.dtype(at::kInt));
            v_w = at::empty({max_slots}, opt.dtype(at::kFloat));
            v_inv = at::empty({max_slots}, opt.dtype(at::kInt));
            v_slot_cap = max_slots;
            epoch++;
        }
    }

    float* ensure_verify_gu_parts(const at::TensorOptions& opt, int64_t slots, int64_t interm)
    {
        int64_t elems = 4 * slots * interm;
        if (v_gu_parts_elems < elems)
        {
            v_gu_parts = at::empty({elems}, opt.dtype(at::kFloat));
            v_gu_parts_elems = elems;
            epoch++;
        }
        return v_gu_parts.data_ptr<float>();
    }

    void ensure_gemv(const at::TensorOptions& opt, int64_t slots, int64_t m)
    {
        int64_t elems = slots * m * 128;
        if (gemv_parts_elems < elems)
        {
            gemv_parts = at::empty({elems}, opt.dtype(at::kFloat));
            gemv_parts_elems = elems;
            epoch++;
        }
        if (gemv_counts_slots < slots)
        {
            gemv_counts = at::zeros({slots}, opt.dtype(at::kInt));
            gemv_counts_slots = slots;
            epoch++;
        }
    }
};

MoeScratch& moe_scratch(int dev_idx)
{
    static MoeScratch pool[16];
    TORCH_CHECK(dev_idx >= 0 && dev_idx < 16, "Unsupported GPU device index");
    return pool[dev_idx];
}

int fitq2_moe_verify_sk()
{
    static const int val = []() {
        const char* s = std::getenv("EXL3_FITQ2_MOE_VERIFY_SK");
        if (s && s[0])
            return std::atoi(s) == 1 ? 1 : 2;
        return 2;
    }();
    return val;
}
} // namespace

uint64_t fitq2_moe_scratch_epoch(int device)
{
    return moe_scratch(device).epoch;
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
        TORCH_CHECK(!w.tiled_plain8, "Expert tables require 2D plain8 or packed FitQ2 streams");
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
    Planes x_d = sc.ensure_down(opt, slots, interm);

    const u32 nb_in = k_in / 128;
    const u32 n_blocks_i = interm / 128;
    const u32 n_blocks_h = h_out / 128;
    const u32 nb_d = interm / 128;
    const auto* gate_ptr = gated ? (const Fitq2ExpertDesc*)gate_table->data_ptr() : nullptr;
    const auto* up_ptr = (const Fitq2ExpertDesc*)up_table.data_ptr();
    const auto* down_ptr = (const Fitq2ExpertDesc*)down_table.data_ptr();
    const int64_t* sel_ptr = selected_experts.data_ptr<int64_t>();

    // Multi-token path (bsz 2..16, E <= 512): fuse input quant + GPU expert grouping (shared expert FIRST)
    // and run deterministic split_k=2 gate+up merged directly into activation + down-input quant.
    if (bsz >= 2 && num_experts <= 512)
    {
        const int max_tasks = std::min(bsz * top_k, num_experts) + (has_sh ? 1 : 0);
        sc.ensure_verify(opt, max_tasks, slots);
        sc.ensure_out(opt, slots, h_out);

        const u32 q_waves = (u32)((has_sh ? 2 : 1) * bsz) * nb_in;
        const u32 q_blocks = (q_waves + 7u) / 8u;
        fitq2_moe_prep_verify_kernel<<<fitq2_pad_grid((int)(1u + q_blocks), 8), 256, 0, ctx.stream>>>(
            in, sgn_sh_gu, sh_gate_w_ptr, x_gu, sel_ptr, routing_weights.data_ptr(),
            routing_weights.scalar_type() == at::kHalf, (VerifyTask*)sc.v_tasks.data_ptr(),
            (u32*)sc.num_tiles.data_ptr(), (u32*)sc.v_tok.data_ptr(), sc.v_w.data_ptr<float>(),
            (u32*)sc.v_inv.data_ptr(), (u32)bsz, (u32)top_k, (u32)num_experts, has_sh);

        const bool use_sk2 = gated && (nb_in >= 8u) && ((nb_in & 1u) == 0u) && (fitq2_moe_verify_sk() == 2);

        if (use_sk2)
        {
            float* gu_parts = sc.ensure_verify_gu_parts(opt, slots, interm);
            float* g_part = gu_parts;
            float* u_part = gu_parts + (size_t)2 * slots * interm;
            const u32 gu_grid = (u32)(4 * max_tasks) * n_blocks_i;
            fitq2_moe_verify_wmma_kernel<true, true, true><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), gate_ptr, up_ptr,
                sh_gate_ptr, sh_up_ptr, (const u32*)sc.v_tok.data_ptr(), nullptr, x_gu, g_part, u_part, n_blocks_i,
                nb_in, (u32)slots);

            const u32 merge_grid = (u32)max_tasks * n_blocks_i;
            fitq2_verify_merge_act_rot_quant_kernel<<<fitq2_pad_grid(merge_grid, 8), 256, 0, ctx.stream>>>(
                (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), gate_ptr, up_ptr,
                sh_gate_ptr, sh_up_ptr, g_part, u_part, sgn_down, sgn_sh_down, x_d, (u32)slots, n_blocks_i,
                act_type, act_limit);
        }
        else
        {
            if (gated)
            {
                const u32 gu_grid = (u32)(2 * max_tasks) * n_blocks_i;
                fitq2_moe_verify_wmma_kernel<true, true, false><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                    (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), gate_ptr, up_ptr,
                    sh_gate_ptr, sh_up_ptr, (const u32*)sc.v_tok.data_ptr(), nullptr, x_gu, sc.g_buf.data_ptr(),
                    sc.u_buf.data_ptr(), n_blocks_i, nb_in);
            }
            else
            {
                const u32 gu_grid = (u32)max_tasks * n_blocks_i;
                fitq2_moe_verify_wmma_kernel<false, true, false><<<fitq2_pad_grid(gu_grid, 8), 256, 0, ctx.stream>>>(
                    (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), up_ptr, nullptr,
                    sh_up_ptr, nullptr, (const u32*)sc.v_tok.data_ptr(), nullptr, x_gu, sc.u_buf.data_ptr(), nullptr,
                    n_blocks_i, nb_in);
            }

            const u32 act_waves = (u32)slots * n_blocks_i;
            fitq2_act_rot_quant_kernel<<<fitq2_pad_grid((act_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
                (const __half*)sc.g_buf.data_ptr(), (const __half*)sc.u_buf.data_ptr(), sgn_down, sgn_sh_down, has_sh,
                slots_per_tok, top_k, x_d, slots, interm, act_type, act_limit, gated, true, (u32)bsz);
        }

        const u32 dn_grid = (u32)max_tasks * n_blocks_h;
        fitq2_moe_verify_wmma_kernel<false, false, false><<<fitq2_pad_grid(dn_grid, 8), 256, 0, ctx.stream>>>(
            (const VerifyTask*)sc.v_tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), down_ptr, nullptr,
            sh_down_ptr, nullptr, nullptr, sc.v_w.data_ptr<float>(), x_d, sc.out_slots.data_ptr(), nullptr, n_blocks_h,
            nb_d);

        const u32 red_waves = (u32)bsz * n_blocks_h;
        fitq2_moe_reduce_kernel<u32, true, false><<<fitq2_pad_grid((red_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
            sc.out_slots.data_ptr<float>(), (const u32*)sc.v_inv.data_ptr(), out.data_ptr<float>(), (u32)bsz,
            (u32)slots_per_tok, 0u, h_out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    float* sh_scale_ptr = has_sh ? sc.ensure_sh_scale(opt, bsz) : nullptr;
    sc.ensure_out(opt, slots, h_out);

    // 1. Rotate and quantize input (plus shared rotation & sigmoid gate if fused).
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
    fitq2_moe_reduce_kernel<u32, false, false><<<fitq2_pad_grid((red_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        sc.out_slots.data_ptr<float>(), nullptr, out.data_ptr<float>(), (u32)bsz, (u32)slots_per_tok, 0u, h_out);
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
    Planes x_d = sc.ensure_down(opt, total_a, interm);
    sc.ensure_out(opt, total_a, h_out);
    const int64_t max_tiles = total_a / 64 + std::min<int64_t>(total_a, num_experts);
    sc.ensure_tasks(opt, max_tiles);

    // 1. Plan 64-row expert tiles on GPU (zero host sync) and quantize x once.
    fitq2_moe_plan_tiles_kernel<<<1, 256, 0, ctx.stream>>>(
        expert_offsets.data_ptr<int64_t>(), (TileTask*)sc.tasks.data_ptr(), (u32*)sc.num_tiles.data_ptr(),
        (u32)num_experts);
    quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, ctx.stream>>>(in, x_gu);

    auto launch_grouped = [&](auto dual_tag, auto indirect_tag, bool allow_split, u32 grid,
                              const Fitq2ExpertDesc* p0, const Fitq2ExpertDesc* p1,
                              const int64_t* tok, const void* w_ptr, bool w_half, Planes px,
                              void* oa, void* ob, u32 n_blk, u32 nb_k)
    {
        auto run = [&](auto split_tag)
        {
            fitq2_moe_grouped_wmma_kernel<decltype(dual_tag)::value, decltype(indirect_tag)::value,
                                          decltype(split_tag)::value>
                <<<fitq2_pad_grid(grid, 8), 256, 0, ctx.stream>>>(
                    (const TileTask*)sc.tasks.data_ptr(), (const u32*)sc.num_tiles.data_ptr(), p0, p1, tok, w_ptr,
                    w_half, px, oa, ob, n_blk, nb_k);
        };
        if (allow_split)
            run(std::true_type{});
        else
            run(std::false_type{});
    };

    // 2. Grouped gate + up WMMA across all active experts in one launch.
    const u32 n_blocks_i = interm / 128;
    const u32 nb_in = k_in / 128;
    const auto* gate_ptr = gated ? (const Fitq2ExpertDesc*)gate_table->data_ptr() : nullptr;
    const auto* up_ptr = (const Fitq2ExpertDesc*)up_table.data_ptr();
    const auto* down_ptr = (const Fitq2ExpertDesc*)down_table.data_ptr();
    const u32 gu_grid = (u32)((gated ? 2 : 1) * max_tiles * n_blocks_i);
    if (gated)
        launch_grouped(std::true_type{}, std::true_type{}, allow_split_gu, gu_grid, gate_ptr, up_ptr,
                       token_sorted.data_ptr<int64_t>(), nullptr, false, x_gu, sc.g_buf.data_ptr(),
                       sc.u_buf.data_ptr(), n_blocks_i, nb_in);
    else
        launch_grouped(std::false_type{}, std::true_type{}, allow_split_gu, gu_grid, up_ptr, nullptr,
                       token_sorted.data_ptr<int64_t>(), nullptr, false, x_gu, sc.u_buf.data_ptr(), nullptr,
                       n_blocks_i, nb_in);

    // 3. Fused gated activation + Hadamard rotation + quantization for all routed assignments.
    const u32 act_waves = (u32)(total_a * n_blocks_i);
    fitq2_act_rot_quant_kernel<<<fitq2_pad_grid((act_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        (const __half*)sc.g_buf.data_ptr(), (const __half*)sc.u_buf.data_ptr(), sgn_down, nullptr, false, 1, 1, x_d,
        (u32)total_a, interm, act_type, act_limit, gated);

    // 4. Grouped weighted down WMMA across all active experts in one launch.
    const u32 n_blocks_h = h_out / 128;
    const u32 nb_d = interm / 128;
    const u32 dn_grid = (u32)(max_tiles * n_blocks_h);
    launch_grouped(std::false_type{}, std::false_type{}, allow_split_dn, dn_grid, down_ptr, nullptr, nullptr,
                   weight_sorted.data_ptr(), weight_sorted.scalar_type() == at::kHalf, x_d, sc.out_slots.data_ptr(),
                   nullptr, n_blocks_h, nb_d);

    // 5. Deterministic zero-atomic gather-reduce back into token order.
    const u32 red_waves = (u32)(m * n_blocks_h);
    fitq2_moe_reduce_kernel<int64_t, true, true><<<fitq2_pad_grid((red_waves + 7) / 8, 8), 256, 0, ctx.stream>>>(
        sc.out_slots.data_ptr<float>(), inv_order.data_ptr<int64_t>(), out.data_ptr<float>(), (u32)m, (u32)top_k,
        (u32)total_a, h_out);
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
    all_tiled_plain8 = true;
    all_fq6 = true;
    any_split = false;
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
        g.tiled_plain8 = w.tiled_plain8;
        all_tiled_plain8 &= w.tiled_plain8;
        all_fq6 &= (w.index == 14u);
        any_split |= split[j];
        cost[j] = double(g.blocks) * nb * (w.index == 15 ? 64 : std::max(w.code.words(), 14));
        total += cost[j];
        keep_refs.push_back(src[j]);
        keep_refs.push_back(scales[j]);
        keep_refs.push_back(signs[j]);
    }
    u32 total_blocks = 0;
    for (size_t j = 0; j < size; j++)
        total_blocks += grps[j].blocks;
    u32 max_sk = 4u;
    if (all_tiled_plain8)
    {
        max_sk = (total_blocks <= 4u) ? 16u : (total_blocks <= 16u ? 8u : 4u);
        if (const char* env = std::getenv("EXL3_FITQ2_PLAIN8_MAX_SK"))
        {
            int v = std::atoi(env);
            if (v > 0)
                max_sk = (u32)v;
        }
    }
    else if (all_fq6)
    {
        if (total_blocks >= 64u && k < 16384)
            max_sk = 1u;
        else if (total_blocks >= 32u)
            max_sk = 4u;
        else
            max_sk = 8u;
        if (const char* env = std::getenv("EXL3_FITQ2_FQ6_MAX_SK"))
        {
            int v = std::atoi(env);
            if (v > 0)
                max_sk = (u32)v;
        }
    }
    const auto sched =
        schedule_gemv_groups(grps, cost, size, total, k, (u32)nb, max_sk, all_tiled_plain8 || all_fq6);
    groups = (int)sched.groups;
    slots = (int)sched.slots;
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
    auto opt = x.options();
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    const bool capturing = (hipStreamIsCapturing(stream, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
    const bool fast_p8 = all_tiled_plain8 && m <= 16;
    const bool fast_fq6 = all_fq6 && m <= 16;
    Planes planes_x{};
    float* parts_ptr;
    int* counts_ptr;
    Tensor cap_hi, cap_lo, cap_q8, cap_sx, cap_cb16, cap_cb8, cap_parts, cap_counts;
    if (capturing)
    {
        cap_hi = at::empty({m, k}, opt.dtype(at::kChar));
        cap_lo = at::empty({m, k}, opt.dtype(at::kByte));
        cap_q8 = at::empty({m, k}, opt.dtype(at::kChar));
        cap_sx = at::empty({m, nb}, opt.dtype(at::kFloat));
        cap_cb16 = at::empty({m, nb}, opt.dtype(at::kFloat));
        cap_cb8 = at::empty({m, nb}, opt.dtype(at::kFloat));
        planes_x = {cap_hi.data_ptr<int8_t>(), cap_lo.data_ptr<uint8_t>(), cap_q8.data_ptr<int8_t>(),
                    cap_sx.data_ptr<float>(), cap_cb16.data_ptr<float>(), cap_cb8.data_ptr<float>()};
        cap_parts = at::empty({(int64_t)slots * m * 128}, opt.dtype(at::kFloat));
        cap_counts = at::zeros({slots}, opt.dtype(at::kInt));
        parts_ptr = cap_parts.data_ptr<float>();
        counts_ptr = cap_counts.data_ptr<int>();
    }
    else
    {
        auto& sc = moe_scratch(device_index);
        planes_x = sc.ensure_gu(opt, m, k);
        sc.ensure_gemv(opt, slots, m);
        parts_ptr = sc.gemv_parts.data_ptr<float>();
        counts_ptr = sc.gemv_counts.data_ptr<int>();
    }

    Input in{x.data_ptr(), (const u32*)sign_in_ptr, (u32)m, (u32)k, x.scalar_type() == at::kHalf};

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
    batch.parts = parts_ptr;
    batch.counts = counts_ptr;

    quant_blocks<<<fitq2_pad_grid((x.numel() + 1023) / 1024, 8), 256, 0, stream>>>(in, planes_x);
    if (fast_p8)
    {
        if (any_split)
            fitq2_plain8_tiled_gemv_wmma_kernel<true>
                <<<fitq2_pad_grid(batch.groups, 8), 256, 0, stream>>>(batch);
        else
            fitq2_plain8_tiled_gemv_wmma_kernel<false>
                <<<fitq2_pad_grid(batch.groups, 8), 256, 0, stream>>>(batch);
    }
    else if (fast_fq6)
    {
        if (any_split)
            fitq2_fq6_gemv_wmma_kernel<true>
                <<<fitq2_pad_grid(batch.groups, 8), 256, 0, stream>>>(batch);
        else
            fitq2_fq6_gemv_wmma_kernel<false>
                <<<fitq2_pad_grid(batch.groups, 8), 256, 0, stream>>>(batch);
    }
    else
    {
        launch_gemv_bucket(batch, m, stream);
    }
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

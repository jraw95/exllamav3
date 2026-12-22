#pragma once
#include "../quant/fitq2_decode.cuh"
#include <c10/cuda/CUDAException.h>

namespace fitq2
{
using u32 = uint32_t;
using u64 = uint64_t;

// Near full waves the following launch stalls. Cross the boundary with idle groups.
inline int fitq2_pad_grid(int real_groups, int waves_per_group)
{
    for (int limit : {2048, 4096, 6144})
    {
        int gap = limit - real_groups * waves_per_group;
        if (gap >= 0 && gap <= 16)
            return limit / waves_per_group + 1;
    }
    return real_groups;
}

// R9700 register residency ceiling for groups of eight waves.
template <class Kernel> inline int max_groups(Kernel kernel)
{
    hipFuncAttributes a{};
    C10_CUDA_CHECK(hipFuncGetAttributes(&a, (const void*)kernel));
    const int regs = std::max(24, (a.numRegs + 23) / 24 * 24);
    return 32 * (4 * std::min(16, 1536 / regs) / 8);
}

#if defined(__GFX12__)
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
#define FI __device__ __forceinline__
#define PIN(x) asm volatile("" : "+v"(x))

FI u32 phase_k0(int i)
{
    return i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u;
}
FI u32 phase_k1(int i)
{
    return i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// Lane (n = lane & 15, h = lane >> 4) decodes row n, inputs 8h .. 8h + 7 of a tile: exactly the 8 bytes that
// v_wmma_i32_16x16x16_iu8 wants from that lane. All plan entries are per-lane constants held in VGPRs.
template <int I, bool DPP> struct Lane
{
    static constexpr Fitq2CodeDesc c = FITQ2_CODE_TABLE[I];
    static constexpr int WC = c.coarse_words(), W = c.words(), J = c.V == 4 ? 2 : 1, F = c.fine_bits;
    static constexpr bool ONEW = c.kS == 8 && c.V == 4; // both windows end in the same word
    static constexpr bool B1 = c.V == 4 ? c.family != Family::q2 : c.family == Family::q2;
    static constexpr u32 MASK = 0xffffffffu >> (32 - c.L);
    u32 oa, ob, oc, sh[2], ka[2], kb[2], fo[3], fsa[2], fma[2], fsb[2], fmb[2], half;
    bool same;

    FI explicit Lane(int lane, int)
    {
        const int n = lane & 15, h = lane >> 4;
        const int t0 = c.V == 4 ? 4 * n + 2 * h : c.V == 8 ? 2 * n + h : n;
        half = h;
        same = true;
        for (int j = 0; j < J; ++j)
        {
            const int t = t0 + j, end = c.kS * (t + 1), w = (end - 1) / 32;
            if (j == 0)
            {
                ob = 4u * w;
                oa = 4u * (w ? w - 1 : WC - 1);
                oc = ob;
            }
            else
            {
                oc = 4u * w;
                same = oc == ob;
            }
            sh[j] = 32 * (w + 1) - end;
            ka[j] = phase_k0(t & 3);
            kb[j] = phase_k1(t & 3);
            PIN(sh[j]);
            PIN(ka[j]);
            PIN(kb[j]);
            if constexpr (F == 1)
            {
                fo[0] = 4u * (WC + n / 2);
                fsa[j] = t & 7;
                PIN(fsa[j]);
            }
            if constexpr (F == 2)
            {
                fo[0] = 4u * (WC + n);
                fsa[j] = 2 * (t & 3);
                PIN(fsa[j]);
            }
            if constexpr (F == 4)
            {
                fo[0] = 4u * (WC + 2 * n + h);
            }
            if constexpr (F == 3)
            {
                const int i0 = 4 * (n & 1) + 2 * h, g = 4 * (WC + n / 2 * 3);
                const bool s = i0 == 6;
                fo[0] = g + (s ? 0 : 2 * i0);
                fo[1] = g + (s ? 4 : 2 * i0);
                fo[2] = g + (s ? 8 : 2 * i0);
                fsa[j] = s ? (j ? 7 : 6) : 3 * j;
                fma[j] = s ? (j ? 0x01010101u : 0x03030303u) : 0x07070707u;
                fsb[j] = s ? (j ? 5 : 4) : 0;
                fmb[j] = s ? (j ? 0x06060606u : 0x04040404u) : 0u;
                PIN(fsa[j]);
                PIN(fma[j]);
                PIN(fsb[j]);
                PIN(fmb[j]);
            }
        }
        PIN(oa);
        PIN(ob);
        PIN(oc);
        PIN(half);
        for (int i = 0; i < (F == 3 ? 3 : F ? 1 : 0); ++i)
            PIN(fo[i]);
    }
    struct Raw
    {
        u32 a, b, c, f[3];
    };
    FI void load(const uint8_t* tile, Raw& r) const
    {
        if constexpr (!(DPP && ONEW))
            r.a = *(const u32*)(tile + oa);
        r.b = *(const u32*)(tile + ob);
        if constexpr (J == 2 && !ONEW)
            r.c = *(const u32*)(tile + oc);
        if constexpr (F)
            r.f[0] = *(const u32*)(tile + fo[0]);
        if constexpr (F == 3)
        {
            r.f[1] = *(const u32*)(tile + fo[1]);
            r.f[2] = *(const u32*)(tile + fo[2]);
        }
    }
    FI static u32 nib(u32 x) { return x & 0x0F0F0F0Fu; }
    FI v2i decode(const Raw& r) const
    {
        v2i out;
        u32 prev;
        if constexpr (DPP && ONEW)
            prev = __builtin_amdgcn_mov_dpp((int)r.b, 0x121, 15, 15, true); // row_ror:1 = the ring
        else
            prev = r.a;
        for (int j = 0; j < J; ++j)
        {
            const u32 hi = (j == 0 || ONEW) ? prev : (same ? r.a : r.b);
            const u32 lo = (j == 0 || ONEW) ? r.b : r.c;
            u32 x = __builtin_amdgcn_alignbit(hi, lo, sh[j]);
            if constexpr (c.L != 32)
                x &= MASK;
            u32 a = x * ka[j];
            if constexpr (c.V == 16)
            {
                if constexpr (c.family == Family::v16_tern)
                    a -= (a >> 1) & 0x55555555u;
                out[0] = (a >> (4 * half)) & 0x03030303u;
                out[1] = (a >> (4 * half + 2)) & 0x03030303u;
            }
            else if constexpr (c.family == Family::u4_v8)
            {
                out[0] = nib(a);
                out[1] = nib(a >> 4);
            }
            else if constexpr (c.V == 8)
            {
                const u32 b = x * kb[j];
                out[0] = nib(a) + nib(a >> 4);
                out[1] = nib(b) + nib(b >> 4);
            }
            else
            {
                u32 q = nib(a) + nib(a >> 4);
                if constexpr (B1)
                {
                    const u32 b = x * kb[j];
                    q += nib(b);
                    if constexpr (c.family == Family::q4)
                        q += nib(b >> 4);
                }
                if constexpr (c.sc == 4)
                    q <<= 2;
                if constexpr (c.sc == 3)
                    q += q << 1;
                if constexpr (F == 1)
                    q += ((r.f[0] >> fsa[j]) & 0x01010101u) << 3;
                if constexpr (F == 2)
                    q += ((r.f[0] >> fsa[j]) & 0x03030303u) << 2;
                if constexpr (F == 4)
                    q += (j ? (r.f[0] >> 2) & 0x3C3C3C3Cu : (r.f[0] << 2) & 0x3C3C3C3Cu);
                if constexpr (F == 3)
                {
                    const u32 f = ((r.f[j ? 1 : 0] >> fsa[j]) & fma[j]) | ((r.f[j ? 2 : 1] >> fsb[j]) & fmb[j]);
                    q += (f << 3) - f;
                }
                out[j] = q;
            }
        }
        return out;
    }
};
// 1-instruction-per-value butterfly: u = v + s*dpp(v); the pending sign s commutes with later stages and is folded
// into the final scale. row_xmask covers lane ^ 1,2,4,8, permlanex16 covers lane ^ 16.
FI float xrow(float v, int stage)
{
    int i = __float_as_int(v);
    switch (stage)
    {
    case 1:
        i = __builtin_amdgcn_mov_dpp(i, 0x161, 15, 15, true);
        break;
    case 2:
        i = __builtin_amdgcn_mov_dpp(i, 0x162, 15, 15, true);
        break;
    case 4:
        i = __builtin_amdgcn_mov_dpp(i, 0x164, 15, 15, true);
        break;
    case 8:
        i = __builtin_amdgcn_mov_dpp(i, 0x168, 15, 15, true);
        break;
    default:
        i = __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false);
    }
    return __int_as_float(i);
}
FI void had128(float (&v)[4], const float (&sg)[5])
{
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int s = 0; s < 5; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = __builtin_fmaf(xrow(v[i], 1 << s), sg[s], v[i]);
}

FI u32 mn(u32 a, u32 b)
{
    return a < b ? a : b;
}
struct Plain8Lane
{
    static constexpr int W = 64;
    struct Raw
    {
        v2i a;
    };
    u32 o;
    FI explicit Plain8Lane(int lane, int stride) : o((lane & 15) * stride + (lane >> 4) * 8) {}
    FI void load(const uint8_t* t, Raw& r) const { r.a = *(const v2i*)(t + o); }
    FI v2i decode(const Raw& r) const { return r.a; }
};
template <int I> struct LaneFor
{
    typedef Lane<I, true> T;
};
template <> struct LaneFor<15>
{
    typedef Plain8Lane T;
};
FI int lred(int v, bool mx)
{ // wave-wide sum / max
#pragma unroll
    for (int st = 1; st < 32; st *= 2)
    {
        const int o = __float_as_int(xrow(__int_as_float(v), st));
        v = mx ? (o > v ? o : v) : v + o;
    }
    return v;
}
#undef PIN
#undef FI

// Trellis tiles are K-major. plain8 has a full K stride between rows.
template <int I> struct TileReader
{
    using L = typename LaneFor<I>::T;
    L lane;
    const uint8_t* src;
    size_t tn, tk;
    __device__ TileReader(const uint8_t* src, u32 tn, u32 tk)
        : lane(threadIdx.x & 31, tk * 16), src(src), tn(tn), tk(tk)
    {
    }
    __device__ __forceinline__ v2i read(u32 n, u32 k) const
    {
        size_t offset = I == 15 ? (n * tk * 16 + k) * 16 : (k * tn + n) * L::W * 4;
        typename L::Raw raw;
        lane.load(src + offset, raw);
        return lane.decode(raw);
    }
};

template <bool Input> __device__ __forceinline__ void rotate(float (&v)[4], const u32* signs, u32 col)
{
    if (!signs)
        return;
    int lane = threadIdx.x & 31;
    u32 bits = signs[col / 32] >> (col % 32);
    float sg[5];
#pragma unroll
    for (int i = 0; i < 5; i++)
        sg[i] = (lane >> i & 1) ? -1.f : 1.f;
    float scale = (__popc(lane) & 1) ? -0.08838834764831845f : 0.08838834764831845f;
    if constexpr (Input)
    {
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (bits >> i & 1)
                v[i] = -v[i];
    }
    had128(v, sg);
#pragma unroll
    for (int i = 0; i < 4; i++)
        v[i] *= (!Input && (bits >> i & 1)) ? -scale : scale;
}

__device__ __forceinline__ void store_output(void* out, bool fp16, size_t offset, const float (&v)[4])
{
#pragma clang fp contract(off)
    if (fp16)
    {
        __half2 h[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        memcpy((__half*)out + offset, h, sizeof(h));
    }
    else
        *(float4*)((float*)out + offset) = make_float4(v[0], v[1], v[2], v[3]);
}
#endif
} // namespace fitq2

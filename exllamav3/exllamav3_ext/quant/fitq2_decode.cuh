#pragma once

#include <ATen/Tensor.h>
#include <cstdint>

namespace fitq2 {

enum class Family { v16_lin, v16_tern, u4_v8, q2, q3, q4, plain8 };

struct Fitq2CodeDesc
{
    int code_id;
    Family family;
    int V, L, kS, fine_bits, sc, delta;
    float centre;
    uint32_t unit_bits;

    __host__ __device__ constexpr int coarse_words() const { return V ? 8 * kS / V : 0; }
    __host__ __device__ constexpr int words() const { return coarse_words() + 8 * fine_bits; }
};

// Resolve the marker on the host and pass its descriptor by value to the kernel.
inline constexpr Fitq2CodeDesc FITQ2_CODE_TABLE[] = {
    {20050, Family::v16_lin,  16, 32,  8, 0, 1, 0,   1.5f, 0x3F40BFF2},
    {20075, Family::v16_tern, 16, 32, 12, 0, 1, 0,   1.0f, 0x3FA43882},
    {20100, Family::u4_v8,     8, 32,  8, 0, 1, 0,   7.5f, 0x3E56958A},
    {20125, Family::q2,        8, 32, 10, 0, 1, 0,  15.0f, 0x3E18AD25},
    {20150, Family::q2,        8, 32, 12, 0, 1, 0,  15.0f, 0x3E19EED5},
    {20175, Family::q2,        4, 32,  7, 0, 1, 0,  15.0f, 0x3E24ED9B},
    { 2020, Family::q3,        4, 32,  8, 0, 1, 0,  22.5f, 0x3E004030},
    {10325, Family::q3,        4, 32, 10, 0, 1, 0,  22.5f, 0x3E05617A},
    { 2030, Family::q2,        4, 32,  8, 1, 1, 8,  19.0f, 0x3E18A01C},
    {10235, Family::q2,        4, 24,  6, 2, 1, 4,  21.0f, 0x3E14F4B8},
    {    4, Family::q3,        4, 32,  8, 2, 1, 4,  28.5f, 0x3DF62ACF},
    {10345, Family::q3,        4, 32, 10, 2, 1, 4,  28.5f, 0x3DFCE181},
    { 1035, Family::q3,        4, 32,  8, 3, 4, 7, 114.5f, 0x3D073D59},
    {10355, Family::q3,        4, 24,  6, 4, 3, 4,  97.5f, 0x3D1DDC2B},
    { 1046, Family::q4,        4, 32,  8, 4, 3, 4, 120.0f, 0x3D116618},
    {    8, Family::plain8,    0,  0,  0, 0, 1, 0, 128.0f, 0x3F800000},
};

inline Fitq2CodeDesc lookup(int code_id)
{
    for (auto c : FITQ2_CODE_TABLE)
        if (c.code_id == code_id) return c;
    TORCH_CHECK(false, "Unknown FITQ 2.0 code_id ", code_id);
}

} // namespace fitq2

void fitq2_decode_tiles(at::Tensor streams, at::Tensor q_out, int code_id);
void fitq2_reconstruct_rotated(at::Tensor input, at::Tensor scales, at::Tensor out, int code_id, float unit_override);
void fitq2_reconstruct_rotated_fp16(at::Tensor input, at::Tensor scales, at::Tensor out, int code_id, float unit_override);

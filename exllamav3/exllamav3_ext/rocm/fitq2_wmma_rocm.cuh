#pragma once
#include <ATen/Tensor.h>
#include <optional>
#include <vector>

namespace fitq2
{
using at::Tensor;
using Tensors = std::vector<Tensor>;
using OptionalTensor = std::optional<Tensor>;

void fitq2_decode_u8_slice(Tensor src, Tensor out, int code_id, int n_offset);
void fitq2_rot_quant_decode(Tensor x, Tensor signs, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16,
                            Tensor cb8);
// Optional workspace is private to the stream. Supply zeroed int32 counts
// (reset on completion) and float parts with 128*M elements per count.
// sum(N/128) + 512 counts suffice for a batch of up to 16 matrices.
void fitq2_gemv_wmma(const Tensors& src, const Tensors& scales, const Tensors& signs, const std::vector<int>& codes,
                     const std::vector<float>& units, Tensor hi, Tensor lo, Tensor q8, Tensor sx, Tensor cb16,
                     Tensor cb8, const Tensors& y, const std::vector<bool>& split, OptionalTensor parts,
                     OptionalTensor counts);
// Both activation planes have shape [ceil(M/16), K/16, 256]. hb lists
// distinct 128-column block indices in [0,K/128). cs is sum(q), before centering.
void fitq2_rot_quant_tile_i8(Tensor x, Tensor signs, Tensor tile, Tensor sx, Tensor cs, OptionalTensor high,
                             OptionalTensor hb);
void fitq2_igemm_tiled(Tensor w, Tensor x, Tensor sx, Tensor cs, Tensor scales, Tensor signs, Tensor y, float unit,
                       float centre, OptionalTensor high, OptionalTensor hb);
} // namespace fitq2

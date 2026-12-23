#pragma once

// Pipeline: ffn/1_intermediate — the FFN's FC1 projection.
//
//   Y_inter = LN1_out · W_inter   (no bias — bias_add is a separate stage)
//
// Single-W matmul_ptct wrapper, structurally symmetric to
// pipeline::self_output_projection but with H_out = 3072 (4× the output
// ciphertexts).

#include "ckks_context.cuh"
#include "codec.cuh"    // Tensor = std::vector<PhantomCiphertext>
#include "matmul_ptct.cuh"   // blocks::DevWeight (resident plain-weight variant)

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Compute Y_inter = input · W_inter (no bias).
//
//   ctx       : shared CKKS context
//   input     : `H_in` column-packed ciphertexts (= 768 for BERT-base,
//               = LN1's output after ln1). All must share level + scale.
//   W_inter   : flat row-major `[H_in × H_out]` plain matrix, e.g.
//               bert_base/layer0/W_inter.npy after bert_weights.py (`.T` applied).
//   H_out     : output column count (typically 3072 for BERT-base FFN).
//
// Output: `H_out` column-packed ciphertexts at level = input.level − 1,
// scale = input.scale.
//
// Throws if input.empty() or W_inter.size() != input.size() * H_out.
Tensor ffn_intermediate(
    CkksContext&                ctx,
    const Tensor&               input,
    const std::vector<double>&  W_inter,
    std::size_t                 H_out = 3072);

// Resident-weight variant: W_inter is a VRAM-resident DevWeight (pre-folded
// ×1/64 for the THOR GELU input contract). Same output as the host overload.
Tensor ffn_intermediate(
    CkksContext&                ctx,
    const Tensor&               input,
    const blocks::DevWeight&    W_inter,
    std::size_t                 H_out = 3072);

}  // namespace obelisk::pipeline

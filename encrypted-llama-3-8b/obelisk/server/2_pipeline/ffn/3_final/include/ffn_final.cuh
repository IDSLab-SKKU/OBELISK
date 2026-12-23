#pragma once

// Pipeline: ffn/3_final — FFN's FC2, the W_outer Pt-Ct projection applied to
// the (clipped + activated) intermediate representation.
//
//   Y_outer = GELU(Inter) · W_outer   (no bias — bias_add is a separate stage)
//
// Thin orchestrator over `blocks::matmul_ptct`; mirror of ffn_intermediate
// (H_in/H_out swapped: 3072 → 768 instead of 768 → 3072).

#include "ckks_context.cuh"
#include "codec.cuh"    // Tensor = std::vector<PhantomCiphertext>
#include "matmul_ptct.cuh"   // blocks::DevWeight (resident plain-weight variant)

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Compute Y_outer = input · W_outer (no bias).
//
//   ctx       : shared CKKS context
//   input     : `H_in` column-packed ciphertexts (= 3072 for BERT-base, post
//               gelu of intermediate). All must share level + scale.
//   W_outer   : flat row-major `[H_in × H_out]` plain matrix, e.g.
//               bert_base/layer0/W_outer.npy (bert_weights.py applies the .T).
//   H_out     : output column count (typically 768 for BERT).
//
// Output: `H_out` column-packed ciphertexts at level = input.level − 1,
// scale = input.scale.
//
// Throws if input.empty() or W_outer.size() != input.size() * H_out.
Tensor ffn_final(
    CkksContext&                ctx,
    const Tensor&               input,
    const std::vector<double>&  W_outer,
    std::size_t                 H_out);

// Resident-weight variant: W_outer is a VRAM-resident DevWeight. Same output.
Tensor ffn_final(
    CkksContext&                ctx,
    const Tensor&               input,
    const blocks::DevWeight&    W_outer,
    std::size_t                 H_out);

}  // namespace obelisk::pipeline

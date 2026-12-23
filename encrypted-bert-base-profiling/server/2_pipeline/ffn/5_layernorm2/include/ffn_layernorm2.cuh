#pragma once

// Pipeline: ffn/5_layernorm2 — FFN sub-layer LayerNorm (Add & Norm).
//
//   LN2 = LayerNorm(ResFFN, γ, β, ε) over the hidden axis (768) per token.
//
// Input ResFFN arrives at L=2 (from ffn/4_residual_addition). Delegates to the
// `bert_ln2_l2` block — the L=2-entry, u_i-BTS structure (mean-center BEFORE the
// BTS) per the LN2 depth table. The result feeds the next layer's
// attention. Mirror of attention/8_layernorm1 (which wraps bert_ln_l16 for the
// L=16-entry LN1); distinct `ffn_` symbol + the L=2-entry block.

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Apply LayerNorm 2 over the hidden axis (L=2 entry).
//
//   ctx    : shared CKKS context
//   bts    : pre-constructed Bts engine (770 calls inside the block)
//   input  : `[B,S,H]` column-packed ResFFN (768 ct) at L=2, scale=canonical
//   gamma  : `[H]` plain LN2 weight,  beta : `[H]` plain LN2 bias
//   eps    : LN epsilon (BERT default 1e-12)
//
// Output: `[B,S,H]` Tensor at the block's output level, scale=canonical.
Tensor ffn_layernorm2(CkksContext&               ctx,
                      Bts&                       bts,
                      Tensor                     input,
                      const std::vector<double>& gamma,
                      const std::vector<double>& beta,
                      double                     eps = 1e-12,
                      bool                       fuse_affine = true);

}  // namespace obelisk::pipeline

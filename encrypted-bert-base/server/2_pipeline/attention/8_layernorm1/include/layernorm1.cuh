#pragma once

// Pipeline: attention/8_layernorm1 — BERT LayerNorm 1 (post-attention).
//
//   LN1 = LayerNorm(ResAttn, γ, β, ε=1e-12)
//        = (ResAttn − mean) / √(var + ε) · γ + β
//
// Operates over the hidden axis (768) per token. Input ResAttn is the
// post-residual + bootstrapped tensor at L=L_post_bts (typ. 16). Output is
// the normalized tensor at a lower level — the actual output L depends on
// the underlying block's invsqrt + Newton depth.
//
// Implementation: delegates to the `bert_ln_l16` block — input L=16,
// 2 partial BTS, output L=14, γ fused into r before final mul. Matches
// the design table LN1 & LN2 step (16 → 14). LN1 vs LN2 differ only in
// the (γ, β) weights they consume; the per-token LN math is identical
// (sample variance with N divisor, BERT eps 1e-12).

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Apply LayerNorm 1 over the hidden axis.
//
//   ctx    : shared CKKS context
//   bts    : preconstructed Bts engine (one BTS call inside the LN block)
//   input  : `[B, S, H]` column-packed Tensor (768 ct), level ≥ block min,
//            scale = canonical
//   gamma  : `[H]` plain LN1 weight (per-hidden)
//   beta   : `[H]` plain LN1 bias   (per-hidden)
//   eps    : LN epsilon (BERT default 1e-12)
//
// Output: `[B, S, H]` Tensor at the block's output level.
Tensor layernorm1(CkksContext&               ctx,
                  Bts&                       bts,
                  Tensor                     input,
                  const std::vector<double>& gamma,
                  const std::vector<double>& beta,
                  double                     eps = 1e-12);

}  // namespace obelisk::pipeline

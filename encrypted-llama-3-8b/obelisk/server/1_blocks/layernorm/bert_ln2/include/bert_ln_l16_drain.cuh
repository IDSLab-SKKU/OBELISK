#pragma once

// Block: bert_ln_l16_drain — EXPERIMENTAL variant of bert_ln_l16.
//
// Same I/O contract as bert_ln_l16 (input L=16, output L=14, 2 partial BTS),
// but implements the "drain-before-square + single invsqrt" depth
// table (LN1 depth diagram) instead of the production
// high-level-square + split-invsqrt design.
//
// The ONE thing this variant changes vs bert_ln_l16:
//   * variance branch squares a DRAINED copy of u (at L=3) instead of at
//     L=15  → the 768 ct·ct + relin run ~5× cheaper (key-switch cost scales
//     with level).
//   * because the pre-BTS level budget is spent draining (not on Newton),
//     the inverse-sqrt is a SINGLE post-BTS stage (init + 4 Newton ≈ 5
//     refinement steps) rather than the baseline's 3N + 4N = 7 Newton split.
//
// Everything else (mean centering via ave=S/H, the affine init constants,
// γ-fused final mul) is kept BYTE-IDENTICAL to bert_ln_l16 so an A/B
// measurement isolates exactly the drain + single-invsqrt change.
//
// Level diagram (input L=16, output L=14) — design table:
//
//   step                              before  after  cost
//   1. S = Σ_h x_h                     16 →   16    free (adds)
//   2. ave = (1/H) · S                 16 →   15    pt·ct mult + rescale
//   3. mod_switch x to L=15; u = x-ave 15 →   15    sub free
//   4. DRAIN u copy to L=3             15 →    3    mod_switch (free)
//   5. w = Σ_h u_h²  (at L=3!)          3 →    2    ct·ct mult + rescale per h
//   6. ct_var = w · (1/H) + ε           2 →    1    pt·ct mult + rescale
//   7. **Partial BTS #1**               1 →   16    BTS refresh (on variance)
//   8. invsqrt: init + 4 Newton        16 →    1    init −1, 4·Newton −12, drain −2
//   9. **Partial BTS #2**               1 →   16    BTS refresh (on r)
//  10. r' = γ_h · r  (per-h)           16 →   15    −1
//  11. y_h = u_h · r' + β_h            15 →   14    ct·ct mult + rescale
//
// NOTE: the MAIN copy of u stays at L=15 across the whole variance + 2×BTS
// computation (needed for the step-11 final mul). Only a transient single-ct
// L=3 copy is drained per hidden dim during step 5 (streaming).

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::blocks::bert_ln_l16_drain {

// BERT LayerNorm, drain-before-square variant. Input L=16, output L=14.
// Same signature as bert_ln_l16::bert_ln. Calls bts.apply() TWICE.
Tensor bert_ln(CkksContext&               ctx,
               Bts&                       bts,
               const Tensor&              input,
               const std::vector<double>& gamma,
               const std::vector<double>& beta,
               double                     eps);

}  // namespace obelisk::blocks::bert_ln_l16_drain

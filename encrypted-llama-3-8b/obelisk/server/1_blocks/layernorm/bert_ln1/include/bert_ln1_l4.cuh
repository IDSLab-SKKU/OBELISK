#pragma once

// Block variant: bert_ln1_l4 — BERT LN1 for input level L = 4 (new L_max=14 design).
//
// Per-token, hidden-axis (768) LayerNorm with **split invsqrt + 2 partial BTS**.
//
// Level diagram (LN1, BERT layer 0):
//
//   step                          before  after
//   S = Σ_h x_h                     4 →    4
//   nx_h = H · x_h                  4 →    3
//   u_h = nx_h − S                  3 →    3
//   w = Σ_h u_h²                    3 →    2
//   ct = w · (1/H²) + ε             2 →    1
//   Partial BTS (ct)                1 →   14   ← 1st BTS (= 16 actual in phantom)
//   invsqrt₁ (init + 4 Newton)     14 →    1   13 levels
//   Partial BTS (r)                 1 →   14   ← 2nd BTS
//   invsqrt₂ (1 Newton)            14 →   13    3 levels (Newton actual depth)
//   r aligned down                 13 →    3
//   y_h = u_h · r · γ̃ + β            3 →    1    2 levels  (γ̃ = γ/√H)
//
// Total: 2 partial BTS, 5 Newton iterations across invsqrt₁+₂.
//
// BERT LN2 (`bert_ln_l16`) is a sibling block with a different split (10/5 vs 13/2)
// and 1 partial BTS instead of 2 — its input level is higher so centering
// fits without a pre-invsqrt BTS.

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::blocks::bert_ln1_l4 {

// BERT LayerNorm 1 over the hidden=768 axis. Calls bts.apply() twice
// internally (once on the variance scalar, once on r between invsqrt stages).
//
//   ctx    — CKKS context.
//   bts    — preconstructed Bts engine (caller owns; share with attention/ffn).
//   input  — `[batch, seq, hidden]` column-packed Tensor (768 ct × sparse_slots).
//            All ct must share chain_index ≥ 4 and canonical scale.
//   gamma  — `[hidden]` plain. Folded as γ̃[h] = γ[h]/√H internally.
//   beta   — `[hidden]` plain.
//   eps    — LayerNorm ε (BERT default = 1e-12).
//
// Output: `[batch, seq, hidden]` Tensor at L = 1.
Tensor bert_ln1(CkksContext&               ctx,
                Bts&                       bts,
                const Tensor&              input,
                const std::vector<double>& gamma,
                const std::vector<double>& beta,
                double                     eps);

}  // namespace obelisk::blocks::bert_ln1_l4

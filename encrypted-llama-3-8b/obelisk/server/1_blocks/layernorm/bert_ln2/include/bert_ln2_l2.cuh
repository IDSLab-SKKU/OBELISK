#pragma once

// Block: bert_ln2_l2 — BERT LayerNorm with an **L=2-entry, u_i-BTS** structure
// (the "double-BTS" / mean-center-before-BTS variant). Used for the FFN
// sub-layer LN2 (Add & Norm) in the retimed single_layer where ResFFN arrives
// at L=2 instead of L=16.
//
// Difference vs `bert_ln_l16` (which needs input L=16): the mean-centering
// `u = x − mean` is done at the LOW input level (L=2 → L=1), then `u` is
// bootstrapped — this is what lets the LN consume an L=2 input. Cost: the full
// BTS now hits all H=768 u_i ciphertexts (vs the per-token var/r BTS only).
//
// Level diagram (per the LN2 depth table; input L=2):
//
//   step                         before  after  notes
//   1. S = Σ_h x_h                  2  →   2    free adds
//   2. ave = (1/H)·S                2  →   1    pt·ct + rescale
//   3. u_h = x_h − ave              1  →   1    modswitch x→1, sub free  (768 ct)
//   4. BTS u_h                      1  →  16    full BTS, 768 ct
//   5. modswitch u (var path)      16  →   3    copy of u for variance
//   6. w = Σ_h u_h²                 3  →   2    ct·ct per h, adds free
//   7. ct_var = w·(1/H) + ε         2  →   1    pt·ct + add_plain
//   8. Partial BTS (var)            1  →  16    1 ct
//   9. r = invsqrt(ct_var)         16  →   1    affine init + 4 Newton (1.5r−0.5xr³)
//  10. Partial BTS (r)              1  →  16    1 ct
//  11. final: y_h = u_h·(γ_h·r)+β_h            r'_h = γ_h·r (16→15), u_h·r'_h (→14), +β
//
// BTS calls per LN2: 1 full (u, 768 ct) + 2 partial (var, r) = 770.
//
// NOTE on output level: the diagram targets L=15 via a single
// `Final_mul 16→15`. Applying γ (per-h) faithfully costs one extra rescale, so
// this first implementation lands the output at **L=14** (γ·r then u·r'). Hitting
// exactly L=15 needs folding γ into an earlier step / a scale trick — tracked as
// a follow-up; the run validates the algorithm + the 3-BTS level survival first.

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"
#include "ln_output.cuh"   // obelisk::blocks::LnDual

#include <cstddef>
#include <vector>

namespace obelisk::blocks::bert_ln2_l2 {

// DUAL output: returns both n = (x−mean)/√(var+ε) (normalized, L=15) and
// a = γ⊙n+β (affine, L=14) from the SAME invsqrt r. Used by the chained
// cascade (next layer's folded matmul consumes n; residual consumes a).
// `input` taken BY VALUE (freed once u is built). `need_n=false` skips the
// normalized .n output (lifetime/memory only — .a is byte-identical).
// `need_a=false` skips the affine .a output entirely — the "no dual output"
// n-only cascade mode, where the residual add re-derives a = γ⊙n+β from n.
LnDual bert_ln_l2_dual(CkksContext&               ctx,
                       Bts&                       bts,
                       Tensor                     input,
                       const std::vector<double>& gamma,
                       const std::vector<double>& beta,
                       double                     eps = 1e-12,
                       bool                       need_n = true,
                       std::size_t                out_n_target_L = 0,
                       std::size_t                out_a_target_L = 0,
                       bool                       need_a = true);

// LayerNorm over the hidden axis, L=2 entry (u_i-BTS structure).
//
//   ctx    — shared CKKS context (relin key + canonical scale).
//   bts    — pre-constructed Bts engine. Called 770× per LN2 (full u BTS +
//            2 partial). `input` size H = 768.
//   input  — Tensor (H ct), column-packed ResFFN at L=2, scale = canonical.
//   gamma  — [H] plain LN2 weight (per-hidden).
//   beta   — [H] plain LN2 bias   (per-hidden).
//   eps    — LN epsilon (BERT default 1e-12).
//
//   fuse_affine — if TRUE (default): apply γ·r + β here → final is two mults
//                 from L=16 → **L=14** (γ·r then u·r'). Self-contained LN.
//                 if FALSE: emit only the normalized `n = (x−mean)/√(var+ε)`
//                 via a single `u·r` mult → **L=15**. γ and β are NOT applied;
//                 the caller folds them into the DOWNSTREAM linear (next-layer
//                 QKV: `W'_Q = diag(γ)·W_Q`, bias `β·W_Q`). This is what hits
//                 the L=15 target for the next attention's L=15 entry.
//
// Returns Tensor of size H at L=14 (fuse_affine=true) or L=15 (false), scale =
// canonical.
//
// Throws if input is empty or gamma/beta size != H.
Tensor bert_ln_l2(CkksContext&               ctx,
                  Bts&                       bts,
                  Tensor                     input,
                  const std::vector<double>& gamma,
                  const std::vector<double>& beta,
                  double                     eps = 1e-12,
                  bool                       fuse_affine = true);

}  // namespace obelisk::blocks::bert_ln2_l2

#pragma once

// Block: bert_ln2_wide — BERT LayerNorm2 (FFN Add & Norm), L=2-entry u_i-BTS
// structure, with a WIDE-RANGE invsqrt (the "hard-layer" variant).
//
// Why a separate block (one-block-per-variant rule): the narrow `bert_ln2_l2`
// initializes 1/√var with an AFFINE init `r₀ = a·var + b` (a=-0.0793, b=0.954)
// tuned only for the layer-0 per-token var range [0.96, 6.79]. For deep layers
// BERT outlier dims push the per-token variance up to ~1357 (measured, L9), and
// the affine init goes NEGATIVE for var ≳ 12 → Newton leaves its basin → NaN /
// inf cascade. This is the verified 12-layer blocker (eval_he_faithful.py).
//
// Fix (plaintext-PROVEN by eval_he_faithful --ln wide on all 4 GLUE DBs): replace
// the affine init with a **degree-6 Chebyshev init** evaluated by **Clenshaw**
// recurrence (conditioning-safe — all intermediates O(1); a monomial sum suffers
// catastrophic CKKS cancellation at var~2600), then 4 Newton + 2 Goldschmidt
// refinement. Validated convergent over var ∈ [0.5, 2000] (the L9 max ~1357 sits
// comfortably inside; the fit-window edge var≈2600 is the only divergent point).
//
// Everything else (mean-center BEFORE the BTS, u-BTS scaling, dual output /
// fuse_affine) is IDENTICAL to bert_ln2_l2, so this is a drop-in replacement for
// the hard LN2 layers.
//
// Level diagram (input L=2; numbers from the measured trace):
//
//   step                         before  after  notes
//   1. S = Σ_h x_h                  2  →   2    free adds
//   2. ave = (1/(H·S))·S            2  →   1    pt·ct + rescale (folds 1/uscale)
//   3. u_h = x_h/S − ave_s          1  →   1    768 ct
//   4. BTS u_h (×uscale)            1  →  16    full BTS, 768 ct
//   5-7. ct_var = (Σ u²)/(H·vscale)  3 →  1    square copies @ L=3; 1/vscale
//                                                folded in so the BTS input fits
//                                                boundary_K (var_max~1358 ≫ K=25)
//   8. Partial BTS (var) + ×vscale  1  →  16    BTS scaled var, restore ×vscale
//   9. r = invsqrt(ct_var)         16  →   ?    Clenshaw deg-6 init (≈4 lvls) +
//                                                4 Newton (×3 lvls) + 2 Goldschmidt
//      9a. MID-INVSQRT Partial BTS               inserted when the Clenshaw+Newton
//                                                drains r below the budget (measured).
//  10. Partial BTS (r)              1  →  16    1 ct
//  11. final: y_h = u_h·(γ_h·r)+β_h            → L=14 (fuse) / L=15 (folded)
//
// BTS calls per LN2: 1 full (u, 768 ct) + partial (var, mid-invsqrt?, r). Cost is
// LATENCY (one extra partial BTS vs the narrow block), not correctness. INPUT and
// OUTPUT levels are identical to bert_ln2_l2 (drop-in).

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"
#include "ln_output.cuh"   // obelisk::blocks::LnDual

#include <cstddef>
#include <vector>

namespace obelisk::blocks::bert_ln2_wide {

// DUAL output: returns both n = (x−mean)/√(var+ε) (normalized, L=15) and
// a = γ⊙n+β (affine, L=14) from the SAME wide-range invsqrt r. Drop-in for the
// hard LN2 layers in the chained cascade.
//
// Lean lifetime (identical to bert_ln2_l2): `input` taken BY VALUE (freed once u
// is built). `need_n=false` skips the normalized n. `out_n_target_L` /
// `out_a_target_L` (>0) drain each output per-h so the dual (n@L15 + a@L14) never
// co-resides at full level — set out_a_target_L=2 in the cascade (a is only the
// residual) to keep the LN2 output stage from spiking the layer peak.
// `need_a=false` skips the affine .a output entirely (no out.a, no per-h γ·r
// mult + β add) — for the re-derive cascade where the NEXT layer re-derives
// a = γ⊙n+β from n after its attention, so this LN2's a would only be discarded.
// Symmetric to need_n; the .n output is byte-identical regardless.
LnDual bert_ln_wide_dual(CkksContext&               ctx,
                         Bts&                       bts,
                         Tensor                     input,
                         const std::vector<double>& gamma,
                         const std::vector<double>& beta,
                         double                     eps = 1e-12,
                         bool                       need_n = true,
                         std::size_t                out_n_target_L = 0,
                         std::size_t                out_a_target_L = 0,
                         bool                       need_a = true);

// WIDE-range LayerNorm over the hidden axis, L=2 entry (u_i-BTS structure).
//
//   ctx    — shared CKKS context (relin key + canonical scale).
//   bts    — pre-constructed Bts engine (called for the full u BTS + partials).
//   input  — Tensor (H=768 ct), column-packed ResFFN at L=2, scale = canonical.
//   gamma  — [H] plain LN2 weight (per-hidden).
//   beta   — [H] plain LN2 bias   (per-hidden).
//   eps    — LN epsilon (BERT default 1e-12).
//   fuse_affine — TRUE (default): apply γ·r+β in-block → output L=14.
//                 FALSE: emit normalized n only → L=15 (γ,β folded downstream).
//
// Returns Tensor of size H at L=14 (fuse) or L=15 (folded), scale = canonical.
// Throws if input is empty or gamma/beta size != H.
Tensor bert_ln_wide(CkksContext&               ctx,
                    Bts&                       bts,
                    const Tensor&              input,
                    const std::vector<double>& gamma,
                    const std::vector<double>& beta,
                    double                     eps = 1e-12,
                    bool                       fuse_affine = true);

}  // namespace obelisk::blocks::bert_ln2_wide

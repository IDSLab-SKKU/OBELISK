#pragma once

// Block: bert_ln_l16 — BERT LayerNorm for input L=16, output L=14.
//
// 2-partial-BTS design per the LN1 & LN2 depth table (design spec).
// Used for BOTH post-attention LN1 and post-FFN LN2 — the algorithm is
// identical, only (γ, β) differ.
//
// Replaces the earlier `bert_ln2_l14` (input L=14, 1 BTS, output L=8). The
// new design uses a higher input level (L=16) and a second partial BTS to
// give the invsqrt Newton iterations enough precision room AND to land the
// output at L=14 — leaving headroom for downstream stages
// (ffn_intermediate 14→13, gelu 13→3, ffn_final 3→2, …).
//
// Level diagram (input L=16, output L=14):
//
//   step                              before  after  cost
//   1. S = Σ_h x_h                     16 →   16    free (adds)
//   2. ave = (1/H) · S                 16 →   15    pt·ct mult + rescale
//   3. mod_switch x to L=15; u = x-ave 15 →   15    sub free
//   4. w = Σ_h u_h²                    15 →   14    ct·ct mult + rescale per h, adds free
//   5. ct_var = w · (1/H) + ε          14 →   13    pt·ct mult + rescale, add_plain free
//   6. invsqrt₁: init + 3 Newton       13 →    1    init −1, 3·Newton −9, drain −2
//   7. **Partial BTS #1**               1 →   16    BTS refresh
//   8. invsqrt₂: 4 Newton (drop −3 each, r mod-switched to ct_saved.L=13 first)
//                                      16 →    1    4 Newton iters −12 lvl (1 drain)
//   9. **Partial BTS #2**               1 →   16    BTS refresh
//  10. r' = γ_h · r  (per-h pt·ct + rescale, fused γ before final mul)
//                                      16 →   15    −1
//  11. y_h = u_h · r' + β_h            15 →   14    ct·ct mult + rescale, add_plain free
//
// Newton iter budget: 3 + 4 = 7 Newton iters total (vs prior 4) → much
// higher invsqrt precision. Convergence is O(error²) so 7 iters gives ~14
// bits of accuracy.
//
// γ FUSION: γ_h is multiplied INTO r BEFORE the final u·r mult so that the
// final ct·ct stage produces the gamma-scaled output in a single rescale.
// β is added as plaintext (free). The trick mirrors the design table's
// "r aligned down 16 → 15" + "Final mul 15 → 14".
//
// Total BTS calls per LN: **2** (vs prior bert_ln2_l14's 1).
//
// LN math: u_h = x_h − mean, ct = var (= w/H), r = γ_h / √(var + ε).
//
// Per-token vs per-h: r is computed once per token (single ct, broadcast
// across all hidden dims since variance is per-token). γ is per-h (768 scalars).
// Step 10 produces 768 r'_h ct's (one per hidden dim), each picking up γ_h.
// We process h-by-h to keep peak memory bounded.

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"
#include "ln_output.cuh"   // obelisk::blocks::LnDual

#include <cstddef>
#include <vector>

namespace obelisk::blocks::bert_ln_l16 {

// DUAL output: returns both n = (x−mean)/√(var+ε) (normalized, L=15) and
// a = γ⊙n+β (affine, L=14). Used by the chained cascade where the next layer's
// folded matmul consumes n and the residual path consumes a. Same compute as
// bert_ln() plus one extra per-h u·r mult.
// `input` is taken BY VALUE so the block can free it (move into u) once the
// mean-centred u is built — input is dead after step 3. `need_n=false` skips
// the normalized .n output entirely (the .a-only path discards it) — saves a
// full 768-ct tensor + 768 mults. These are memory/lifetime only: the .a output
// is byte-identical regardless.
// out_n_target_L / out_a_target_L: if > 0, each output ct is modswitched DOWN to
// that level IN the output loop (per-h), so the dual outputs never accumulate at
// full level (memory: cascade LN drops ~10 GiB). 0 = leave at the natural level.
// `need_a=false` skips the affine .a output entirely (no out.a, no per-h γ·r
// mult + β add) — for the FFN-re-derive path where the residual re-derives
// a = γ⊙n+β from n, so LN1's a would only be computed and discarded. Symmetric
// to need_n. Memory/latency only: the .n output is byte-identical regardless.
LnDual bert_ln_dual(CkksContext&               ctx,
                    Bts&                       bts,
                    Tensor                     input,
                    const std::vector<double>& gamma,
                    const std::vector<double>& beta,
                    double                     eps,
                    bool                       need_n = true,
                    std::size_t                out_n_target_L = 0,
                    std::size_t                out_a_target_L = 0,
                    bool                       need_a = true);

// BERT LayerNorm with input L=16, output L=14.
//
//   ctx       — CKKS context.
//   bts       — pre-constructed Bts engine. Called TWICE per LN.
//   input     — Tensor (size H=768), each ct column-packed at L=16.
//   gamma     — H scalars (LN weight).
//   beta      — H scalars (LN bias).
//   eps       — LN epsilon (BERT default 1e-12).
//
// Returns Tensor of size H, each ct at L=14, scale=canonical.
//
// Throws if input.empty() or gamma/beta size mismatch.
Tensor bert_ln(CkksContext&               ctx,
               Bts&                       bts,
               Tensor                     input,
               const std::vector<double>& gamma,
               const std::vector<double>& beta,
               double                     eps);

}  // namespace obelisk::blocks::bert_ln_l16

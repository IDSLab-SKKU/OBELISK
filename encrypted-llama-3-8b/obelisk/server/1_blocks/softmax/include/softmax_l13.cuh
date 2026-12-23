#pragma once

// Block: softmax_l13 — OBELISK softmax (THOR-calibrated poly exp + he_inv +
// update_inv_D) for the L_max=14 encoder. Integrated layer path: X=15 →
// Q/K/V proj 15→14 → QK^T 14→13 → softmax 13→3.
//
// Per-layer variant (matches reference/pytorch_refs/thor/eval_4task.py softmax_thor):
//   layer_id != 2  → sm1: (Score − kSm1Mid)/32, P_EXP1, 1× update_inv_D (l=2)
//   layer_id == 2  → sm2:  Score/64,           P_EXP2, 2× update_inv_D (l=4)
//
// Pipeline (per head):
//   prescale + shift → deg-15 PS exp poly → 1 squaring (n=2)
//     → row sum → he_inv(σ) → update_inv_D (×1 sm1, ×2 sm2) → final ct·ct mul
//     → optional row-sum Goldschmidt renorm (layer-0 heads 3,10 outliers).
//
// Level contract (input L=13, qk_folded_in_weights=true). MEASURED via
// OBELISK_SOFTMAX_TRACE=1 on RTX PRO 6000 (sm1=layer0, sm2=layer2):
//   row              | sm1 before/after | sm2 before/after | notes
//   prescale+shift   | 13 → 13          | 13 → 13   (no mult when prescale=1; free shift)
//   exp_poly         | 13 → 8           | 13 → 8    (deg-15 PS, 5 levels)
//   squaring (n=2)   | 8  → 7           | 8  → 7
//   sum_exp          | 7  → 7           | 7  → 7    (free; σ enters he_inv at L=7)
//   he_inv           | 7  → 8           | 7  → 7    (NR 7→4; trigger=max(4,bn_L−2)=5;
//                    |                  |            inline BTS→16; ×1/(16·1.2)→15; NR.
//                    |                  |            sm2 1 lvl lower: inv_eps 2^-18 → +iter)
//   update_inv_D     | new_inv→9        | new_inv→9 (partial 7→5; summation BTS→16;
//                    | partial @5       | partial @3 ×1/64→15; Goldschmidt 5it →9.
//                    |                  |            sm2 repeats ×2: partial 5→3 unrefreshed)
//   final_mul        | 5  → 4           | 3  → 2    (align partial·new_inv)
//   drain_out        | 4  → 3 (renorm   | 2  → 2    (modswitch to target; never BTS —
//                    |  already→3, L0)  |            CANNOT lift sm2 below target)
//
// ⚠ MEASURED CAVEAT: sm2 (layer 2) exits at L_out=2, NOT 3 — the 2nd update_inv_D
// pass drops `partial` 2 more levels (numerator never BTS-refreshed) and drain
// can't lift it. Code emits "WARNING: L_out=2 != target_output_L". sm2 needs +1
// input level / cheaper exp poly / output BTS to hit L=3. softmax2_l13 takes
// the cheaper exp polynomial.
//
// The standalone block also accepts L_in=12 (every row −1 level); L_in≥8 required.
//
// Target: L_in=13 → L_out=target_output_L (default 3, sm1 only). `drain_out` never BTS.
// OBELISK_SOFTMAX_PLAIN=1 — skip update_inv_D; out_i ≈ int(1/δ)·exp_i·he_inv(σ).
//
// Outlier heads (layer 0, h3/h10) and masked-path heads: row renorm.
//   Masked path (key_mask != nullptr, default ON):
//     Pre-fold renorm — inv_corr = 1/(Σ_j partial_j · new_inv) via partial-BTS on
//     the single sigma_f ct + Goldschmidt; new_inv' = new_inv · inv_corr BEFORE
//     final_mul. Cost: 1 BTS on sigma_f + ~2 ct·ct mults on single cts → L_out=3.
//     OBELISK_SOFTMAX_PREFOLD_RENORM=0 disables (reverts to old: renorm skipped).
//   Unmasked path (key_mask == nullptr, unchanged):
//     Post-final BTS+GS row renorm on the 128 out cts → L 3→2 (head_is_outlier only,
//     i.e. layer 0).  NO_ROW_RENORM=1 disables; PARTIAL_RENORM=1 is experimental.
// OBELISK_SOFTMAX_MASK_RENORM=1 forces post-final in masked path (A/B vs pre-fold).
//
// BTS per head (sum ct only): he_inv on σ (inline), update_inv_D summation (×1 sm1,
// ×2 sm2), plus optional he_inv inline during update — not on out[0..seq_len-1].
//
// Input contract: each ct holds Score = Q·K^T / √HD (1/√HD folded into W_Q/W_K
// offline).  sm1 additionally applies −kSm1Mid/32 via add_plain (not foldable).
// sm2 uses kSm2Mid = 0 so only /64 prescale is needed.
//
// Weight export: fold 1/(√HD·32) into W_Q/W_K for sm1 layers; fold 1/(√HD·64)
// for layer 2 (sm2).

#include "attention_config.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::blocks::softmax_l13 {

// Per-matrix scale for W_Q and W_K so Q·K^T picks up 1/(√HD · 32 or 64).
double qk_matrix_fold_scale(std::size_t layer_id, std::size_t head_dim);

// ─── he_inv ceiling sweep (diagnostic / regression) ──────────────────────────
// Encrypts a log-spaced ramp of σ ∈ [σ_lo, σ_hi] at the level/scale the softmax
// feeds he_inv (L=he_inv_input_L, scale = ctx.params().scale), calls sm1's he_inv
// exactly as the block does (epsilon, kOutputAlpha), decrypts, divides by the
// returned delta, and prints the per-σ relative error vs the true 1/σ. Pinpoints
// the σ at which the result goes negative / relerr explodes (the divergence
// ceiling). `epsilon` overrides kSm1InvEpsilon for the sweep (so the ceiling
// extension can be A/B'd without a rebuild); pass <=0 to use the block default.
// Returns true if every σ in [σ_lo, σ_hi] inverts with relerr ≤ 0.05 and stays
// positive (i.e. the whole window is within the safe ceiling).
bool he_inv_ceiling_sweep(double sigma_lo, double sigma_hi, std::size_t n_buckets,
                          std::size_t he_inv_input_L, double epsilon);

// NARROW-band variant: a real attention head's per-row σ all share a similar
// magnitude (a row-sum over one head), unlike the wide log-ramp above which packs
// 4 decades of σ into ONE ciphertext — that wide spread itself pushes the tiny-σ
// slots' an past the BTS boundary_K and can garble the whole ct (a sweep artifact,
// not a production failure). This variant fills the WHOLE ct with σ drawn from the
// tight band [center/spread, center·spread] (default spread≈1.5) and sweeps `center`
// across n_centers points in [center_lo, center_hi], reporting the per-center worst
// relerr / negativity. This is the FAITHFUL per-head ceiling. Returns true if every
// center inverts (relerr ≤ 0.05, positive) across the band.
bool he_inv_ceiling_sweep_narrow(double center_lo, double center_hi,
                                 std::size_t n_centers, double band_spread,
                                 std::size_t he_inv_input_L, double epsilon);

// Per-head softmax with poly exp + he_inv + update_inv_D normalization.
//
//   ctx          — CKKS context.
//   bts          — preconstructed Bts engine.
//   input        — outer vector size = num_heads, each Tensor size = seq_len.
//                  Score = Q·K^T / √HD per head (1/√HD in W_Q/W_K, not here).
//   cfg          — AttentionConfig {num_heads, head_dim}.
//   batch, seq_len — typical BERT (256, 128).
//   layer_id          — encoder layer index (0–11). Selects sm1 vs sm2 variant.
//   qk_folded_in_weights — if true, input is Score/(32|64) already; skip prescale.
//   target_output_L   — modswitch-down cap per output ct (no BTS); shallow L ok.
//   global_head_index — when cfg.num_heads==1, true BERT head index (block test).
//   stab_const        — unused (kept for API compatibility with other variants).
//   newton_iters      — unused (kept for API compatibility).
//   key_mask          — OPTIONAL public 0/1 attention mask over KEY positions,
//                       slot-packed in the SAME anti-diag layout the block reads
//                       (slot[sq·batch + b] = 1 if key position sq of batch b is
//                       a real token, 0 if padding). Size = batch·seq_len
//                       (= sparse_slots). The same mask applies to every query
//                       ct[i] (masking only depends on the key position sq+b).
//                       It is multiplied into exp_u at SCALE 1 (level-free, no
//                       rescale, no BTS) right after the exp poly, and re-zeroed
//                       on the final softmax — exactly as the plaintext ref
//                       (eval_he_faithful.softmax_he: exp_u/sm = where(mask,·,0)).
//                       nullptr → no masking (full row, old behavior).
std::vector<Tensor>
softmax(CkksContext&            ctx,
        Bts&                    bts,
        std::vector<Tensor>     input,
        const AttentionConfig&  cfg,
        std::size_t             batch,
        std::size_t             seq_len,
        std::size_t             layer_id          = 0,
        bool                    qk_folded_in_weights = false,
        std::size_t             target_output_L   = 3,
        std::size_t             global_head_index = 0,
        double                  stab_const        = 13.0,
        int                     newton_iters      = 6,
        const std::vector<double>* key_mask       = nullptr);

}  // namespace obelisk::blocks::softmax_l13

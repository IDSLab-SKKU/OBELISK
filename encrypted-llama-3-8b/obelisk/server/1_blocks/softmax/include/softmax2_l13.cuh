#pragma once

// Block: softmax2_l13 — SM2-ONLY (he_softmax2) block with a DEG-11 exp poly.
// One block per variant: this is the layer-2 softmax; the sm1 variant stays in
// softmax_l13. Pipeline pairs them (layer 2 → softmax2_l13, others → softmax_l13).
// Always runs sm2 regardless of layer_id. Integrated path: X=15 → QKV 15→14 →
// QK^T 14→13 → softmax 13→...
//
// Variant (sm2, all heads): shifted = Score/64, P_EXP2 DEG-11, l=4 → 2× update_inv_D.
//
// Pipeline (per head):
//   prescale → deg-11 PS exp poly → 1 squaring (n=2) → row sum → he_inv(σ)
//     → update_inv_D ×2 → final ct·ct mul → drain.
//
// Goal: lift sm2 from L_out=2 (softmax_l13's deg-15 sm2) to L=3. TWO levers needed,
// BOTH MEASURED on RTX PRO 6000 (OBELISK_SOFTMAX_CHECK_LAYER=2):
//   lever 1 = deg-11 exp poly  → exp_u @8 (was @7)
//   lever 2 = inv_epsilon 2^-15 (was 2^-18) → he_inv exits @8 (was @7); 1 fewer NR
//             iter. With BOTH, update_inv_D's first ct·ct aligns exp_u(@8)·inv_D(@8)
//             → partial stays 1 higher → final_mul reaches L=3.
//   row            | deg-11 only (eps 2^-18) | + lever 2 (eps 2^-15) | note
//   exp_poly       | 13 → 9                  | 13 → 9                | deg-11 = 4 lvl
//   squaring       | 9  → 8                  | 9  → 8                | exp_u @8
//   sum_exp        | 8  → 8                  | 8  → 8                |
//   he_inv         | 8  → 7  (binding)       | 8  → 8                | eps 2^-15 → @8
//   update_inv_D   | partial → @3            | partial → @4         | new_inv → 9
//   final_mul      | 3  → 2  (L=2, WARNING)  | 4  → 3               | ✅ L=3
//   drain_out      | 2  → 2  (no-op)         | 3  → 3               |
//
// Lever 2 is env-gated (OBELISK_SM2_INV_EPS_LOG2, default 18=2^-18) until its
// accuracy is validated — a larger floor may clip very small σ on the wide sm2
// domain; the deg-11 GLUE check (Δ=0.00pp) used a plaintext sim that does NOT model
// the he_inv epsilon, so it does NOT cover lever 2. deg-11 poly accuracy itself:
// plaintext synthetic worst cos(d11,d15)=0.9998 (fit_sm2_deg11.py).
//
// Target: L_in=13 → L_out=target_output_L (default 3). `drain_out` never BTS.
// OBELISK_SOFTMAX_PLAIN=1 — skip update_inv_D; out_i ≈ int(1/δ)·exp_i·he_inv(σ).
//
// Outlier heads (layer 0, h3/h10): post-final BTS+GS row renorm (default); σ he_inv
// uses α=1e-4; final int factor uses THOR complex int(1/(2δ))+1. That renorm costs
// ~2 s/head and L=3→2 unless NO_ROW_RENORM=1. PARTIAL_RENORM=1 is experimental.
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

namespace obelisk::blocks::softmax2_l13 {

// Per-matrix scale for W_Q and W_K so Q·K^T picks up 1/(√HD · 32 or 64).
double qk_matrix_fold_scale(std::size_t layer_id, std::size_t head_dim);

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
//                       slot-packed in the anti-diag layout (slot[sq·batch + b]
//                       = 1 real / 0 padding for key position sq, batch b). Size
//                       = batch·seq_len. Multiplied into exp_u at SCALE 1
//                       (level-free, no rescale, no BTS) after the exp poly and
//                       re-zeroed on the final softmax — mirrors the plaintext
//                       ref (eval_he_faithful.softmax_he). nullptr → no mask.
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

}  // namespace obelisk::blocks::softmax2_l13

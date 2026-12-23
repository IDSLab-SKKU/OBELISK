#pragma once

// Block: causal_softmax — per-head CAUSAL attention probabilities (LLaMA
// decoder). Causal sibling of the BERT softmax2_l13 (SM2 deg-11) block under the
// one-block-per-variant rule; the bidirectional BERT blocks are NOT modified.
// Brief summary:
//
//   Probs[b,h,sq,sk] = exp(Score)/Σ_{sk'≤sq} exp(Score)   for sk ≤ sq
//                    = 0                                    for sk > sq
//
// Recipe (v1, temperature-1): exp poly (deg-11) → causal-mask (k·exp_c fold) →
// row-sum → he_inv → update_inv_D ×1 → final mul, structurally identical to
// softmax2_l13's masked path but with THREE causal-specific levers:
//
//   1. CAUSAL MASK (per-offset plaintext). On the anti-diagonal packing
//      "ct i, slot sq·B+b holds key sk=(sq+i) mod S", causal validity sk ≤ sq
//      becomes  valid(i,sq) ⇔ (i==0) or (sq ≥ S−i)  — realized entirely in the
//      per-offset mask plaintext (zero BTS, zero new rotation keys, the same
//      single rescale the BERT padding mask already pays).
//   2. LENGTH-COMPENSATION FOLD. The mask value at a valid slot (i,sq,b) is
//      exp_c[l,h] · (C / len(sq,b)) · pad[b,sk] instead of exp_c. The per-row
//      factor k(sq)=C/len(sq) cancels the ~log10(S) structural row-length span
//      in σ'', conditioning it for he_inv, and cancels EXACTLY in the output
//      (the same per-row scalar multiplies numerator and denominator).
//   3. exp_c per-(layer,head) table (causal_softmax_exp_c_table.cuh).
//
// SCALE = 32 folded upstream (input = Score_c = QK^T/(√HD·32)); with the deg-11
// poly ~ c·e^{8t} and ONE update_inv_D pass, out ∝ exp_u² ≈ e^{Score} —
// temperature-1. Level contract: L_in = 13 → L_out = 3 (BERT masked 1-pass
// precedent; the mask's one rescale is reclaimed by the single update pass).
// BTS: per head only he_inv's internal BTS on the single row-sum ct (an+bn
// refreshed to preserve the Goldschmidt an/bn invariant — the σ-only refresh the
// spec suggested was MEASURED to break that invariant on this preset, cos 0.39;
// OBELISK_CAUSAL_SM_BTS_SIGMA_ONLY=1 re-enables it for A/B). No full-tensor BTS.
//
// he_inv WINDOW NOTE: he_inv's assumed lower bound
// `inv_epsilon` (default 2^-7 ≈ 7.8e-3, OBELISK_CAUSAL_SM_INV_EPS_LOG2) must sit
// just below the bulk σ''_min. Too small → the NR over-runs on the fast
// (large-σ'') slots and HE noise amplifies to divergence; too large → the small
// σ'' rows (row 0 / short rows) clamp and under-normalize. The residual σ''
// spread (~2.7 decades globally vs he_inv's ~1-decade window) leaves the
// row-normalization on the safe (under-normalize) side at L_out=3.

#include "attention_config.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::blocks::causal_softmax {

// Default length-fold constant C (calib json: geomean σ' → 2; = 2^28). Pure
// conditioning — cancels in the output. Override at runtime with the C argument
// (the gate passes the value loaded from causal_softmax_calib.json / a npy) or
// the env knob OBELISK_CAUSAL_SM_C.
inline constexpr double kDefaultC = 268435456.0;   // 2^28

// Per-head causal softmax with poly exp + causal-fold mask + he_inv +
// update_inv_D normalization.
//
//   ctx          — CKKS context (relin key + canonical scale).
//   bts          — preconstructed Bts engine (he_inv's internal σ-BTS).
//   input        — outer vector size = cfg.num_heads, each Tensor size =
//                  seq_len anti-diag cts. Slot sq·B+b of ct i holds
//                  Score_c = QK^T/(√HD·32) for key (sq+i) mod S, query row sq,
//                  batch b. All cts at L = 13, canonical scale. Consumed by move.
//   cfg          — AttentionConfig {num_heads, head_dim=128}.
//   batch, seq_len — LLaMA prefill filled packing (256, 128).
//   layer_id     — decoder layer index; selects the exp_c table row.
//   C            — length-fold constant (see kDefaultC).
//   qk_folded_in_weights — true ⇒ input already Score_c = QK^T/(√HD·32); skip
//                  the in-block 1/32 prescale (level saved). false ⇒ multiply
//                  by 1/32 first (input is QK^T/√HD).
//   target_output_L — modswitch-down cap per output ct (no BTS). Default 3.
//   global_head_index — when cfg.num_heads==1, the true head index (block test)
//                  used to index the exp_c table.
//   key_pad_mask — OPTIONAL public key-position padding mask, slot-packed
//                  pad[sk·B+b] (1 real / 0 padding). v1 filled packing →
//                  nullptr (all-ones, len(sq)=sq+1). When given, len(sq,b) =
//                  # real keys with position ≤ sq for batch b.
//
// Returns: same shape [num_heads][seq_len]. Out[h][i].slot[sq·B+b] =
// Probs[b,h,sq,(sq+i) mod S]; L_out = target_output_L, canonical scale;
// causally-invalid slots ≈ 0.
std::vector<Tensor>
softmax(CkksContext&               ctx,
        Bts&                       bts,
        std::vector<Tensor>        input,
        const AttentionConfig&     cfg,
        std::size_t                batch,
        std::size_t                seq_len,
        std::size_t                layer_id             = 0,
        double                     C                    = kDefaultC,
        bool                       qk_folded_in_weights = true,
        std::size_t                target_output_L      = 3,
        std::size_t                global_head_index    = 0,
        const std::vector<double>* key_pad_mask         = nullptr);

}  // namespace obelisk::blocks::causal_softmax

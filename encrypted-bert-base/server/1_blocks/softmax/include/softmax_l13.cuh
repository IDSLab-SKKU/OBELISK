#pragma once

// Block: softmax_l13 — THOR-style softmax (poly exp + he_inv + update_inv_D)
// for the L_max=14 encoder. One block per variant: layer 2 → softmax2_l13,
// every other layer → this block.
//
// Contract:
//   input   Score = Q·K^T/√HD per head (1/√HD folded into W_Q/W_K offline;
//           weight export folds 1/(√HD·32), or 1/(√HD·64) for layer 2),
//           anti-diag packed, L=13 (L=12 also works; L_in ≥ 8 required)
//   output  attention probabilities, L=target_output_L (default 3, sm1);
//           outputs are modswitch-drained only — never BTS.
//
//   layer_id != 2 → sm1: (Score − kSm1Mid)/32, P_EXP1, 1× update_inv_D
//   layer_id == 2 → sm2:  Score/64,           P_EXP2, 2× update_inv_D — this
//     legacy sm2 path exits at L_out=2 (the 2nd update pass drops the never-
//     refreshed numerator); the deployed layer-2 block is softmax2_l13 (L=3).
//
// BTS lands only on single row-sum / he_inv cts, never on the 128 output cts.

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
//                       Multiplied into exp_u right after the exp poly; costs
//                       one rescale (a 0/1 mask cannot ride an existing rescale
//                       at logp=46 — a scale-1 plaintext encodes to zero), no
//                       BTS. nullptr → no masking (full row).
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

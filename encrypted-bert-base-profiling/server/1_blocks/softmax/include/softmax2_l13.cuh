#pragma once

// Block: softmax2_l13 — deg-11 softmax variant for layer 2 (sm2). One block
// per variant: layer 2 → this block, every other layer → softmax_l13. Always
// runs sm2 regardless of layer_id.
//
// Contract:
//   input   Score = Q·K^T/√HD per head (1/√HD folded into W_Q/W_K offline;
//           weight export folds 1/(√HD·64)), anti-diag packed,
//           L=13 unmasked / L=14 masked
//   output  attention probabilities, L=target_output_L (default 3);
//           outputs are modswitch-drained only — never BTS.
//
// deg-11 (not 15): the deg-15 sm2 poly overruns the level budget by one,
// breaking the L_out=3 contract; deg-11 saves exactly that level. A larger
// he_inv inv_epsilon (fewer NR iters, one level higher) is the second lever;
// together final_mul reaches L=3. Masked input needs +1 level: a 0/1 mask
// cannot ride an existing rescale at logp=46 (a scale-2^0 plaintext encodes
// to zero), so it costs one dedicated rescale — charged upstream.
//
// BTS lands only on single row-sum / he_inv cts, never on the 128 output cts.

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
//                       = batch·seq_len. Multiplied into exp_u after the exp
//                       poly; costs one rescale (a 0/1 mask cannot ride an
//                       existing rescale at logp=46 — a scale-1 plaintext
//                       encodes to zero), no BTS. nullptr → no mask.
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

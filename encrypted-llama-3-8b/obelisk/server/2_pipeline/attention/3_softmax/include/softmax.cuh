#pragma once

// Pipeline: attention/3_softmax — per-head softmax over anti-diagonal logits.
//
//   Input  : `std::vector<Tensor>` of size cfg.num_heads, each Tensor of
//            cfg.seq_len ct in anti-diagonal layout (qkt output).
//   Output : same shape — `std::vector<Tensor>` of size num_heads, each
//            Tensor of seq_len ct in anti-diagonal layout (probs).
//
//   Probs[h][i].slot[sq·B + b] = softmax_sk(QKT[b, h, sq, sk])  evaluated at
//                                (sq + i) mod S = sk.
//
// The underlying algorithm lives at `1_blocks/softmax/` (`softmax_l13`
// block — THOR-calibrated polynomial exp + he_inv + update_inv_D). This
// pipeline stage is a thin orchestrator that:
//
//   1. Validates input shape (num_heads, seq_len, level consistency)
//   2. Dispatches per-head softmax calls (block takes one head at a time
//      via cfg_one = {num_heads=1, head_dim=cfg.head_dim} + global_head_index)
//   3. Bundles per-head outputs back into a single `std::vector<Tensor>`
//
// Layering: same pattern as 8_layernorm1 (wraps bert_ln_l16 block), 6_residual_addition
// (wraps residual_add block), 7_bts (wraps bts engine). The block itself
// remains universal (encoder + decoder reuse); the pipeline wrapper here
// is encoder-specific orchestration.

#include "attention_config.cuh"   // AttentionConfig
#include "bts.cuh"                // Bts engine (block uses inline BTS)
#include "ckks_context.cuh"
#include "codec.cuh"              // Tensor = std::vector<PhantomCiphertext>

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Per-head softmax over anti-diagonal logits.
//
//   ctx              : shared CKKS context
//   bts              : pre-constructed Bts engine (block uses 1 inline BTS
//                      per head in he_inv + 1 in update_inv_D summation)
//   logits           : qkt output. outer = cfg.num_heads, inner = seq_len.
//                      Consumed (moved); caller cannot reuse.
//   cfg              : full attention config (num_heads, head_dim).
//   batch, seq_len   : standard BERT (256, 128).
//   layer_id         : encoder layer index. Selects sm1 vs sm2 variant in
//                      the block (layer 2 → sm2 with wider domain + 2× update).
//   qk_folded_in_weights : true if QKT scale 1/(√HD·32) is folded into W_Q/W_K
//                          offline (no prescale mult inside block; saves 1 lvl).
//   target_output_L  : modswitch-down cap per output ct (no BTS). Default 3.
//   key_mask         : OPTIONAL public 0/1 attention padding mask over KEY
//                      positions, anti-diag slot-packed (slot[sq·batch+b] =
//                      mask[b, key=sq]); size = batch·seq_len. Forwarded to every
//                      per-head softmax call. Applied level-free (scale-1) to
//                      exp_u and the final softmax. nullptr → no masking.
//
// Output: `std::vector<Tensor>` of size cfg.num_heads, each Tensor of
// seq_len ct at L=target_output_L, scale=canonical.
//
// Throws if logits.size() != cfg.num_heads or any logits[h].size() != seq_len.
std::vector<Tensor>
softmax(CkksContext&           ctx,
        Bts&                   bts,
        std::vector<Tensor>    logits,
        const AttentionConfig& cfg,
        std::size_t            batch,
        std::size_t            seq_len,
        std::size_t            layer_id              = 0,
        bool                   qk_folded_in_weights  = true,
        std::size_t            target_output_L       = 3,
        const std::vector<double>* key_mask          = nullptr);

}  // namespace obelisk::pipeline

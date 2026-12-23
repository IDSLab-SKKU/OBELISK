#pragma once

// Pipeline: attention/attention_full — composer that runs the entire
// self-attention sub-layer end-to-end on a single encoder input X.
//
//   X (col-pack, L=15)
//      ├─ keep for residual
//      ▼
//   1. qkv_projection           col → col, 15 → 14    →  Y_{Q,K,V}
//   2. bias_add(Q, K, V)        level-preserving      →  Q, K, V
//   3. qkt                      col → anti-diag, 14 → 13  →  Logits[h][i]
//   4. softmax (per-head)       diag → diag, 13 → 3   →  Probs[h][i]
//   5. sm_v                     diag + col → col, 3 → 2  →  AttnOut
//   6. self_output_projection   col → col, 2 → 1       →  Y_O
//   7. residual_addition        X + Y_O, col → col, 1 → 1  →  ResAttn
//   8. bts_attn                 col → col, 1 → 16     →  ResAttn'
//   9. layernorm1               col → col, 16 → L_out →  LN1
//
// Composes pipeline stages 1..7 (under attention/) plus the bias_add and
// softmax_l13 blocks. Caller supplies a pre-built Bts engine; the
// composer injects its galois keys into ctx (`set_galois_key_ref`) so all
// downstream qkt + sm_v rotations reuse them — single_layer does the same.
//
// This is the same algorithm as `2_pipeline/single_layer` for the
// attention-half (stages 1..LN1), but exposed as a standalone sub-layer
// composer so single-attention timing / accuracy tests don't need to also
// run the FFN half.

#include "attention_config.cuh"
#include "bts.cuh"               // obelisk::Bts
#include "ckks_context.cuh"
#include "codec.cuh"             // Tensor
#include "ln_output.cuh"         // obelisk::blocks::LnDual
#include "matmul_ptct.cuh"       // blocks::DevWeight (resident plain weights)

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Bundle of plain weights needed by the attention sub-layer. The caller
// loads these once per layer (LN1_gamma / LN1_beta are per-layer LN params,
// W_/b_ are per-projection). All sizes assume BERT-base layer 0:
//   H = 768, NH = 12, HD = 64.
//
//   W_Q, W_K, W_V : [H × H]  row-major flat  (768·768 = 589 824 entries)
//   b_Q, b_K, b_V : [H]      (768 entries)
//   W_O           : [H × H]  row-major flat
//   b_O           : [H]
//   LN1_gamma     : [H]
//   LN1_beta      : [H]
//
// W_Q/W_K/W_V/W_O are VRAM-resident DevWeights (built once at model init).
// W_Q / W_K must be PRE-FOLDED with `qk_matrix_fold_scale(layer, HD)` (so
// downstream qkt skips the prescale); b_Q / b_K (host vectors) folded by the
// same factor. dump_folded_weights.py emits the whole bundle in folded form,
// so no folding happens at run time.
struct AttentionWeights {
    const blocks::DevWeight*   W_Q;   // [H × H], folded ×qk_fold
    const blocks::DevWeight*   W_K;   // [H × H], folded ×qk_fold
    const blocks::DevWeight*   W_V;   // [H × H], raw
    const std::vector<double>* b_Q;   // [H], folded ×qk_fold
    const std::vector<double>* b_K;   // [H], folded ×qk_fold
    const std::vector<double>* b_V;   // [H], raw
    const blocks::DevWeight*   W_O;   // [H × H], raw
    const std::vector<double>* b_O;   // [H], raw
    const std::vector<double>* LN1_gamma;
    const std::vector<double>* LN1_beta;
};

// Run the full self-attention sub-layer.
//
//   ctx       : shared CKKS context
//   bts       : pre-constructed Bts engine. Composer calls
//               `ctx.set_galois_key_ref(bts.galois_keys())` so qkt + sm_v
//               rotations reuse BTS's full-elt key set.
//   X         : encoder-layer input (768 ct, col-pack, L = kLevelEntry).
//               Moved into the function and consumed (one copy kept
//               internally for the residual add).
//   weights   : plain weights (pointers — caller owns the storage; must
//               remain alive throughout the call).
//   cfg       : attention config (BERT-base: NH=12, HD=64).
//   batch, seq_len : standard BERT (256, 128).
//   layer_id  : encoder layer index, passed to softmax_l13 variant select.
//   ln1_eps   : LN epsilon (BERT default 1e-12).
//   key_mask  : OPTIONAL public 0/1 attention padding mask over KEY positions,
//               anti-diag slot-packed (slot[sq·batch+b] = mask[b, key=sq]);
//               size = batch·seq_len. Forwarded to softmax (level-free, scale-1).
//               nullptr → no masking.
//
// Output: 768 col-pack ct at L_post_ln1 = bert_ln_l16's output level = L=14
// (input L=16 − 2 lvl per the new LN design with 2 partial BTS).
Tensor attention_full(CkksContext&             ctx,
                      Bts&                     bts,
                      Tensor                   X,
                      const AttentionWeights&  weights,
                      const AttentionConfig&   cfg,
                      std::size_t              batch,
                      std::size_t              seq_len,
                      std::size_t              layer_id = 0,
                      double                   ln1_eps  = 1e-12,
                      const std::vector<double>* key_mask = nullptr);

// CHAIN variant: dual input / dual output for the 12-layer cascade.
//   X_n  — normalized state (folded QKV path). Consumed (moved).
//   X_a  — affine state (residual path). Consumed (moved). Layer 0: X_n=X_a=emb.
// Identical to attention_full's stages 1..LN1, except QKV reads X_n while the
// post-self-output residual adds X_a, and LN1 emits the dual (n1, a1).
blocks::LnDual attention_full_chain(CkksContext&             ctx,
                                    Bts&                     bts,
                                    Tensor                   X_n,
                                    Tensor                   X_a,
                                    const AttentionWeights&  weights,
                                    const AttentionConfig&   cfg,
                                    std::size_t              batch,
                                    std::size_t              seq_len,
                                    std::size_t              layer_id,
                                    double                   ln1_eps  = 1e-12,
                                    const std::vector<double>* key_mask = nullptr);

}  // namespace obelisk::pipeline

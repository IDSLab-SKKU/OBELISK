#include "softmax.cuh"

#include "softmax_l13.cuh"    // block::softmax_l13::softmax  (sm1: layers != 2)
#include "softmax2_l13.cuh"   // block::softmax2_l13::softmax (sm2: layer 2 only)

#include <stdexcept>
#include <string>
#include <utility>

namespace obelisk::pipeline {

std::vector<Tensor>
softmax(CkksContext&           ctx,
        Bts&                   bts,
        std::vector<Tensor>    logits,
        const AttentionConfig& cfg,
        std::size_t            batch,
        std::size_t            seq_len,
        std::size_t            layer_id,
        bool                   qk_folded_in_weights,
        std::size_t            target_output_L,
        const std::vector<double>* key_mask) {

    const std::size_t NH = cfg.num_heads;
    if (logits.size() != NH) {
        throw std::runtime_error(
            "pipeline::softmax: logits.size()=" + std::to_string(logits.size()) +
            " != cfg.num_heads=" + std::to_string(NH));
    }
    for (std::size_t h = 0; h < NH; ++h) {
        if (logits[h].size() != seq_len) {
            throw std::runtime_error(
                "pipeline::softmax: logits[" + std::to_string(h) +
                "].size()=" + std::to_string(logits[h].size()) +
                " != seq_len=" + std::to_string(seq_len));
        }
    }

    // One block per softmax variant ("one-block-per-variant" rule):
    //   layer 2 → softmax2_l13 (sm2, deg-11 exp + 1-pass update_inv_D). This is
    //             the LEVEL-FIXED sm2: masked output reaches L=3 from L=13 input
    //             (partial-BTS only). softmax_l13's deg-15 2-pass sm2 lands at L=1
    //             masked → underflows sm_v/self_output downstream (the bug this
    //             dispatch fixes). See softmax2_l13.cuh "LEVER 3".
    //   else    → softmax_l13 (sm1). Unchanged for layers 0/1/3..11.
    // Both blocks consume one head per call (cfg_one = {1, head_dim} +
    // global_head_index=h selects per-head outlier/renorm policy).
    const bool use_sm2 = (layer_id == 2);
    const AttentionConfig cfg_one{1, cfg.head_dim};
    std::vector<Tensor> probs(NH);
    for (std::size_t h = 0; h < NH; ++h) {
        std::vector<Tensor> one_in(1);
        one_in[0] = std::move(logits[h]);
        std::vector<Tensor> one_out = use_sm2
            ? blocks::softmax2_l13::softmax(
                  ctx, bts, std::move(one_in), cfg_one, batch, seq_len,
                  layer_id, qk_folded_in_weights, target_output_L,
                  /*global_head_index=*/h, /*stab_const=*/13.0,
                  /*newton_iters=*/6, key_mask)
            : blocks::softmax_l13::softmax(
                  ctx, bts, std::move(one_in), cfg_one, batch, seq_len,
                  layer_id, qk_folded_in_weights, target_output_L,
                  /*global_head_index=*/h, /*stab_const=*/13.0,
                  /*newton_iters=*/6, key_mask);
        probs[h] = std::move(one_out[0]);
    }
    return probs;
}

}  // namespace obelisk::pipeline

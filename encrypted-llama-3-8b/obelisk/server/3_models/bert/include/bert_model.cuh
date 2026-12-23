#pragma once

// 3_models/bert — BERT model-level helpers for the incremental-checkpoint
// HE cascade.
//
//   load_folded_layer(task, layer_id) → SingleLayerWeights
//       Reads one layer's pre-folded weight bundle from
//       reference/data/<task>/folded_12L/layer_<i>/ (produced by
//       dump_folded_12L.py). Matmul weights become VRAM-resident DevWeights;
//       biases / LN γ,β stay host vectors. NO run-time folding.
//
// The folded_12L bundle already bakes: W_Q/W_K ×qk_fold + the previous layer's
// LN2 γ,β into this layer's QKV; W_inter ×1/64; LN1/LN2 γ,β carried separately
// for the in-block affine. (Same convention eval_he_faithful's load_folded uses
// on the Python side.)

#include "single_layer.cuh"   // pipeline::SingleLayerWeights

#include <cstddef>
#include <string>

namespace obelisk::models::bert {

// Load layer `layer_id` of `task` from reference/data/<task>/folded_12L/layer_<i>/.
// `data_root` defaults to "reference/data" (cwd-relative, as the tests run).
pipeline::SingleLayerWeights load_folded_layer(const std::string& task,
                                               std::size_t        layer_id,
                                               const std::string& data_root = "reference/data");

}  // namespace obelisk::models::bert

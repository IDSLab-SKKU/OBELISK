#pragma once

// Hybrid cascade ablation #2 driver — run ONE layer's LN2 stage on real HE.
//
//   Input : `in_path` .npy float64 [256, 128, 768] — flat row-major ResFFN
//           (a1 + FFN), the LN2 block input.
//   Output: `out_n_path` / `out_a_path` .npy float64, same shape — decrypted
//           dual LN2 outputs (n = normalized @L15, a = γ⊙n+β @L14).
//
// Encrypt via codec column packing → modswitch to L=2 (kLevelPreLN2) →
// dual LN2 block: layers {2..10} → bert_ln2_wide (set OBELISK_LN2WIDE_HI3500=1
// in the caller env for the [0.5,3500] window), layers {0,1,11} → bert_ln2_l2
// (narrow) — mirrors single_layer.cu is_hard_ln2 with OBELISK_LN2WIDE_L11
// default OFF. γ/β loaded from reference/data/<task>/folded_12L/layer_<i>/.
//
// Driven by reference/pytorch_refs/obelisk/hybrid_sm_cascade.py --he-ln2-layers.

#include <cstddef>
#include <string>

namespace obelisk {

bool run_he_ln2_stage(std::size_t layer_id, const std::string& task,
                      const std::string& in_path,
                      const std::string& out_n_path,
                      const std::string& out_a_path);

}  // namespace obelisk

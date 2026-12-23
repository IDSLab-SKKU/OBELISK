#pragma once

// Hybrid cascade ablation driver — run ONE layer's softmax stage on real HE.
//
//   Input : `in_path` .npy float64 [12, 128, 256, 128] — anti-diag packed
//           FOLDED scores (÷(√HD·32|64) already, from folded_12L weights):
//           ad[h, i, b, sq] = Score[b, h, query=sq, key=(sq+i)%S].
//   Output: `out_path` .npy float64, same shape/layout — decrypted softmax probs.
//
// Per head: encrypt 128 anti-diag cts at L=13 (fresh keys, self-contained
// process) → sm1/sm2 block (layer_id==2 → softmax2_l13) with the cascade_ref
// key mask → decrypt. exp_c table: file-presence semantics identical to
// bert_check (present → installed, absent → global fallback).
// qk_folded_in_weights=true (no prescale).
//
// Driven by reference/pytorch_refs/obelisk/hybrid_sm_cascade.py.

#include <cstddef>
#include <string>

namespace obelisk {

bool run_he_softmax_stage(std::size_t layer_id, const std::string& task,
                          const std::string& in_path,
                          const std::string& out_path);

}  // namespace obelisk

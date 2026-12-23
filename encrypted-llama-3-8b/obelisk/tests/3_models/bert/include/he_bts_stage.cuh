#pragma once

// Hybrid cascade ablation #4 driver — run the post-attention BTS#1 stage on
// real HE for ONE tensor.
//
//   Input : `in_path` .npy float64 [256, 128, 768] — flat row-major ResAttn
//           (X_a + SelfOutput), the bts_attn input.
//   Output: `out_path` .npy float64, same shape — decrypted bootstrap output.
//
// Encrypt via codec column packing → pipeline::bts_attn (internally
// modswitches each ct to L=1, full-bootstraps 768 cts to L=16, snaps scale)
// → decrypt. The plaintext mirror of this stage is the IDENTITY, so the
// stage diff directly measures BTS#1's noise floor in cascade context.
// Layer-independent (no weights) — one flag, no layer arg.
//
// Driven by reference/pytorch_refs/obelisk/hybrid_sm_cascade.py --he-bts-layers.

#include <string>

namespace obelisk {

bool run_he_bts_stage(const std::string& in_path, const std::string& out_path);

}  // namespace obelisk

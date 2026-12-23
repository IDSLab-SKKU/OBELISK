#pragma once

// Pipeline: attention/6_residual_addition — post-self-output residual add.
//
//   ResAttn = X + Y_O
//     X    : encoder-layer input embedding (the same X that fed QKV at
//            entry level kLevelEntry — typically L=15)
//     Y_O  : self-output projection output (= AttnOut · W_O + b_O, at L=1)
//
// X must be mod-switched down to Y_O's level before the slot-wise add.
// The block does the modswitch internally (mutates X in-place) and runs
// blocks::residual_add_inplace per ciphertext, then snaps the result's
// scale to canonical to absorb the ULP-drift that accumulates over the
// long modswitch chain (15 → 1 = 14 modswitch steps).
//
// Composes:
//   - in-place mod_switch_to_inplace on X (no rescale, level-only drop)
//   - blocks::residual_add_inplace per ct (slot-wise add, level-preserving)
//   - per-ct set_scale(canonical) to undo FP drift
//

#include "ckks_context.cuh"
#include "codec.cuh"   // Tensor = std::vector<PhantomCiphertext>

namespace obelisk::pipeline {

// ResAttn = X + Y_O (in-place on X, which is moved out as the return value).
//
//   ctx   : shared CKKS context
//   X     : encoder-layer input embedding (768 ct, L ≥ Y_O.L). Consumed
//           (moved); caller cannot reuse afterwards.
//   Y_O   : self-output projection output (768 ct, at the target output
//           level). Read-only.
//
// Output: 768 ct at Y_O's level, scale snapped to ctx.params().scale.
//
// Throws if:
//   - X.size() != Y_O.size()
//   - Y_O.coeff_modulus_size() > X.coeff_modulus_size() (can't modswitch up)
//   - X[i] / Y_O[i] dims disagree across the tensor
Tensor residual_addition(
    CkksContext&  ctx,
    Tensor        X,
    const Tensor& Y_O);

}  // namespace obelisk::pipeline

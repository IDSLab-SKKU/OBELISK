#pragma once

// Pipeline: ffn/4_residual_addition — post-FFN residual add (the FFN
// sub-layer skip connection).
//
//   ResFFN = X + Y_outer
//     X       : FFN sub-layer skip = LN1_out (+ b_outer pre-folded by the
//               caller). FC2 (`ffn/3_final`) is no-bias, so the single_layer
//               orchestrator folds the FC2 bias `b_outer` into LN1_out BEFORE
//               this stage. X is
//               at the layer's LN1 output level (typically L=14) and is
//               mod-switched down internally.
//     Y_outer : FC2 output (= GELU(Inter) · W_outer), at L=2.
//
// X is mod-switched down to Y_outer's level before the slot-wise add. The
// block does the modswitch internally (mutates X in-place), runs
// blocks::residual_add_inplace per ciphertext, and snaps the result's scale
// to canonical to absorb the ULP-drift accumulated over the long modswitch
// chain.
//
// This is the FFN mirror of `attention/6_residual_addition` (identical
// composition); it carries a distinct `ffn_` symbol to avoid a namespace
// collision with that block's `obelisk::pipeline::residual_addition`. The
// result ResFFN (L=2) feeds the FFN sub-layer's Add & Norm
// (residual → … → BTS → LN2).
//
// Composes:
//   - in-place mod_switch_to_inplace on X (no rescale, level-only drop)
//   - blocks::residual_add_inplace per ct (slot-wise add, level-preserving)
//   - per-ct set_scale(canonical) to undo FP drift
//

#include "ckks_context.cuh"
#include "codec.cuh"   // Tensor = std::vector<PhantomCiphertext>

namespace obelisk::pipeline {

// ResFFN = X + Y_outer (in-place on X, which is moved out as the return value).
//
//   ctx     : shared CKKS context
//   X       : FFN skip = LN1_out (+ b_outer pre-folded). 768 ct, L ≥ Y_outer.L.
//             Consumed (moved); caller cannot reuse afterwards.
//   Y_outer : FC2 output (768 ct, at the target output level, typ. L=2).
//             Read-only.
//
// Output: 768 ct at Y_outer's level, scale snapped to ctx.params().scale.
//
// Throws if:
//   - X.size() != Y_outer.size()
//   - Y_outer.coeff_modulus_size() > X.coeff_modulus_size() (can't modswitch up)
Tensor ffn_residual_addition(
    CkksContext&  ctx,
    Tensor        X,
    const Tensor& Y_outer);

}  // namespace obelisk::pipeline

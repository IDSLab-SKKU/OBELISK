#pragma once

// Primitive: encode_scalar — materialize a scalar constant as a plaintext at a
// chosen chain index and scale, broadcast across all slots.
//
// Used to produce poly coefficients / additive constants at the exact level of
// the ciphertext they will multiply or add. Lives in 0_primitives/ so leaf
// blocks share one implementation (it was previously copy-pasted into gelu,
// clip, layernorm, and softmax).

#include "ckks_context.cuh"
#include "phantom.h"

#include <cstddef>

namespace obelisk::primitives {

// Encode `value` into every slot of a fresh plaintext at `chain_index` and
// `scale`.
PhantomPlaintext encode_scalar(const obelisk::CkksContext& ctx,
                               double                      value,
                               std::size_t                 chain_index,
                               double                      scale);

}  // namespace obelisk::primitives

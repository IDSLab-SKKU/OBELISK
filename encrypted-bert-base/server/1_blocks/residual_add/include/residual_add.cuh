#pragma once

// Block: residual_add — ciphertext + ciphertext, slot-wise.
//
// Caller MUST ensure a and b share chain index and scale; this block does
// no alignment logic on purpose (alignment belongs in pipeline/, per the
// "blocks don't call blocks" layering rule of this repository).

#include "ckks_context.cuh"
#include "phantom.h"

namespace obelisk::blocks {

// out = a + b. Allocates a new ciphertext.
PhantomCiphertext residual_add(
    const obelisk::CkksContext&        ctx,
    const PhantomCiphertext&  a,
    const PhantomCiphertext&  b);

// a += b. Mutates `a` in place; avoids the copy.
void residual_add_inplace(
    const obelisk::CkksContext&        ctx,
    PhantomCiphertext&        a,
    const PhantomCiphertext&  b);

}  // namespace obelisk::blocks

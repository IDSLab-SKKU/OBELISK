#pragma once

// Primitive: leveled_arith — ciphertext arithmetic that aligns operand levels
// and snaps the result back to the canonical scale.
//
// Bundles the recurring "align (mod-switch the higher operand down) → op →
// relinearize → rescale → set_scale(canonical)" idioms that were copy-pasted
// into the GELU (and retired clip) blocks. The aligned forms call
// primitives::modswitch_align_inplace (primitive-calls-primitive is allowed).
//
// Lives in 0_primitives/ so leaf blocks share one implementation without
// violating the "blocks don't call blocks" layering rule.

#include "phantom.h"

namespace obelisk::primitives {

// out = lhs * rhs, after aligning the two operands to the deeper level, then
// relinearize + rescale + snap to canonical_scale. lhs/rhs taken by value
// (the alignment mutates local copies).
PhantomCiphertext multiply_aligned(const PhantomContext&  pctx,
                                   const PhantomRelinKey& relin,
                                   PhantomCiphertext      lhs,
                                   PhantomCiphertext      rhs,
                                   double                 canonical_scale);

// ct = ct², relinearize + rescale + snap to canonical_scale. Uses a deep copy
// of the operand to avoid self-aliasing in the multiply.
void square_with_relin(const PhantomContext&  pctx,
                       const PhantomRelinKey& relin,
                       PhantomCiphertext&     ct,
                       double                 canonical_scale);

// lhs += rhs, after aligning the two operands to the deeper level. rhs taken
// by value (a local copy is mod-switched when it is the higher operand).
void add_aligned_inplace(const PhantomContext& pctx,
                         PhantomCiphertext&    lhs,
                         PhantomCiphertext     rhs);

}  // namespace obelisk::primitives

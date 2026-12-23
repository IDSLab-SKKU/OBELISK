#pragma once

// The numerator of he_inv (the softmax 1/Σ, softmax_l13 and softmax2_l13) is
// the public constant 1. It is held in the clear and enters the computation
// only through plaintext operations, so the server needs no key to form it.
// These helpers are the only places it meets a ciphertext.

#include "ckks_context.cuh"
#include "encode_scalar.cuh"
#include "phantom.h"

namespace obelisk::blocks::softmax_common {

// ct · value for the public constant `value` encoded at `value_scale` and at
// ct's level, then rescaled and set to `canonical_scale`. Same value and scale
// bookkeeping as ct_ct_mult with a ciphertext of `value` at `value_scale`,
// minus that ciphertext's encryption noise.
inline PhantomCiphertext mul_public_constant(const CkksContext& ctx, PhantomCiphertext ct,
                                             double value, double value_scale,
                                             double canonical_scale) {
    const auto& pctx = ctx.context();
    const PhantomPlaintext pt =
        obelisk::primitives::encode_scalar(ctx, value, ct.chain_index(), value_scale);
    multiply_plain_inplace(pctx, ct, pt);
    rescale_to_next_inplace(pctx, ct);
    ct.set_scale(canonical_scale);
    return ct;
}

// The public constant `value` as a ciphertext at `like`'s level and at `scale`,
// made with public operations only: like − like is the all-zero ciphertext,
// and add_plain puts the encoded constant in. Used only on non-default paths
// that need the numerator as a ciphertext before its first update.
inline PhantomCiphertext public_constant_ciphertext(const CkksContext& ctx,
                                                    const PhantomCiphertext& like,
                                                    double value, double scale) {
    const auto& pctx = ctx.context();
    PhantomCiphertext z = like;
    sub_inplace(pctx, z, like);
    z.set_scale(scale);
    add_plain_inplace(pctx, z,
                      obelisk::primitives::encode_scalar(ctx, value, z.chain_index(), scale));
    return z;
}

}  // namespace obelisk::blocks::softmax_common

#pragma once

// OBELISK addition (not present in vendored phantom-fhe).
//
// Multiply a CKKS ciphertext by an integer scalar IN-PLACE, WITHOUT consuming
// a multiplicative level (no rescale, no mod-switch).
//
// === Motivation ===
//
// Vendored phantom-fhe only exposes `multiply_plain_inplace`, which requires
// the constant to be encoded as a plaintext at the canonical CKKS scale δ.
// `ct × pt` then has scale δ², so a rescale is forced afterwards, consuming
// one multiplicative level. For integer constants this overhead is avoidable:
// the underlying kernel `multiply_scalar_rns_poly` (already used internally
// for BGV correction-factor balancing) multiplies each RNS coefficient by the
// integer scalar reduced mod q_i, with no scale change at the CKKS level.
//
// THOR / Liberate-FHE use exactly this primitive (`mult_int_scalar`) for
//   - GELU: post-mult by 64 to undo input pre-scaling by 1/64 (saves 1 level
//           in THOR composite GELU → depth 10 vs 11 (vs multiply_plain(1/64)+rescale))
//   - LayerNorm: `n × x_i`, `n × Σx_i²`, Goldschmidt-iteration scaling
//   - Softmax: scale-adjust between exp / inverse phases
//
// Reference: THOR/liberate/src/liberate/fhe/ckks_engine.py
//   def mult_int_scalar(self, ct, scalar, ...):
//       mont_scalar = [(int_scalar * R) % qi for qi in self.ctx.q]
//       (mont_enter_scalar then reduce_2q — no rescale)
//
// === Semantics ===
//
//   encrypted ← encrypted × scalar
//
//   - encrypted.scale()             unchanged
//   - encrypted.chain_index()       unchanged
//   - encrypted.coeff_modulus_size() unchanged
//   - 0 multiplicative level cost
//
// === Caveats ===
//
//   - Positive scalars only. For negative, caller composes with the existing
//     `negate_inplace`.
//   - Large `scalar` near a prime q_i (~46 bits for OBELISK's working primes)
//     can overflow the intermediate product inside the Barrett reduction.
//     Recommended bound: |scalar| ≤ 2^30 for typical CKKS parameter sets.
//     (THOR usages all fit: 64, 768, 2^6, etc.)
//   - Scale tracking: the underlying plaintext value is multiplied by `scalar`
//     but the CKKS scale field is unchanged. Downstream computations must be
//     aware that the logical value carries a `× scalar` factor (the standard
//     LN/Softmax usages account for this in their algebra).

#include "phantom.h"
#include "cuda_wrapper.cuh"

void multiply_int_scalar_inplace(
    const PhantomContext& context,
    PhantomCiphertext& encrypted,
    std::uint64_t scalar,
    const phantom::util::cuda_stream_wrapper& stream_wrapper =
        *phantom::util::global_variables::default_stream);

inline PhantomCiphertext multiply_int_scalar(
    const PhantomContext& context,
    const PhantomCiphertext& encrypted,
    std::uint64_t scalar,
    const phantom::util::cuda_stream_wrapper& stream_wrapper =
        *phantom::util::global_variables::default_stream) {
    PhantomCiphertext result = encrypted;
    multiply_int_scalar_inplace(context, result, scalar, stream_wrapper);
    return result;
}

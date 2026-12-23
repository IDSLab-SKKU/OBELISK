// OBELISK addition: in-place ciphertext × integer-scalar multiplication.
//
// Implementation strategy: directly invoke the existing kernel
// `multiply_scalar_rns_poly` (vendored at phantom-fhe/src/polymath.cu),
// which already handles per-prime Barrett reduction internally. No plaintext
// encoding, no rescale — chain_index and scale are intentionally preserved.
//
// Layout mirrors the in-place transforms in evaluate.cu (e.g. `negate_internal`).
// See include/evaluate_int_scalar.cuh for full rationale, semantics, caveats.

#include "evaluate_int_scalar.cuh"

#include "common.h"      // blockDimGlb (phantom::util)
#include "polymath.cuh"  // multiply_scalar_rns_poly

using namespace phantom::util;  // for blockDimGlb (matches vendored evaluate.cu)

void multiply_int_scalar_inplace(
    const PhantomContext& context,
    PhantomCiphertext& encrypted,
    std::uint64_t scalar,
    const phantom::util::cuda_stream_wrapper& stream_wrapper) {
    const auto& s = stream_wrapper.get_stream();

    auto& context_data = context.get_context_data(encrypted.chain_index());
    auto& parms = context_data.parms();
    auto& coeff_modulus = parms.coeff_modulus();
    const auto coeff_mod_size = coeff_modulus.size();
    const auto poly_degree = parms.poly_modulus_degree();
    const auto base_rns = context.gpu_rns_tables().modulus();
    const auto rns_coeff_count = poly_degree * coeff_mod_size;

    const std::uint64_t gridDimGlb = rns_coeff_count / blockDimGlb.x;

    for (std::size_t i = 0; i < encrypted.size(); i++) {
        multiply_scalar_rns_poly<<<gridDimGlb, blockDimGlb, 0, s>>>(
            encrypted.data() + i * rns_coeff_count,
            scalar,
            base_rns,
            encrypted.data() + i * rns_coeff_count,
            poly_degree,
            coeff_mod_size);
    }

    // scale and chain_index intentionally unchanged — this is the entire
    // point of the primitive vs. multiply_plain_inplace.
}

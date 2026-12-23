// Contract gate for primitives/encode_scalar.
// Encodes a known scalar at a fresh ciphertext's chain index and scale, decodes
// the plaintext, and checks every slot ≈ value. Exits 0 on pass, 1 on fail.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "encode_scalar.cuh"
#include "phantom.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    obelisk::CkksContext ctx(obelisk::CkksParams::test_minimal());
    const std::size_t slots = ctx.slot_count();
    const double scale = ctx.params().scale;

    // A fresh ciphertext to source a valid chain index.
    std::vector<double> zeros(slots, 0.0);
    PhantomPlaintext pt_seed;
    PhantomCiphertext ct;
    ctx.encoder().encode(ctx.context(), zeros, scale, pt_seed);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt_seed, ct);
    const std::size_t chain_index = ct.chain_index();

    constexpr double kValue = 3.14159;
    PhantomPlaintext pt =
        obelisk::primitives::encode_scalar(ctx, kValue, chain_index, scale);

    std::vector<double> decoded;
    ctx.encoder().decode(ctx.context(), pt, decoded);
    decoded.resize(slots);

    double max_err = 0.0;
    for (std::size_t i = 0; i < slots; ++i) {
        max_err = std::max(max_err, std::abs(decoded[i] - kValue));
    }

    constexpr double kThreshold = 1e-6;
    const bool ok = (max_err <= kThreshold);
    std::cout << "[encode_scalar] value=" << kValue
              << " chain_index=" << chain_index
              << " max|err|=" << max_err
              << " (<= " << kThreshold << ")  "
              << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

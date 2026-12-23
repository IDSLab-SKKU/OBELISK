#include "tanh_block.cuh"

#include "poly_eval.cuh"   // primitives::eval_poly_ps

#include <stdexcept>
#include <string>

namespace obelisk::blocks {

Tensor tanh_block(CkksContext&               ctx,
                  const Tensor&              X,
                  const std::vector<double>& coeffs) {
    if (X.empty()) throw std::runtime_error("tanh_block: empty input");
    if (coeffs.size() != 16 && coeffs.size() != 32)
        throw std::runtime_error("tanh_block: coeffs len must be 16 (deg<=15) or 32 (deg<=31), got " +
                                 std::to_string(coeffs.size()));
    const std::size_t cost = tanh_level_cost(coeffs.size());
    const std::size_t L_in = X[0].coeff_modulus_size();
    if (L_in < cost + 1)
        throw std::runtime_error("tanh_block: need level >= " +
                                 std::to_string(cost + 1) +
                                 ", got " + std::to_string(L_in));
    // Input scale may be near-canonical after upstream rescale; eval_poly_ps
    // snaps to canonical — only cross-ct uniformity is enforced here.
    for (std::size_t h = 1; h < X.size(); ++h) {
        if (X[h].chain_index() != X[0].chain_index())
            throw std::runtime_error("tanh_block: chain_index mismatch at ct " +
                                     std::to_string(h) + " (" +
                                     std::to_string(X[h].chain_index()) + " vs " +
                                     std::to_string(X[0].chain_index()) + ")");
        if (X[h].scale() != X[0].scale())
            throw std::runtime_error("tanh_block: scale mismatch at ct " + std::to_string(h));
    }

    const double canonical = ctx.params().scale;
    Tensor Y(X.size());
    for (std::size_t h = 0; h < X.size(); ++h) {
        Y[h] = primitives::eval_poly_ps(ctx, ctx.relin_key(), X[h],
                                        coeffs.data(), coeffs.size(), canonical);
    }
    return Y;
}

}  // namespace obelisk::blocks

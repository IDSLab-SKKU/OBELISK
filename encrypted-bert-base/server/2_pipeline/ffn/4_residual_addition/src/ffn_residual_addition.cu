#include "ffn_residual_addition.cuh"

#include "residual_add.cuh"   // blocks::residual_add_inplace
#include "phantom.h"          // mod_switch_to_inplace

#include <stdexcept>
#include <string>

namespace obelisk::pipeline {

namespace {

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) {
        throw std::runtime_error(
            "ffn_residual_addition: target_L=" + std::to_string(target_L) +
            " > X.L=" + std::to_string(start_L) +
            " (caller must mod-switch X down, not up)");
    }
    if (target_L == start_L) return;
    const std::size_t target_chain_index =
        cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) {
        mod_switch_to_inplace(ctx.context(), ct, target_chain_index);
    }
}

}  // namespace

Tensor ffn_residual_addition(CkksContext&  ctx,
                             Tensor        X,
                             const Tensor& Y_outer) {
    if (X.size() != Y_outer.size()) {
        throw std::runtime_error(
            "ffn_residual_addition: X.size()=" + std::to_string(X.size()) +
            " != Y_outer.size()=" + std::to_string(Y_outer.size()));
    }
    if (X.empty()) return X;

    const std::size_t L_target = Y_outer[0].coeff_modulus_size();
    const double canonical_scale = ctx.params().scale;

    // 1. modswitch X down to Y_outer's level (level-only, no rescale).
    modswitch_tensor_to_L(ctx, X, L_target);

    // 2. Snap X's scales to canonical to absorb FP drift accumulated by
    //    upstream rescales / modswitches. residual_add (= add_inplace) has no
    //    slack on scale mismatch.
    for (std::size_t c = 0; c < X.size(); ++c) {
        X[c].set_scale(canonical_scale);
    }

    // 3. Per-ct add. Y_outer is const-ref so make a local snap-copy where the
    //    per-ct add reads from (avoid mutating the caller's Y_outer).
    for (std::size_t c = 0; c < X.size(); ++c) {
        PhantomCiphertext y_c = Y_outer[c];
        y_c.set_scale(canonical_scale);
        blocks::residual_add_inplace(ctx, X[c], y_c);
        // Pin the result's scale (add inherits operand-A's scale, but
        // downstream BTS/LN often demand strict equality with canonical).
        X[c].set_scale(canonical_scale);
    }

    return X;
}

}  // namespace obelisk::pipeline

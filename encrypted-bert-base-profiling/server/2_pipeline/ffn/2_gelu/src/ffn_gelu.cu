#include "ffn_gelu.cuh"

#include "bias_add.cuh"    // blocks::bias_add_inplace
#include "gelu.cuh"        // blocks::gelu

#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk::pipeline {

Tensor ffn_gelu(CkksContext&               ctx,
                Tensor                     y_inter,
                const std::vector<double>& b_inter,
                double                     out_scale) {
    if (y_inter.empty()) {
        throw std::runtime_error("ffn_gelu: empty y_inter");
    }
    if (b_inter.size() != y_inter.size()) {
        throw std::runtime_error(
            "ffn_gelu: b_inter.size()=" + std::to_string(b_inter.size()) +
            " != y_inter.size()=" + std::to_string(y_inter.size()));
    }

    // Step 1: bias_add with 1/64-folded b_inter (matches the THOR GELU input
    // contract — Y_inter was scaled by 1/64 via the W_inter fold upstream,
    // so b_inter must be similarly scaled before the add).
    constexpr double kThorGeluFold = 1.0 / 64.0;
    std::vector<double> b_folded(b_inter.size());
    for (std::size_t i = 0; i < b_inter.size(); ++i) {
        b_folded[i] = b_inter[i] * kThorGeluFold;
    }
    blocks::bias_add_inplace(ctx, y_inter, b_folded);

    // Step 2: THOR composite GELU. Input is now s = Inter/64 at L=13;
    // output is GELU(Inter) at L=3 (= 13 − 10 levels).
    return blocks::gelu(ctx, y_inter, /*n_streams=*/1, out_scale);
}

}  // namespace obelisk::pipeline

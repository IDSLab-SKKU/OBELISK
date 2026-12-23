#include "ffn_intermediate.cuh"

#include "matmul_ptct.cuh"   // blocks::matmul_ptct

#include <stdexcept>
#include <string>

namespace obelisk::pipeline {

Tensor ffn_intermediate(
    CkksContext&                ctx,
    const Tensor&               input,
    const std::vector<double>&  W_inter,
    std::size_t                 H_out) {
    const std::size_t H_in = input.size();
    if (H_in == 0) {
        throw std::runtime_error("ffn_intermediate: empty input tensor");
    }
    const std::size_t expected = H_in * H_out;
    if (W_inter.size() != expected) {
        throw std::runtime_error(
            "ffn_intermediate: W_inter.size()=" + std::to_string(W_inter.size()) +
            " != H_in*H_out=" + std::to_string(expected));
    }

    return blocks::matmul_ptct(ctx, input, W_inter, H_out);
}

Tensor ffn_intermediate(
    CkksContext&                ctx,
    const Tensor&               input,
    const blocks::DevWeight&    W_inter,
    std::size_t                 H_out) {
    if (input.empty()) {
        throw std::runtime_error("ffn_intermediate(dev): empty input tensor");
    }
    // matmul_ptct(dev) validates W_inter's [H_in × H_out] shape.
    return blocks::matmul_ptct(ctx, input, W_inter, H_out);
}

}  // namespace obelisk::pipeline

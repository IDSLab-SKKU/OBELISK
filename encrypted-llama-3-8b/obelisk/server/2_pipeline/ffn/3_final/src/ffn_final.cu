#include "ffn_final.cuh"

#include "matmul_ptct.cuh"   // blocks::matmul_ptct

#include <stdexcept>
#include <string>

namespace obelisk::pipeline {

Tensor ffn_final(
    CkksContext&                ctx,
    const Tensor&               input,
    const std::vector<double>&  W_outer,
    std::size_t                 H_out) {
    const std::size_t H_in = input.size();
    if (H_in == 0) {
        throw std::runtime_error("ffn_final: empty input tensor");
    }
    const std::size_t expected = H_in * H_out;
    if (W_outer.size() != expected) {
        throw std::runtime_error(
            "ffn_final: W_outer.size()=" + std::to_string(W_outer.size()) +
            " != H_in*H_out=" + std::to_string(expected));
    }

    return blocks::matmul_ptct(ctx, input, W_outer, H_out);
}

Tensor ffn_final(
    CkksContext&                ctx,
    const Tensor&               input,
    const blocks::DevWeight&    W_outer,
    std::size_t                 H_out) {
    if (input.empty()) {
        throw std::runtime_error("ffn_final(dev): empty input tensor");
    }
    // matmul_ptct(dev) validates W_outer's [H_in × H_out] shape.
    return blocks::matmul_ptct(ctx, input, W_outer, H_out);
}

}  // namespace obelisk::pipeline

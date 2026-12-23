#include "self_output_projection.cuh"

#include "bias_add.cuh"      // blocks::bias_add_inplace
#include "matmul_ptct.cuh"   // blocks::matmul_ptct

#include <stdexcept>
#include <string>

namespace obelisk::pipeline {

Tensor self_output_projection(
    CkksContext&                ctx,
    const Tensor&               attn_out,
    const std::vector<double>&  W_O,
    const std::vector<double>&  b_O,
    std::size_t                 H_out) {
    const std::size_t H_in = attn_out.size();
    if (H_in == 0) {
        throw std::runtime_error("self_output_projection: empty attn_out tensor");
    }
    const std::size_t expected = H_in * H_out;
    if (W_O.size() != expected) {
        throw std::runtime_error(
            "self_output_projection: W_O.size()=" + std::to_string(W_O.size()) +
            " != H_in*H_out=" + std::to_string(expected));
    }
    if (b_O.size() != H_out) {
        throw std::runtime_error(
            "self_output_projection: b_O.size()=" + std::to_string(b_O.size()) +
            " != H_out=" + std::to_string(H_out));
    }

    // Step 1: AttnOut · W_O (drops 1 level via the matmul's internal rescale).
    Tensor Y_O = blocks::matmul_ptct(ctx, attn_out, W_O, H_out);
    // Step 2: + b_O broadcast (plain add — level/scale preserving).
    blocks::bias_add_inplace(ctx, Y_O, b_O);
    return Y_O;
}

Tensor self_output_projection(
    CkksContext&                ctx,
    const Tensor&               attn_out,
    const blocks::DevWeight&    W_O,
    const std::vector<double>&  b_O,
    std::size_t                 H_out) {
    if (attn_out.empty()) {
        throw std::runtime_error("self_output_projection(dev): empty attn_out tensor");
    }
    if (b_O.size() != H_out) {
        throw std::runtime_error(
            "self_output_projection(dev): b_O.size()=" + std::to_string(b_O.size()) +
            " != H_out=" + std::to_string(H_out));
    }
    // matmul_ptct(dev) validates W_O's [H_in × H_out] shape.
    Tensor Y_O = blocks::matmul_ptct(ctx, attn_out, W_O, H_out);
    blocks::bias_add_inplace(ctx, Y_O, b_O);
    return Y_O;
}

}  // namespace obelisk::pipeline

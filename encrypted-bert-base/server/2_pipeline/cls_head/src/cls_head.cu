#include "cls_head.cuh"

#include "bias_add.cuh"
#include "matmul_ptct.cuh"
#include "tanh_block.cuh"

#include <stdexcept>
#include <string>

namespace obelisk::pipeline {

Tensor cls_head(CkksContext& ctx, const Tensor& x, const ClsHeadWeights& w) {
    const std::size_t H = x.size();
    if (H == 0) throw std::runtime_error("cls_head: empty input");
    // Validate coeffs length BEFORE cls_head_level_cost (whose ternary maps
    // any invalid length to 6/7 unvalidated) and before the expensive
    // 768x768 pooler matmul (tanh_block would only throw after it).
    if (w.tanh_coeffs.size() != 16 && w.tanh_coeffs.size() != 32)
        throw std::runtime_error("cls_head: tanh_coeffs len must be 16 or 32, got " +
                                 std::to_string(w.tanh_coeffs.size()));
    const std::size_t n_labels = w.bc.size();
    if (w.Wp_scaled.size() != H * H)
        throw std::runtime_error("cls_head: Wp_scaled.size()=" +
                                 std::to_string(w.Wp_scaled.size()) +
                                 " != H*H=" + std::to_string(H * H));
    if (w.bp_scaled.size() != H)
        throw std::runtime_error("cls_head: bp_scaled.size()=" +
                                 std::to_string(w.bp_scaled.size()) +
                                 " != H=" + std::to_string(H));
    if (n_labels == 0) throw std::runtime_error("cls_head: bc empty");
    if (w.Wc.size() != H * n_labels)
        throw std::runtime_error("cls_head: Wc.size()=" +
                                 std::to_string(w.Wc.size()) +
                                 " != H*n_labels=" + std::to_string(H * n_labels));
    const std::size_t cost = cls_head_level_cost(w);
    if (x[0].coeff_modulus_size() < cost + 1)
        throw std::runtime_error("cls_head: need level >= " +
                                 std::to_string(cost + 1) + ", got " +
                                 std::to_string(x[0].coeff_modulus_size()));

    // pooler: t = x · (W_p/W_win) + b_p/W_win          (L → L−1)
    Tensor t = blocks::matmul_ptct(ctx, x, w.Wp_scaled, H);
    blocks::bias_add_inplace(ctx, t, w.bp_scaled);

    // tanh(W_win · t) via per-task poly                 (−tanh_level_cost)
    Tensor a = blocks::tanh_block(ctx, t, w.tanh_coeffs);

    // classifier: logits = a · W_c + b_c                (−1)
    Tensor logits = blocks::matmul_ptct(ctx, a, w.Wc, n_labels);
    blocks::bias_add_inplace(ctx, logits, w.bc);
    return logits;
}

}  // namespace obelisk::pipeline

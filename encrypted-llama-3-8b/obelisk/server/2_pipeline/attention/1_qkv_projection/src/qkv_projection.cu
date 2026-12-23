#include "qkv_projection.cuh"

#include "matmul_ptct.cuh"   // blocks::matmul_ptct

#include <stdexcept>
#include <string>

namespace obelisk::pipeline {

namespace {

void check_W(const char*                  name,
             const std::vector<double>&   W,
             std::size_t                  H_in,
             std::size_t                  H_out) {
    const std::size_t expected = H_in * H_out;
    if (W.size() != expected) {
        throw std::runtime_error(
            std::string("qkv_projection: ") + name + ".size()=" +
            std::to_string(W.size()) + " != H_in*H_out=" +
            std::to_string(expected));
    }
}

// Return a copy of `input` modswitched DOWN to L=v_target_L+1 so the V matmul
// (which rescales once) lands V at L=v_target_L. No-op copy if v_target_L is 0
// or already ≥ input level (modswitch can only drop moduli, never add).
Tensor v_input_at(CkksContext& ctx, const Tensor& input, std::size_t v_target_L) {
    Tensor v_in = input;                       // deep copy (ct vector)
    if (v_target_L == 0) return v_in;
    const std::size_t want = v_target_L + 1;   // matmul drops one level
    for (auto& ct : v_in) {
        while (ct.coeff_modulus_size() > want) {
            mod_switch_to_next_inplace(ctx.context(), ct);
        }
    }
    return v_in;
}

}  // namespace

QKV qkv_projection(CkksContext& ctx,
                   const Tensor& input,
                   const std::vector<double>& W_Q,
                   const std::vector<double>& W_K,
                   const std::vector<double>& W_V,
                   const AttentionConfig& cfg,
                   std::size_t v_target_L) {
    const std::size_t H_in  = input.size();
    const std::size_t H_out = cfg.hidden();
    if (H_in == 0) {
        throw std::runtime_error("qkv_projection: empty input tensor");
    }
    check_W("W_Q", W_Q, H_in, H_out);
    check_W("W_K", W_K, H_in, H_out);
    check_W("W_V", W_V, H_in, H_out);

    // Three independent Pt-Ct matmuls. matmul_ptct is multi-head agnostic;
    // the head split is a free reinterpretation downstream. We deliberately
    // run the *full* H_out=768 matmul rather than 12 head-shaped 768×64 calls
    // — measured faster on H200 than head-shaped calls.
    // Q/K stay at the full input level (deep QK^T chain). V is born low when
    // v_target_L is set (it only feeds sm_v, which aligns it down anyway).
    QKV out;
    out.q = blocks::matmul_ptct(ctx, input, W_Q, H_out);
    out.k = blocks::matmul_ptct(ctx, input, W_K, H_out);
    Tensor v_in = v_input_at(ctx, input, v_target_L);
    out.v = blocks::matmul_ptct(ctx, v_in, W_V, H_out);
    return out;
}

QKV qkv_projection(CkksContext& ctx,
                   const Tensor& input,
                   const blocks::DevWeight& W_Q,
                   const blocks::DevWeight& W_K,
                   const blocks::DevWeight& W_V,
                   const AttentionConfig& cfg,
                   std::size_t v_target_L) {
    const std::size_t H_out = cfg.hidden();
    if (input.empty()) {
        throw std::runtime_error("qkv_projection(dev): empty input tensor");
    }
    // matmul_ptct(dev) validates each DevWeight's [H_in × H_out] shape.
    // V born low when v_target_L set (only sm_v consumes it). Q/K stay high.
    QKV out;
    out.q = blocks::matmul_ptct(ctx, input, W_Q, H_out);
    out.k = blocks::matmul_ptct(ctx, input, W_K, H_out);
    Tensor v_in = v_input_at(ctx, input, v_target_L);
    out.v = blocks::matmul_ptct(ctx, v_in, W_V, H_out);
    return out;
}

}  // namespace obelisk::pipeline

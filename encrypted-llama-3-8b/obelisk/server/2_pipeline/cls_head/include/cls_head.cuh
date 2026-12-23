#pragma once

// Pipeline: cls_head — pooler(PtCt matmul) → tanh(poly) → classifier(PtCt
// matmul) entirely on ciphertext.
// Output: n_labels ciphertexts; the CLS logits live in the first `batch`
// slots of each ct. The server ships ONLY these — n_labels ct (2 for the
// GLUE binary tasks) instead of 768.

#include "ckks_context.cuh"
#include "codec.cuh"       // obelisk::Tensor
#include "tanh_block.cuh"  // blocks::tanh_level_cost

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Invariant: the W_win used to prescale Wp_scaled/bp_scaled must equal the
// window baked into tanh_coeffs (see tanh_block.cuh) — a mismatched pair
// passes all shape/level checks and silently degrades accuracy.
// n_labels := bc.size().
struct ClsHeadWeights {
    std::vector<double> Wp_scaled;    // [768*768] row-major = W_p_folded / W_win
    std::vector<double> bp_scaled;    // [768]     = b_p_folded / W_win
    std::vector<double> tanh_coeffs;  // [16 or 32] monomial low-to-high (per-task)
    std::vector<double> Wc;           // [768*n_labels] row-major
    std::vector<double> bc;           // [n_labels]
};

// Levels consumed end-to-end: pooler 1 + tanh_level_cost(coeffs) + classifier 1
// (= 6 for a deg<=15 tanh fit, 7 for deg<=31). Assumes a valid coeffs length
// (16/32) — returns 6/7 unvalidated otherwise (cls_head checks length first).
inline std::size_t cls_head_level_cost(const ClsHeadWeights& w) {
    return 2 + blocks::tanh_level_cost(w.tanh_coeffs.size());
}

// x: 768 ct (γ-folded LN2_out), all same chain_index,
// level >= cls_head_level_cost(w) + 1.
// Returns bc.size() logit ciphertexts at input level − cls_head_level_cost(w).
Tensor cls_head(CkksContext& ctx, const Tensor& x, const ClsHeadWeights& w);

}  // namespace obelisk::pipeline

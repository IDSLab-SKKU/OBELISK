#pragma once

// Block: tanh — element-wise polynomial tanh on a column-packed Tensor.
// Input is PRE-SCALED t = z / W_win (caller folds 1/W_win into
// the upstream pooler weights, level-free). coeffs = per-task coefficient-
// bounded monomial fit of tanh(W_win * t) on [-1, 1], low-to-high, length
// 16 (deg<=15 fit) or 32 (deg<=31 fit — calibration selects).

#include "ckks_context.cuh"
#include "codec.cuh"   // obelisk::Tensor

#include <cstddef>
#include <vector>

namespace obelisk::blocks {

// Levels consumed by eval_poly_ps for the accepted coeff counts:
// 16 (deg<=15) -> 4, 32 (deg<=31) -> 5.
inline constexpr std::size_t tanh_level_cost(std::size_t n_coeffs) {
    return n_coeffs <= 16 ? 4 : 5;
}

// Y[c] = q(X[c]). Throws if X empty, chain indices or scales disagree
// across X, coeffs.size() not 16 or 32, or input level <
// tanh_level_cost(coeffs.size()) + 1.
// Named tanh_block (not tanh) to avoid collision with <cmath>'s global ::tanh.
Tensor tanh_block(CkksContext&               ctx,
                  const Tensor&              X,
                  const std::vector<double>& coeffs);

}  // namespace obelisk::blocks

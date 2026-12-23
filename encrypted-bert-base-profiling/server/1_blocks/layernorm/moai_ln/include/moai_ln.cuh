#pragma once

// moai_ln — MOAI's LayerNorm as the (4,21,1) inherited path uses it
// (OBELISK_INHERITED=1; "LayerNorm from MOAI at 20 levels").
//
// Port of MOAI's layernorm() (MOAI_GPU source/non_linear_func/layernorm.cuh):
// no partial bootstrap, the whole tensor waits while the statistics ciphertext
// runs invert_sqrt(var, 4, 2).
//
//   step                                   levels   output L (input L)
//   S = Σ x_h                               0        L
//   d_h = 768·x_h − S                       1        L−1
//   var = Σ d_h² (one relin), /768²         2        L−3      (= H·σ²)
//   r₀ = −1.29054537e-4·var + 0.129054537   1        L−4
//   4 Newton r ← 1.5r − 0.5·var·r³          8        L−12     (2 levels each)
//   Goldschmidt ×2, then ×2                 6        L−18
//   n_h = d_h · r · (out_scale/√768)        2        L−20
//
// γ,β stay folded into the consumer weights (the deployed affine fold), so
// the output is the normalized n = (x−μ)/σ times out_scale. out_scale lets the
// caller emit n/P for the bootstrap that follows at no level cost.
// eps is added as H·eps to var, which makes the result equal to standard LN.
// OBELISK_INH_LN_VSCALE=c (default 1) inverts var/c and multiplies the output by
// 1/√c, both folded into constants already multiplied (no level, no op).

#include "ckks_context.cuh"
#include "codec.cuh"   // Tensor

#include <cstddef>

namespace obelisk::blocks::moai_ln {

inline constexpr std::size_t kMoaiLnLevelCost = 20;

Tensor layernorm(CkksContext& ctx,
                 Tensor       input,
                 double       eps,
                 double       out_scale);

}  // namespace obelisk::blocks::moai_ln

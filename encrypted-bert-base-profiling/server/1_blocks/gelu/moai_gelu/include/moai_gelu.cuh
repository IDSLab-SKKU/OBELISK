#pragma once

// moai_gelu — MOAI's GELU (gelu_v2) for the inherited baseline's MOAI row
// (OBELISK_INHERITED=1 OBELISK_INH_GELU=moai).
//
// Port of MOAI_GPU src/include/source/non_linear_func/gelu_other.cuh::gelu_v2.
// Same polynomial (the 25 coefficients below, verbatim), same evaluation order
// (power tree x², x⁴, x⁸, x¹⁶ by squaring, then x³…x²⁴ by the seven product
// loops of gelu_v2, then Σ cₖ·xᵏ for k = 1..24 in that order, then + c₀), same
// operation count and the same level consumption:
//
//   step                                   levels   output L (input L)
//   t = x·s₀  (s₀ = 0.1)                    1        L−1
//   t², t⁴, t⁸, t¹⁶ (square)                4        L−2 … L−5
//   t³ t⁵ t⁹ t¹⁷ / t⁶ t¹⁰ t¹⁸ / t⁷ t¹¹ t¹⁹ /
//   t¹² t²⁰ / t¹³ t²¹ / t¹⁴ t²² / t¹⁵ t²³ / t²⁴  (no extra level: deepest L−6)
//   Σ (cₖ·10ᵏ)·tᵏ, k = 1..24 (pmul+rescale)  1        L−7
//   + c₀                                    0        L−7
//
// MOAI calls it at L = 9 (FFN: mod-switch 21 → 10, FC1 10 → 9, GELU 9 → 2,
// FC2 2 → 1), which is what MOAI's paper (Table 3) lists as 9 → 2.
//
// Per call (one ciphertext): 23 ct·ct multiplications, 23 relinearizations,
// 48 rescales (1 + 23 + 24), 25 plaintext multiplications, 23 ct additions,
// 1 plaintext addition, 0 rotations. See spec.md.
//
// Glue (no change to the arithmetic):
//   in_scale  — the input ciphertext holds in_scale·x. The folded_12L bundle
//               folds 1/64 into FC1 (THOR's GELU contract), so the inherited
//               path passes 1/64; the first plaintext multiplication then uses
//               s₀/in_scale instead of s₀ and still produces t = 0.1·x.
//   out_scale — returns out_scale·P(x); folded into the 25 coefficients (the
//               inherited schedule emits the FFN output /P for the bootstrap
//               after the FFN residual). No operation or level.
//   scale     — MOAI overwrites every term's scale with the canonical scale
//               before adding (x_n[i].scale() = scale). The real scale after a
//               rescale is s²/q with q a 46-bit prime off 2^46 by up to
//               ~6.5e-7, so each term carries a slightly different factor and
//               the degree-24 terms (up to ~5e7 at |x| = 20) no longer cancel.
//               By default this port keeps the true scale: each coefficient
//               plaintext is encoded at the scale that lands its term exactly
//               on the canonical scale (same encodes, same ops).
//               OBELISK_INH_MOAI_GELU_SNAP=1 reproduces MOAI's overwrite.

#include "ckks_context.cuh"
#include "codec.cuh"   // obelisk::Tensor

#include <cstddef>

namespace obelisk::blocks::moai_gelu {

inline constexpr std::size_t kMoaiGeluLevelCost = 7;
inline constexpr int         kMoaiGeluDegree    = 24;
inline constexpr double      kMoaiGeluS0        = 0.1;

// gelu_other.cuh l.24–29, high → low (index 0 is the x²⁴ coefficient).
inline constexpr double kMoaiGeluCoeffHighToLow[kMoaiGeluDegree + 1] = {
    3.18006986e-24, 5.70792114e-22, 3.97205561e-20, 1.31854608e-18,
    1.64153184e-17, -2.33052347e-16, -9.78309547e-15, -6.72238500e-14,
    1.43093357e-12, 2.41129634e-11, -4.00991558e-11, -3.06661368e-09,
    -1.00479838e-08, 2.05368974e-07, 1.25666834e-06, -7.76703686e-06,
    -6.75419265e-05, 1.62401656e-04, 1.97100905e-03, -1.70511673e-03,
    -3.22621248e-02, 7.22135066e-03, 3.39374355e-01, 4.92938360e-01, 1.21149468e-02};

// One ciphertext. Input L ≥ kMoaiGeluLevelCost + 1; output L = input L − 7,
// at the canonical scale.
PhantomCiphertext gelu_one(CkksContext&             ctx,
                           const PhantomCiphertext& x,
                           double                   in_scale  = 1.0,
                           double                   out_scale = 1.0);

// Element-wise over a Tensor (all ciphertexts at the same level).
Tensor gelu(CkksContext&  ctx,
            const Tensor& input,
            double        in_scale  = 1.0,
            double        out_scale = 1.0);

}  // namespace obelisk::blocks::moai_gelu

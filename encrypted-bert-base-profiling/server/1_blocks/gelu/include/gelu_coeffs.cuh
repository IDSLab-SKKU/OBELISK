#pragma once

// GELU polynomial coefficients — **THOR composite** (THOR, CCS'25).
//
// Approximation:
//
//     s        = x / 64
//     comp     = p2(p1(s))                  (composite tanh proxy, × 0.5 inside p2)
//     GELU(x) ≈ x · (comp + 0.5)
//
// p1 is **deg-15**, p2 is **deg-28**. Both stored in **monomial basis,
// low-to-high** (c_0 first), matching the Paterson–Stockmeyer evaluator in
// `gelu.cu`. The 0.5 of `0.5·tanh + 0.5` is folded into p2 (its output is
// comp = Φ(x) − 0.5 directly; the final mult adds kGeluFinalShift = 0.5).
// See the per-coefficient block below for the deg-15 ∘ deg-28 rationale.
//
// Level cost (Paterson–Stockmeyer evaluator):
//
//     4   p1(s) deg-15    baby x², x³ + giants x⁴, x⁸ (no x¹⁶, deg<16)  4 rescale
//     5   p2(p1) deg-28   baby + giants x⁴, x⁸, x¹⁶                     5 rescale
//     0   x = s · 64      mult_int_scalar (no rescale, no level)
//     1   final mult      x · (comp + 0.5)                              rescale
//    ───
//     10   (= kGeluLevelCost)
//
// Output chain_index = input chain_index − 10.
//
// === Input contract ===
//
// The block receives `s = x / 64` (pre-scaled by the caller), NOT the raw
// pre-GELU activation `x`. The 1/64 scaling is folded into the upstream
// FFN1 weight matrix and bias offline:
//
//     W'_FFN1 = W_FFN1 · (1/64)        # also fold into bias
//     b'_FFN1 = b_FFN1 · (1/64)
//
// so that `s = W'_FFN1 · h + b'_FFN1 = (W_FFN1 · h + b_FFN1) / 64 = x / 64`.
//
// Inside the block, `x` is recovered at zero level cost via
//     x = multiply_int_scalar(s, 64)
// (see `phantom-fhe-patch/include/evaluate_int_scalar.cuh`).
//
// This matches THOR's pattern (CCS'25, `THOR/src/thor/nonlinear/gelu.py`):
// `x0_scaled = engine.mult_int_scalar(x0, 64)` — and saves the 1 level
// that an in-block `multiply_plain(1/64)` + rescale would consume.
//
// Why composite vs a single erf-deg-47 poly: composite f1 contracts the input
// domain (B_r-style), so positive outliers saturate to z (= GELU(z) for large
// positives) without an upstream clip block — but ONLY inside the fit window
// Inter ∈ [-64, +150] (deg-15 p1 extrapolates/diverges outside it). The
// measured all-layer envelope is [-61.5, +139.6] (4 GLUE × 12 layers), so the
// window has margin on both sides.

#include <cstddef>

namespace obelisk::blocks {

// THOR composite refit for the FULL 12-layer Inter envelope, at **10 levels**.
//
//   p1 = deg-15  (PS depth 4)   } level cost = 4 + 5 + 1(final mult) = 10
//   p2 = deg-28  (PS depth 5)   }   (= kGeluLevelCost)
//
// Both Chebyshev-fit over x = Inter ∈ [-64, +150] (s = x/64). That domain
// covers the *measured* all-layer envelope [-61.5, +139.6] (4 GLUE tasks ×
// 12 layers; layers 9-10 carry the +140 positive outliers) with margin.
//
// Why deg-15 ∘ deg-28 and not THOR's deg-31 ∘ deg-27:
//   - deg-15 p1 (PS depth 4, no x¹⁶) saves 1 level vs THOR's deg-31 (depth 5)
//     → GELU is 10 levels, enabling the 1-BTS-per-half-layer FFN schedule.
//   - deg-15 p1 ALONE (with THOR's deg-27 p2) loses ~1.3pp on QNLI: the
//     +140 outliers exceed what deg-15 can contract as well as deg-31.
//   - bumping p2 to deg-28 is FREE (deg 16…31 all need x¹⁶ → PS depth 5);
//     the extra p2 expressiveness recovers deg-31-grade accuracy.
//
// Validation (OBELISK cascade, rotation-free baseline LN/softmax, n=2000):
//        sst2   qnli   rte   mrpc      composite max|err| over [-62,140]
//   d31  0.00  -0.10  0.00  +0.25      0.007  (11 levels)
//   THIS -0.11 -0.15  0.00   0.00      0.026  (10 levels, cos 0.99999999)
//
// WARNING: valid ONLY for Inter ∈ [-64, +150]. A deg-15 polynomial extrapolates
// and DIVERGES outside its fit domain (a tight fit to [-62,140] without margin
// NaN'd the plaintext cascade). The upstream FFN1 weight scale (1/64) and any
// future model must keep Inter inside this window.
inline constexpr std::size_t kGeluP1Degree   = 15;
inline constexpr std::size_t kGeluP1NumCoeffs = kGeluP1Degree + 1;   // 16

inline constexpr std::size_t kGeluP2Degree   = 31;   // 32-coeff array; effective deg 28 (c_29..c_31 = 0)
inline constexpr std::size_t kGeluP2NumCoeffs = kGeluP2Degree + 1;   // 32

inline constexpr std::size_t kGeluLevelCost = 10;

// Pre-scale factor that the upstream FFN1 weights must fold (W_FFN1 · 1/64,
// b_FFN1 · 1/64). The GELU block itself does NOT apply this — it expects the
// input to already be `s = x / 64`. Recovery of `x` for the final mult happens
// at zero level cost via `multiply_int_scalar(s, kGeluInputUnscale)`.
inline constexpr double kGeluInputScale  = 1.0 / 64.0;   // for upstream weight folding
inline constexpr std::uint64_t kGeluInputUnscale = 64;   // for in-block int-scalar recovery

// p1 monomial, low-to-high (c_0, c_1, …, c_15). Chebyshev-fit of THOR's
// deg-31 p1 over s ∈ [-1, 150/64] = [-1.0, 2.344] (= Inter ∈ [-64, +150]).
// max|coef| ≈ 192.
inline constexpr double kGeluP1Coeffs[kGeluP1NumCoeffs] = {
    -1.1105723244391186e-02, +6.8295827451686790e+00, -4.4334751368444092e-01, -4.3093271954146481e+01,
    +1.4459933961382752e+01, +1.3511853128281831e+02, -8.6063087157969221e+01, -1.9178360894544446e+02,
    +1.9246645358187396e+02, +9.0039288073561281e+01, -1.7733958807173187e+02, +3.9679562770170989e+01,
    +4.7946661983107767e+01, -3.5025129305021764e+01, +9.1715219262874648e+00, -8.8300601845110727e-01,
};

// p2 monomial, low-to-high (c_0 … c_31). **Effective degree 28** (c_29..c_31 = 0):
// the meaningful fit is the deg-28 Chebyshev-refit mapping p1's output →
// comp = Φ(x) − 0.5 (the 0.5 scaling is already inside these coefficients, so
// the final mult is `x · (p2_out + kGeluFinalShift)`).
// p1_out ∈ [-1.17, 1.19]; max|coef| ≈ 2.0e5, max PS intermediate ≈ 3.3e7
// (THOR's deg-27 ≈ 1.6e7 — ~2×; deg-30/31 would be ~1.2e8/1.9e8 → too noisy:
// they failed the FFN-GELU-5ds max|e| gate, deg-28 passes).
// PADDING: the PS evaluator splits coeffs into 4-blocks and rejects a
// 1-coefficient leftover chunk. deg-28 → 29 coeffs = 7·4+1 fails, so we pad
// with 3 trailing zeros → 32 = 8·4 (the zeros are no-ops; conditioning stays
// deg-28's). (deg+1) mod 4 must ≠ 1.
inline constexpr double kGeluP2Coeffs[kGeluP2NumCoeffs] = {
    +4.1301188879054901e-02, +3.6743048124969295e+00, -1.6921853083771656e+00, -4.8160183235457907e+01,
    +3.1512453779817125e+01, +4.9007886645451890e+02, -3.4020021875136678e+02, -3.3109129719488719e+03,
    +2.3313727430218596e+03, +1.5112517025207926e+04, -1.0680761803573823e+04, -4.7857295902477752e+04,
    +3.3863951167107152e+04, +1.0734216653608659e+05, -7.6020668007014436e+04, -1.7260871357982428e+05,
    +1.2236950948785599e+05, +1.9946699898932688e+05, -1.4159449916895054e+05, -1.6414402825406208e+05,
    +1.1670020837346731e+05, +9.3813900171705056e+04, -6.6815129727347652e+04, -3.5377765165826197e+04,
    +2.5244978954286740e+04, +7.9129479499284698e+03, -5.6582958168364885e+03, -7.9490765003418016e+02,
    +5.6967236062817403e+02, +0.0000000000000000e+00, +0.0000000000000000e+00, +0.0000000000000000e+00,
};

// Final mult shift: composite outputs `comp + 0.5`, so we add 0.5 just
// before the `x · (...)` multiply.
inline constexpr double kGeluFinalShift = 0.5;

// ── Inherited THOR composite (OBELISK_INHERITED=1 or OBELISK_GELU_THOR31=1) ──
// THOR's own p1 deg-31 ∘ p2 deg-27 at **11 levels** (5 + 5 + 1), the operator
// the (4,21,1) baseline inherits (paper l.204). Same contract as above: input
// s = x/64, GELU(x) = x·(p2(p1(s)) + 0.5), p2 carries THOR's 0.5. Coefficients
// copied from THOR's GELU (high-to-low there, low-to-high here). Default off;
// the deployed path never reads these.
inline constexpr std::size_t kGeluThorP1NumCoeffs = 32;   // deg-31, PS depth 5
inline constexpr std::size_t kGeluThorP2NumCoeffs = 28;   // deg-27, PS depth 5
inline constexpr std::size_t kGeluThorLevelCost   = 11;

inline constexpr double kGeluThorP1Coeffs[kGeluThorP1NumCoeffs] = {
    +1.62838703e-02, +8.74311855e+00, -2.36515790e+00, -9.06754761e+01,
    +4.94610178e+01, +4.79663919e+02, -3.66781716e+02, -1.27836230e+03,
    +1.27394360e+03, +1.73583957e+03, -2.31059465e+03, -9.95421415e+02,
    +2.21728878e+03, -1.26278856e+02, -1.01400159e+03, +3.66720281e+02,
    +1.28686741e+02, -8.48849601e+01, +1.82574621e+01, -1.36433727e+01,
    +5.67745523e+00, -5.40759203e-01, +4.54014410e-01, -2.04634786e-01,
    -1.91827040e-02, -1.05277477e-02, +8.92295204e-03, +2.24431193e-03,
    -3.80912692e-04, -5.83533517e-04, +1.64454894e-04, -1.06240033e-05,
};

inline constexpr double kGeluThorP2Coeffs[kGeluThorP2NumCoeffs] = {
    0.5 * -9.45171527e-02, 0.5 * +5.78392852e+00, 0.5 * +2.58122977e+00, 0.5 * -4.91918227e+01,
    0.5 * -3.24499570e+01, 0.5 * +3.54452276e+02, 0.5 * +2.41693754e+02, 0.5 * -1.84658407e+03,
    0.5 * -1.16901058e+03, 0.5 * +6.94169727e+03, 0.5 * +3.84972853e+03, 0.5 * -1.89514802e+04,
    0.5 * -8.87673890e+03, 0.5 * +3.77866438e+04, 0.5 * +1.45532495e+04, 0.5 * -5.51326382e+04,
    0.5 * -1.70371505e+04, 0.5 * +5.86197512e+04, 0.5 * +1.41297616e+04, 0.5 * -4.48145152e+04,
    0.5 * -8.10435126e+03, 0.5 * +2.39579397e+04, 0.5 * +3.05629446e+03, 0.5 * -8.49256169e+03,
    0.5 * -6.81621043e+02, 0.5 * +1.79197364e+03, 0.5 * +6.81076279e+01, 0.5 * -1.70270667e+02,
};

}  // namespace obelisk::blocks

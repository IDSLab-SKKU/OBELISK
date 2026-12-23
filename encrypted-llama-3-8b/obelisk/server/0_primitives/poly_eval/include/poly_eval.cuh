#pragma once

// Primitive: poly_eval — Paterson–Stockmeyer polynomial evaluator on a
// ciphertext.
//
// Evaluates p(x) = Σ c_n · x^n where coeffs = [c_0, c_1, …, c_{d}] (low-to-
// high order) on a single input ciphertext. Caller should pad coeffs to a
// multiple of 4 for chunk alignment (the THOR GELU convention).
//
// Depth cost (levels consumed):
//   degree ≤ 15 → 4 levels (no x¹⁶ giant step)
//   degree ≤ 31 → 5 levels (x¹⁶ giant step required)
//
// Lives in 0_primitives/ so both gelu and (future) layernorm invsqrt can share
// one implementation without violating the "blocks don't call blocks" rule.

#include "ckks_context.cuh"
#include "phantom.h"

#include <cstddef>

namespace obelisk::primitives {

// Paterson–Stockmeyer evaluation of a monomial polynomial (coeffs low-to-high,
// length d_plus_1; caller pads to a multiple of 4 for chunk alignment). Depth:
// 4 levels for deg ≤ 15, 5 for deg ≤ 31. Returns p(x) at scale=canonical_scale.
PhantomCiphertext eval_poly_ps(CkksContext&           ctx,
                               const PhantomRelinKey& relin,
                               PhantomCiphertext      x,
                               const double*          coeffs,
                               std::size_t            d_plus_1,
                               double                 canonical_scale);

// Scale-exact Paterson–Stockmeyer (same op sequence and depth as eval_poly_ps).
// eval_poly_ps snaps every rescaled ciphertext to canonical_scale, but a rescale
// divides by the actual prime q (|q − 2^46|/2^46 up to ~6.5e-7), so the label
// drifts from the true scale; terms that should cancel then carry slightly
// different factors. Here no ciphertext is snapped: each coefficient plaintext is
// encoded at the scale that makes its rescaled term land exactly on the scale of
// the term it is added to, and the result lands exactly on `target_scale`.
// Used by the GELU block under OBELISK_GELU_EXACT_SCALE=1 (default OFF).
PhantomCiphertext eval_poly_ps_exact(CkksContext&           ctx,
                                     const PhantomRelinKey& relin,
                                     PhantomCiphertext      x,
                                     const double*          coeffs,
                                     std::size_t            d_plus_1,
                                     double                 target_scale);

// Baby-step giant-step evaluation of a Chebyshev series p(x) = Σ c_n T_n(x) on
// x ∈ [−1, 1] (coeffs low-to-high, n = degree + 1 ≤ 128). Baby steps T_1..T_7,
// giant steps T_8, T_16, T_32, T_64; p is split recursively as q·T_m + r with
// T_m·T_j = (T_{m+j} + T_{|m−j|})/2. Depth: 5 levels for degree ≤ 24, 6 for ≤ 48,
// 7 for ≤ 96, 8 for ≤ 127 (= cheb_bsgs_depth). Every rescaled ciphertext is
// snapped to canonical_scale, as in eval_poly_ps. Added for the
// per-layer LLaMA SiLU windows (degree up to 127).
PhantomCiphertext eval_cheb_bsgs(CkksContext&           ctx,
                                 const PhantomRelinKey& relin,
                                 PhantomCiphertext      x,
                                 const double*          coeffs,
                                 std::size_t            n,
                                 double                 canonical_scale);

// Levels eval_cheb_bsgs consumes for n coefficients.
std::size_t cheb_bsgs_depth(std::size_t n);

// The prime a rescale at `chain_index` divides by.
double rescale_prime(const PhantomContext& pctx, std::size_t chain_index);

}  // namespace obelisk::primitives

#pragma once

// Block: gelu — element-wise THOR composite GELU on a column-packed Tensor.
//
// Brief summary:
//   - Approximation: THOR composite (CCS'25 — `THOR/src/thor/nonlinear/gelu.py`).
//        s = x / 64                          (pre-scaled by caller — see input contract)
//        comp = p2(p1(s))                    (× 0.5 baked into p2)
//        x = multiply_int_scalar(s, 64)      (0-level recovery)
//        GELU(x) ≈ x · (comp + 0.5)
//     Coefficients in `gelu_coeffs.cuh` (single source of truth). p1 deg-15,
//     p2 deg-28, both monomial low-to-high (refit over Inter ∈ [-64, +150]).
//   - Evaluator: Paterson–Stockmeyer (baby steps x², x³, giant x⁴, x⁸, x¹⁶).
//   - Input contract: input ct = s = x/64 (caller folds 1/64 into upstream
//     FFN1 weights as W'_FFN1 = W_FFN1·(1/64), b'_FFN1 = b_FFN1·(1/64)).
//     No clip prelude — composite saturates positive outliers (up to ~+150)
//     via p1 domain contraction. Negative safe floor ≈ −64 (on the un-scaled
//     x, i.e., s ≥ −1). The caller's responsibility.
//   - Levels: coeff_modulus_size ≥ kGeluLevelCost + 1 (= 11).
//     Output retains coeff_modulus_size − 10 primes.
//
// Same packing genericity as residual_add — the block has no awareness of
// the hidden axis. It just applies the same composite to every ct.

#include "ckks_context.cuh"
#include "codec.cuh"   // obelisk::Tensor = std::vector<PhantomCiphertext>

#include <cstddef>

namespace obelisk::blocks {

// Element-wise THOR composite GELU (coefficients in gelu_coeffs.cuh).
//
//   ctx        — CKKS context (provides relin keys + canonical scale).
//   input      — Tensor of `hidden` ciphertexts representing s = x/64
//                (caller-folded via FFN1 weight scaling, see input contract
//                above). All at the same chain index and scale. Per-slot
//                |x| should be ≤ 64 on the negative side (i.e., |s| ≤ 1);
//                positive outliers up to x ~+150 (s ~+2.3) handled via
//                composite saturation (the caller's responsibility).
//   n_streams  — reserved for a future fused-multi-ct kernel. For first
//                cut the implementation is sequential and ignores this
//                parameter (kept in the API so callers don't have to
//                change later). Default 1.
//
// Returns: a new Tensor of the same length as input. Output has
// coeff_modulus_size − 10 remaining primes. Scale snapped to ctx.params().scale.
//
// Throws if:
//   - input is empty
//   - input ct's do not share chain_index
//   - input[0].coeff_modulus_size() < kGeluLevelCost + 1 (= 11)
//
// out_scale ≠ 1 returns out_scale·GELU(x) at no level cost (p2 and the 0.5
// shift are scaled); the (4,21,1) inherited path (OBELISK_INHERITED=1) uses it to
// emit the FFN output /P for the bootstrap that follows. 1.0 = the deployed
// path, unchanged. OBELISK_INHERITED=1 or OBELISK_GELU_THOR31=1 selects THOR's
// p1 deg-31 ∘ p2 deg-27 (11 levels) instead of the deployed composite.
Tensor gelu(CkksContext& ctx,
            const Tensor& input,
            std::size_t n_streams = 1,
            double out_scale = 1.0);

}  // namespace obelisk::blocks

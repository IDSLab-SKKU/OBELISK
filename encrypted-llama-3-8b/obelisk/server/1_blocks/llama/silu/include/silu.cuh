#pragma once

// Block: silu — element-wise polynomial SiLU on a column-packed Tensor
// (LLaMA SwiGLU gate path). Brief summary:
//
//   silu(x) = x · σ(x) = x / (1 + e^{-x})
//
//   In HE this is a SINGLE degree-16 monomial polynomial p(s) on the
//   pre-scaled input s = x/8, evaluated by the shared Paterson–Stockmeyer
//   primitive (0_primitives/poly_eval::eval_poly_ps):
//
//        input ct  = s = gate/8         (caller pre-folds 1/8 into W_gate —
//                                        exact, 0 HE ops; test-side folds it
//                                        at plaintext before encrypting)
//        output ct = p(s) ≈ silu(8·s) = silu(gate)
//
//   Unlike gelu there is NO unscale recovery and NO final ct·ct multiply — p
//   fits silu directly. The ct·ct SwiGLU multiply `silu(gate) ⊙ up` is NOT
//   part of this block; it belongs to 2_pipeline/ffn_llama.
//
//   Coefficients are the shipped s-domain table
//   (reference/data/llama/layer0/weights/silu_coeffs.npy — 20 float64,
//   monomial low→high, deg-16 padded to 20 for the PS 4-coeff chunking). The
//   block loads them from that .npy at runtime — it does NOT hardcode
//   coefficient values, the window, or the degree.
//
//   Level cost = ⌈log₂(deg+1)⌉ = ⌈log₂ 17⌉ = 5 (the x¹⁶ giant step). Output
//   retains coeff_modulus_size − 5 primes.
//
//   Same packing genericity as gelu / residual_add — the block has no
//   awareness of the hidden axis. It just applies the same poly to every ct.

#include "ckks_context.cuh"
#include "codec.cuh"   // obelisk::Tensor = std::vector<PhantomCiphertext>

#include <cstddef>

namespace obelisk::blocks {

// Level cost of the single deg-16 PS polynomial (x¹⁶ giant step → 5 levels).
// = ⌈log₂(deg+1)⌉ = ⌈log₂ 17⌉. Output lands at input level − kSiluLevelCost.
inline constexpr std::size_t kSiluLevelCost = 5;

// Element-wise polynomial SiLU (coefficients in silu_coeffs.npy).
//
//   ctx        — CKKS context (provides relin key + canonical scale).
//   input      — Tensor of ciphertexts each representing s = gate/8
//                (caller-folded via W_gate scaling). All at the same chain
//                index and scale. input.size() is free (the full 14336 gate
//                tensor or a K-chunk slice). s ∈ [-1, 1] on the measured range.
//   n_streams  — reserved for a future fused-multi-ct kernel. The first cut is
//                sequential and ignores this parameter (kept in the API so
//                callers don't have to change later). Default 1.
//
// Returns: a new Tensor of the same length as input. Output has
// coeff_modulus_size − kSiluLevelCost remaining primes, scale = canonical.
//
// Throws if:
//   - input is empty
//   - input ct's do not share chain_index
//   - input[0].coeff_modulus_size() < kSiluLevelCost + 1 (= 6)
//   - the shipped coefficient .npy cannot be loaded
// Per-layer Chebyshev SiLU (LLaMA prescription). When a table is
// installed, silu() evaluates the Chebyshev series sum c_n T_n(u) with
// eval_cheb_bsgs instead of the deployed degree-16 monomial polynomial; the
// caller folds 1/(8 W_l) into W_gate so the input is u = gate/(8 W_l) in [-1, 1].
// set_silu_cheb(nullptr, 0) restores the deployed path. silu_level_cost() is
// the depth of whichever path is active (kSiluLevelCost for the deployed one).
void set_silu_cheb(const double* coeffs, std::size_t n);
std::size_t silu_level_cost();

Tensor silu(CkksContext& ctx,
            const Tensor& input,
            std::size_t n_streams = 1);

}  // namespace obelisk::blocks

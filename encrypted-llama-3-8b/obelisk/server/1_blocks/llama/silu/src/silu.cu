// silu — element-wise polynomial SiLU on a column-packed Tensor.
//
//     (caller pre-scales: input ct = s = gate · (1/8), via a folded W_gate)
//     p(s)  ≈ silu(8·s) = silu(gate)                 [PS deg-16, depth 5]
//
// Per-ct sequential evaluation: each ct goes through a single eval_poly_ps
// call on the shipped s-domain coefficients. There is no unscale recovery and
// no final ct·ct multiply (contrast gelu, 10 levels) — p approximates silu
// directly, not an inner sigmoid/tanh.
//
// Output chain_index = input chain_index + kSiluLevelCost (= 5), i.e.
// coeff_modulus_size − 5.
//
// Coefficients are loaded from the shipped .npy at runtime (single source of
// truth; the block hardcodes neither the coefficient values, the window, nor
// the degree — the degree follows from the coefficient count). The .npy holds
// 20 float64 (deg-16, monomial low→high, s = gate/8 domain, zero-padded to
// 20 = 5·4 so the PS evaluator's 4-coeff chunking has no 1-coefficient
// leftover; 17 = 4·4+1 would be rejected).
//
// Paterson–Stockmeyer level accounting for 20 coeffs (K=5 chunks) at L_in:
//
//   x_powers:  x@L,  x²@L−1
//   giants:    x⁴@L−2,  x⁸@L−3,  x¹⁶@L−4   (x¹⁶ built because d_plus_1 > 16)
//   baby:      5 deg-3 chunks, each @L−2
//   gs1:       combine with x⁴  → 3 elements @L−3 (leftover baby passes through)
//   gs2:       combine with x⁸  → 2 elements @L−4
//   final:     gs2[0] + gs2[1]·x¹⁶ → @L−5
//
// → kSiluLevelCost = 5, output at chain_idx + 5.

#include "silu.cuh"

#include "poly_eval.cuh"   // primitives::eval_poly_ps (the entire evaluator)
#include "npy.cuh"         // obelisk::io::load_npy_f64_1d (obelisk_client)

#include "phantom.h"       // PhantomCiphertext / PhantomRelinKey

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::blocks {

namespace {

// Shipped s-domain coefficients (monomial low→high, deg-16 padded to 20 for
// the PS 4-coeff chunking). Loaded at runtime — the block does not hardcode
// coefficient values; this .npy is the single source of truth (produced by
// reference/pytorch_refs/llama/gen_silu_coeffs.py). Path is relative to the
// process cwd (repo root), matching the block-gate / fixture convention.
constexpr const char* kSiluCoeffsPath =
    "reference/data/llama/layer0/weights/silu_coeffs.npy";

std::vector<double> g_cheb;   // active per-layer Chebyshev series (empty = deployed path)

}  // namespace

void set_silu_cheb(const double* coeffs, std::size_t n) {
    if (coeffs == nullptr || n == 0) { g_cheb.clear(); return; }
    g_cheb.assign(coeffs, coeffs + n);
}

std::size_t silu_level_cost() {
    return g_cheb.empty() ? kSiluLevelCost : obelisk::primitives::cheb_bsgs_depth(g_cheb.size());
}

Tensor silu(CkksContext& ctx,
            const Tensor& input,
            std::size_t n_streams) {
    if (input.empty()) {
        throw std::runtime_error("silu: empty input");
    }
    (void)n_streams;  // reserved; sequential first cut (mirrors gelu).

    const auto&       relin           = ctx.relin_key();
    const double      canonical_scale = ctx.params().scale;
    const std::size_t H               = input.size();

    if (!g_cheb.empty()) {
        const std::size_t cost = silu_level_cost();
        if (input[0].coeff_modulus_size() < cost + 1)
            throw std::runtime_error("silu: input coeff_modulus_size=" +
                                     std::to_string(input[0].coeff_modulus_size()) +
                                     " < Chebyshev depth " + std::to_string(cost) + " + 1");
        Tensor Y(H);
        for (std::size_t h = 0; h < H; ++h)
            Y[h] = obelisk::primitives::eval_cheb_bsgs(ctx, relin, input[h], g_cheb.data(),
                                                       g_cheb.size(), canonical_scale);
        return Y;
    }

    // Load the shipped s-domain coefficients (20 float64, monomial low→high).
    // The polynomial degree is implied by the coefficient count — nothing is
    // hardcoded here.
    std::vector<double> coeffs;
    try {
        coeffs = obelisk::io::load_npy_f64_1d(kSiluCoeffsPath);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("silu: cannot load coeffs from ") +
                                 kSiluCoeffsPath + ": " + e.what());
    }
    if (coeffs.empty()) {
        throw std::runtime_error("silu: empty coefficient table");
    }

    // Contract: every input ct represents s = gate/8 (caller-folded), shares
    // chain_index, and has enough remaining primes for the 5-level poly.
    // coeff_modulus_size counts remaining primes; we need at least
    // kSiluLevelCost + 1 so the output still has one prime after 5 rescales.
    const std::size_t chain_idx  = input[0].chain_index();
    const std::size_t coeff_size = input[0].coeff_modulus_size();
    if (coeff_size < kSiluLevelCost + 1) {
        throw std::runtime_error(
            "silu: input coeff_modulus_size=" + std::to_string(coeff_size) +
            " < required " + std::to_string(kSiluLevelCost + 1) +
            " (= kSiluLevelCost + 1 to leave one prime after rescales)");
    }
    for (std::size_t h = 1; h < H; ++h) {
        if (input[h].chain_index() != chain_idx) {
            throw std::runtime_error(
                "silu: input ct chain mismatch at h=" + std::to_string(h) +
                " (" + std::to_string(input[h].chain_index()) +
                " vs " + std::to_string(chain_idx) + ")");
        }
    }

    // ─── Apply the single deg-16 poly to each input ct sequentially ──────
    Tensor Y(H);
    for (std::size_t h = 0; h < H; ++h) {
        // input[h] is s = gate/8 (caller-folded into upstream W_gate).
        PhantomCiphertext s_copy = input[h];
        Y[h] = obelisk::primitives::eval_poly_ps(
            ctx, relin, std::move(s_copy),
            coeffs.data(), coeffs.size(), canonical_scale);
        // Y[h] at chain_idx + kSiluLevelCost (= coeff_modulus_size − 5).
    }
    return Y;
}

}  // namespace obelisk::blocks

// gelu — element-wise THOR composite GELU on a column-packed Tensor.
//
//     (caller pre-scales: input ct = s = x · (1 / 64), via folded FFN1 weights)
//     p1_out   = p1(s)                              [PS deg-15, depth 4]
//     comp     = p2(p1_out)                         [PS deg-28, depth 5; comp = Φ(x)−0.5]
//     x        = mult_int_scalar(s, 64)             [0-level recovery of un-scaled x]
//     GELU(x) ≈ x · (comp + 0.5)
//
// Per-ct sequential evaluation. Each ct goes through:
//     PS p1 → PS p2 → int-scalar x recovery → final ct·ct mult.
//
// Output chain_index = input chain_index − 10 (= kGeluLevelCost).
//
// Why composite (vs a single deg-47 Chebyshev): composite f1 contracts the
// input domain (B_r-style), so positive outliers saturate to z (= GELU(z)
// for large positives) without an upstream clip block — valid inside the
// deg-15 fit window Inter ∈ [-64, +150] (see gelu_coeffs.cuh).
// p2 then approximates `0.5 · tanh(arg(64s))` so the final `x·(comp+0.5)`
// reproduces `GELU(x) = 0.5·x·(1+tanh)`.
//
// Paterson–Stockmeyer evaluator structure (per polynomial of degree d):
//
//   baby steps:    x² (relin+rescale)
//                  x³ = x² · x          (ct·ct, relin+rescale)
//   giant steps:   x⁴ = x² · x²        (square)
//                  x⁸ = x⁴ · x⁴        (square)
//                  x¹⁶ = x⁸ · x⁸       (square; only if degree ≥ 16)
//   coeff chunks:  split coeffs into K consecutive blocks of 4
//                  (K = ceil((d+1)/4))
//                  each chunk j evaluates a deg-3 baby poly P_j(x)
//                  via 2 scalar mults + 1 ct·ct mult + adds
//   combine:       Stockmeyer's tree:
//                    gs1[i] = baby[2i] + baby[2i+1] · x⁴
//                    gs2[i] = gs1[2i]  + gs1[2i+1]  · x⁸
//                    final  = gs2[0]   + gs2[1]     · x¹⁶
//                  (with leftover odd terms passed through)
//
// Level accounting (PS for x at L_in):
//
//   x_powers:  xp[1]=x@L,  xp[2]@L−1,  xp[3]@L−2  (xp[3] not used; left
//                                                  for documentation / future)
//   giants:    x⁴@L−2,  x⁸@L−3,  (x¹⁶@L−4 only if degree ≥ 16)
//   baby:      eval_baby_chunk produces a ct at L−2 (chunk len ∈ {2,3,4})
//   gs1:       baby[i]@L−2 + baby[j]·x⁴ (ct·ct at L−2 → L−3) → gs1@L−3
//   gs2:       gs1@L−3 + gs1·x⁸ → gs2@L−4
//   final:     gs2@L−4 + gs2·x¹⁶ → @L−5   (the x¹⁶ combine; degree ≥ 16 only)
//
// So PS depth = 5 levels for degree ≥ 16, 4 levels for degree ≤ 15 (no x¹⁶).
//
// Composite GELU on input s = x/64 at chain_idx (= coeff_modulus_size = L):
//
//   step                        chain_index reached    coeff_modulus_size
//   ──────────────────────────────────────────────────────────────────────
//   PS p1 (deg-15, depth 4)     chain_idx + 4          L − 4   (= p1_out)
//   PS p2 (deg-28, depth 5)     chain_idx + 9          L − 9   (= comp)
//   add 0.5  (free)             chain_idx + 9          L − 9
//   x = mult_int_scalar(s, 64)  chain_idx              L       (0-level)
//   x mod-switch to comp        chain_idx + 9          L − 9
//   ct·ct mult x · (comp+0.5)   chain_idx + 10         L − 10
//
// → kGeluLevelCost = 10, output at chain_idx + 10.

#include "gelu.cuh"
#include "gelu_coeffs.cuh"
#include "poly_eval.cuh"             // primitives::eval_poly_ps (shared PS primitive)

#include "phantom.h"   // multiply, multiply_plain_inplace, relinearize_inplace,
                       // rescale_to_next_inplace, add_inplace, sub_inplace,
                       // add_plain_inplace, mod_switch_to_inplace.
#include "evaluate_int_scalar.cuh"   // multiply_int_scalar_inplace (patch addition)
#include "encode_scalar.cuh"         // primitives::encode_scalar
#include "modswitch.cuh"             // primitives::modswitch_to_match_inplace

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace obelisk::blocks {

Tensor gelu(CkksContext& ctx,
            const Tensor& input,
            std::size_t n_streams,
            double out_scale) {
    if (input.empty()) {
        throw std::runtime_error("gelu: empty input");
    }
    (void)n_streams;  // reserved; see header comment.

    const auto&  pctx            = ctx.context();
    const auto&  relin           = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const std::size_t H          = input.size();

    // OBELISK_INHERITED=1 (the (4,21,1) inherited path) or OBELISK_GELU_THOR31=1 →
    // THOR's own p1 deg-31 ∘ p2 deg-27 (11 levels). Unset = deployed deg-15 ∘ deg-28.
    static const bool thor31 = [] {
        for (const char* name : {"OBELISK_INHERITED", "OBELISK_GELU_THOR31"}) {
            const char* v = std::getenv(name);
            if (v && *v && std::string(v) != "0") return true;
        }
        return false;
    }();
    const double*     p1_c  = thor31 ? kGeluThorP1Coeffs    : kGeluP1Coeffs;
    const std::size_t p1_n  = thor31 ? kGeluThorP1NumCoeffs : kGeluP1NumCoeffs;
    const double*     p2_c  = thor31 ? kGeluThorP2Coeffs    : kGeluP2Coeffs;
    const std::size_t p2_n  = thor31 ? kGeluThorP2NumCoeffs : kGeluP2NumCoeffs;
    const std::size_t lcost = thor31 ? kGeluThorLevelCost   : kGeluLevelCost;
    // out_scale·GELU = x·(out_scale·comp + out_scale·0.5): scale p2 and the shift.
    double p2_scaled[32];
    double shift_v = kGeluFinalShift;
    if (out_scale != 1.0) {
        for (std::size_t i = 0; i < p2_n; ++i) p2_scaled[i] = p2_c[i] * out_scale;
        p2_c = p2_scaled;
        shift_v *= out_scale;
    }

    // Contract: every input ct represents s = x/64 (caller-folded), shares
    // chain_index, and has enough remaining primes for the 10-level composite.
    // coeff_modulus_size counts remaining primes; we need at least
    // kGeluLevelCost + 1 so the output still has one prime after 10 rescales.
    const std::size_t chain_idx = input[0].chain_index();
    const std::size_t coeff_size = input[0].coeff_modulus_size();
    if (coeff_size < lcost + 1) {
        throw std::runtime_error(
            "gelu: input coeff_modulus_size=" + std::to_string(coeff_size) +
            " < required " + std::to_string(lcost + 1) +
            " (= level cost + 1 to leave one prime after rescales)");
    }
    for (std::size_t h = 1; h < H; ++h) {
        if (input[h].chain_index() != chain_idx) {
            throw std::runtime_error(
                "gelu: input ct chain mismatch at h=" + std::to_string(h) +
                " (" + std::to_string(input[h].chain_index()) +
                " vs " + std::to_string(chain_idx) + ")");
        }
    }

    // ─── Apply composite to each input ct sequentially ───────────────
    static const bool exact_scale = [] {
        const char* v = std::getenv("OBELISK_GELU_EXACT_SCALE");
        return v && *v && std::string(v) != "0";
    }();
    Tensor Y(H);
    for (std::size_t h = 0; h < H; ++h) {
        // input[h] is s = x/64 (caller-folded into upstream FFN1 weights).

        // 1. p1_out = p1(s)  via PS deg-15  (consumes 4 levels, no x¹⁶)
        if (exact_scale) {
            // OBELISK_GELU_EXACT_SCALE: same ops and levels, no scale snapping inside
            // the composite. p1 lands on canonical_scale; p2 lands on the prime that
            // the final x·comp rescale divides by, so y comes out at exactly
            // canonical_scale (x carries canonical_scale).
            PhantomCiphertext p1e = obelisk::primitives::eval_poly_ps_exact(
                ctx, relin, input[h], p1_c, p1_n, canonical_scale);
            const std::size_t comp_chain =
                p1e.chain_index() + (p2_n > 16 ? 5 : 4);
            const double comp_target = obelisk::primitives::rescale_prime(pctx, comp_chain);
            PhantomCiphertext compe = obelisk::primitives::eval_poly_ps_exact(
                ctx, relin, std::move(p1e), p2_c, p2_n, comp_target);
            if (compe.chain_index() != comp_chain) {
                throw std::runtime_error("gelu exact-scale: unexpected p2 output level");
            }
            PhantomPlaintext shift_e = obelisk::primitives::encode_scalar(
                ctx, shift_v, compe.chain_index(), compe.scale());
            add_plain_inplace(pctx, compe, shift_e);
            PhantomCiphertext xe = input[h];
            multiply_int_scalar_inplace(pctx, xe, kGeluInputUnscale);
            obelisk::primitives::modswitch_to_match_inplace(pctx, xe, compe);
            PhantomCiphertext ye = multiply(pctx, xe, compe);
            relinearize_inplace(pctx, ye, relin);
            rescale_to_next_inplace(pctx, ye);
            ye.set_scale(canonical_scale);   // exact up to rounding
            Y[h] = std::move(ye);
            continue;
        }
        PhantomCiphertext s_copy = input[h];
        PhantomCiphertext p1_out = obelisk::primitives::eval_poly_ps(
            ctx, relin, std::move(s_copy),
            p1_c, p1_n, canonical_scale);
        // p1_out at chain_idx + 4.

        // 2. comp = p2(p1_out)  via PS deg-28 (comp = Φ(x)−0.5; consumes 5 levels)
        PhantomCiphertext comp = obelisk::primitives::eval_poly_ps(
            ctx, relin, std::move(p1_out),
            p2_c, p2_n, canonical_scale);
        // comp at chain_idx + 9.

        // 3. comp + 0.5  (add_plain at comp's chain; no level cost).
        PhantomPlaintext shift = obelisk::primitives::encode_scalar(
            ctx, shift_v, comp.chain_index(), canonical_scale);
        add_plain_inplace(pctx, comp, shift);

        // 4. x = s · 64  via mult_int_scalar (0 level — scale & chain unchanged).
        PhantomCiphertext x = input[h];
        multiply_int_scalar_inplace(pctx, x, kGeluInputUnscale);
        // x at chain_idx (input level), represents un-scaled x.

        // 5. y = x · (comp + 0.5)
        // x is at chain_idx; mod-switch down to comp's level, then ct·ct mult.
        obelisk::primitives::modswitch_to_match_inplace(pctx, x, comp);
        PhantomCiphertext y = multiply(pctx, x, comp);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);
        // y at chain_idx + 10 (= kGeluLevelCost levels deeper than input).

        Y[h] = std::move(y);
    }
    return Y;
}

}  // namespace obelisk::blocks

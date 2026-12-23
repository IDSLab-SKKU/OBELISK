// poly_eval — Paterson–Stockmeyer polynomial evaluator (shared primitive).
// See include/poly_eval.cuh for the public interface and depth accounting.

#include "poly_eval.cuh"

#include "phantom.h"   // multiply, multiply_plain_inplace, relinearize_inplace,
                       // rescale_to_next_inplace, add_inplace, sub_inplace,
                       // add_plain_inplace, mod_switch_to_inplace.
#include "encode_scalar.cuh"         // primitives::encode_scalar
#include "leveled_arith.cuh"         // primitives::multiply_aligned/square_with_relin/add_aligned_inplace
#include "modswitch.cuh"             // primitives::modswitch_to_match_inplace (exact variant)

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace obelisk::primitives {

namespace {

using obelisk::primitives::encode_scalar;
using obelisk::primitives::multiply_aligned;
using obelisk::primitives::square_with_relin;
using obelisk::primitives::add_aligned_inplace;

// Multiplies a ct by a plain constant `coeff` encoded *at the ct's current
// chain index*. Returns a fresh ct (rescaled + scale-snapped). Equivalent
// to THOR's `scalar_mult`: encode at op level, mult_plain, rescale.
PhantomCiphertext mult_plain_const(CkksContext& ctx,
                                   const PhantomCiphertext& ct,
                                   double coeff,
                                   double canonical_scale) {
    const auto& pctx = ctx.context();
    PhantomPlaintext pt = encode_scalar(ctx, coeff, ct.chain_index(), canonical_scale);
    PhantomCiphertext out = ct;
    multiply_plain_inplace(pctx, out, pt);
    rescale_to_next_inplace(pctx, out);
    out.set_scale(canonical_scale);
    return out;
}

}  // namespace

// ─── Paterson–Stockmeyer evaluator ─────────────────────────────────────
//
// Evaluates `p(x) = Σ c_n · x^n` for `coeffs = [c_0, c_1, …, c_d]` (low-to-
// high) on a single ct.
//
// Coefficients are encoded **on the fly** at the level matching each
// multiplication site, mirroring THOR's `scalar_mult` model. This costs
// O(d) plaintext encodes per ct, but each encode is fast (just a constant
// broadcast + NTT) compared to the ct·ct mults.
//
// Returns the result ct. Caller is responsible for any further mod-switch
// alignment if it needs to add to something at a different level.
PhantomCiphertext eval_poly_ps(CkksContext& ctx,
                               const PhantomRelinKey& relin,
                               PhantomCiphertext x,
                               const double* coeffs,
                               std::size_t d_plus_1,
                               double canonical_scale) {
    const auto& pctx = ctx.context();
    if (d_plus_1 == 0) {
        throw std::runtime_error("eval_poly_ps: empty coefficients");
    }
    if (d_plus_1 == 1) {
        // Degenerate — just add c_0 as plaintext at x's chain.
        PhantomCiphertext out = x;
        PhantomPlaintext c0 = encode_scalar(
            ctx, coeffs[0], out.chain_index(), canonical_scale);
        add_plain_inplace(pctx, out, c0);
        return out;
    }

    // ─── baby steps ───────────────────────────────────────────────────
    // xp[1] = x   (at L = x.chain_index())
    // xp[2] = x²  (1 rescale below x)
    std::array<PhantomCiphertext, 3> xp{};
    xp[1] = x;
    {
        PhantomCiphertext x2 = x;
        square_with_relin(pctx, relin, x2, canonical_scale);
        xp[2] = std::move(x2);
    }

    // ─── giant steps ──────────────────────────────────────────────────
    // x⁴ from xp[2]², x⁸ from x⁴², x¹⁶ from x⁸².
    PhantomCiphertext x4, x8, x16;
    {
        PhantomCiphertext tmp = xp[2];
        square_with_relin(pctx, relin, tmp, canonical_scale);
        x4 = std::move(tmp);
    }
    {
        PhantomCiphertext tmp = x4;
        square_with_relin(pctx, relin, tmp, canonical_scale);
        x8 = std::move(tmp);
    }
    const bool need_x16 = (d_plus_1 > 16);
    if (need_x16) {
        PhantomCiphertext tmp = x8;
        square_with_relin(pctx, relin, tmp, canonical_scale);
        x16 = std::move(tmp);
    }

    // ─── baby polynomial: P_chunk(x) = c0 + c1·x + c2·x² + c3·x³ ─────
    //
    // Each term computed at its natural level (coeff encoded on the fly
    // at the operand's chain). After per-term rescale, terms diverge by 1
    // level — they are all mod-switched down to the deepest term's level
    // before being summed, then c0 added at that level.
    //
    // chunk_len ∈ {2, 3, 4} (we never have chunk_len = 1 for THOR P1/P2).
    auto eval_baby_chunk = [&](std::size_t chunk_start, std::size_t chunk_len)
        -> PhantomCiphertext {
        if (chunk_len == 1) {
            throw std::runtime_error(
                "eval_poly_ps: 1-coefficient leftover chunk not supported "
                "(THOR P1/P2 split into 4-coeff chunks evenly, no leftover)");
        }

        // t1 = c1 · x (xp[1])
        PhantomCiphertext t1 = mult_plain_const(
            ctx, xp[1], coeffs[chunk_start + 1], canonical_scale);
        // t1 at xp[1].chain_index() + 1

        if (chunk_len == 2) {
            // result = t1 + c0 (encode c0 at t1's chain)
            PhantomPlaintext c0 = encode_scalar(
                ctx, coeffs[chunk_start], t1.chain_index(), canonical_scale);
            add_plain_inplace(pctx, t1, c0);
            return t1;
        }

        // t2 = c2 · x² (xp[2])
        PhantomCiphertext t2 = mult_plain_const(
            ctx, xp[2], coeffs[chunk_start + 2], canonical_scale);
        // t2 at xp[2].chain_index() + 1 = xp[1].chain_index() + 2

        // Bring t1 down to t2's level.
        add_aligned_inplace(pctx, t1, std::move(t2));
        // now t1 at xp[1].chain_index() + 2

        if (chunk_len == 3) {
            PhantomPlaintext c0 = encode_scalar(
                ctx, coeffs[chunk_start], t1.chain_index(), canonical_scale);
            add_plain_inplace(pctx, t1, c0);
            return t1;
        }

        // chunk_len == 4 — cubic term: t3 = (c3·x) · x²
        // Compute c3·x at xp[1].chain_index() + 1 (rescaled), then ct·ct with x².
        PhantomCiphertext c3_x = mult_plain_const(
            ctx, xp[1], coeffs[chunk_start + 3], canonical_scale);
        // c3_x at xp[1].chain_index() + 1
        PhantomCiphertext t3 = multiply_aligned(
            pctx, relin, c3_x, xp[2], canonical_scale);
        // t3 at xp[1].chain_index() + 2 (matches t1 after the add above)

        add_aligned_inplace(pctx, t1, std::move(t3));

        PhantomPlaintext c0 = encode_scalar(
            ctx, coeffs[chunk_start], t1.chain_index(), canonical_scale);
        add_plain_inplace(pctx, t1, c0);
        return t1;
    };

    // Split coefficients into K=ceil((d+1)/4) chunks of 4 (last possibly short).
    const std::size_t K = (d_plus_1 + 3) / 4;
    std::vector<PhantomCiphertext> baby_results;
    baby_results.reserve(K);
    for (std::size_t k = 0; k < K; ++k) {
        const std::size_t start = k * 4;
        const std::size_t len = std::min<std::size_t>(4, d_plus_1 - start);
        baby_results.push_back(eval_baby_chunk(start, len));
    }
    // All baby_results at xp[1].chain_index() + 2 (= input + 2 levels).

    // ─── Stockmeyer combine ──────────────────────────────────────────
    //
    // Layer with giant g:
    //   for each pair (in[2i], in[2i+1]):  out[i] = in[2i] + in[2i+1] · g
    //   leftover odd in[k] passes through unchanged.
    auto combine_layer = [&](std::vector<PhantomCiphertext>& in,
                             const PhantomCiphertext& giant)
        -> std::vector<PhantomCiphertext> {
        std::vector<PhantomCiphertext> out;
        out.reserve((in.size() + 1) / 2);
        for (std::size_t i = 0; i < in.size(); i += 2) {
            if (i + 1 < in.size()) {
                // prod = in[2i+1] · giant
                PhantomCiphertext prod = multiply_aligned(
                    pctx, relin, std::move(in[i + 1]), giant, canonical_scale);
                // acc = in[2i] + prod
                PhantomCiphertext acc = std::move(in[i]);
                add_aligned_inplace(pctx, acc, std::move(prod));
                out.push_back(std::move(acc));
            } else {
                out.push_back(std::move(in[i]));
            }
        }
        return out;
    };

    // gs1: combine with x⁴
    std::vector<PhantomCiphertext> gs1 = combine_layer(baby_results, x4);
    // gs2: combine with x⁸
    std::vector<PhantomCiphertext> gs2 = combine_layer(gs1, x8);

    if (gs2.size() == 1) {
        return std::move(gs2[0]);
    }

    if (!need_x16) {
        throw std::runtime_error(
            "eval_poly_ps: degree-class requires x¹⁶ but was not built");
    }
    // Final combine with x¹⁶ (gs2 has 2 elements).
    PhantomCiphertext acc = std::move(gs2[0]);
    PhantomCiphertext prod = multiply_aligned(
        pctx, relin, std::move(gs2[1]), x16, canonical_scale);
    add_aligned_inplace(pctx, acc, std::move(prod));
    return acc;
}

// ─── Scale-exact variant ───────────────────────────────────────────────

double rescale_prime(const PhantomContext& pctx, std::size_t chain_index) {
    return static_cast<double>(
        pctx.get_context_data(chain_index).parms().coeff_modulus().back().value());
}

namespace {

// c · ct, with the plaintext scale chosen so the rescaled result has scale `target`.
PhantomCiphertext mult_const_to(CkksContext& ctx, const PhantomCiphertext& ct,
                                double c, double target) {
    const auto& pctx = ctx.context();
    const double q = rescale_prime(pctx, ct.chain_index());
    PhantomPlaintext pt = encode_scalar(ctx, c, ct.chain_index(), target * q / ct.scale());
    PhantomCiphertext out = ct;
    multiply_plain_inplace(pctx, out, pt);
    rescale_to_next_inplace(pctx, out);
    out.set_scale(target);   // equal to Phantom's scale up to rounding
    return out;
}

// a · b (levels aligned down to the deeper one), relin, rescale; true scale kept.
PhantomCiphertext mul_exact(const PhantomContext& pctx, const PhantomRelinKey& relin,
                            PhantomCiphertext a, PhantomCiphertext b) {
    if (a.chain_index() < b.chain_index()) modswitch_to_match_inplace(pctx, a, b);
    else if (b.chain_index() < a.chain_index()) modswitch_to_match_inplace(pctx, b, a);
    PhantomCiphertext out = multiply(pctx, a, b);
    relinearize_inplace(pctx, out, relin);
    rescale_to_next_inplace(pctx, out);
    return out;
}

// acc += b after level alignment; the caller guarantees equal scales.
void add_exact(const PhantomContext& pctx, PhantomCiphertext& acc, PhantomCiphertext b) {
    if (acc.chain_index() < b.chain_index()) modswitch_to_match_inplace(pctx, acc, b);
    else if (b.chain_index() < acc.chain_index()) modswitch_to_match_inplace(pctx, b, acc);
    b.set_scale(acc.scale());   // equal up to rounding by construction
    add_inplace(pctx, acc, b);
}

}  // namespace

PhantomCiphertext eval_poly_ps_exact(CkksContext& ctx,
                                     const PhantomRelinKey& relin,
                                     PhantomCiphertext x,
                                     const double* coeffs,
                                     std::size_t d_plus_1,
                                     double target_scale) {
    const auto& pctx = ctx.context();
    if (d_plus_1 < 2 || d_plus_1 > 32) {
        throw std::runtime_error("eval_poly_ps_exact: supports 2..32 coefficients");
    }
    // Powers with true scales (no snap): x2 = x·x, x4 = x2², x8, x16.
    const PhantomCiphertext& x1 = x;
    PhantomCiphertext x2 = mul_exact(pctx, relin, x1, x1);
    PhantomCiphertext x4 = mul_exact(pctx, relin, x2, x2);
    PhantomCiphertext x8 = mul_exact(pctx, relin, x4, x4);
    const bool need_x16 = (d_plus_1 > 16);
    PhantomCiphertext x16;
    if (need_x16) x16 = mul_exact(pctx, relin, x8, x8);

    // Chunk targets, top-down. A product node·g rescales at g's level, so the
    // multiplied node must carry target_of_sum · q(g) / scale(g).
    const std::size_t K = (d_plus_1 + 3) / 4;                 // baby chunks
    const std::size_t n1 = (K + 1) / 2, n2 = (n1 + 1) / 2;    // gs1, gs2 sizes
    if (n2 > 2 || (n2 == 2 && !need_x16)) {
        throw std::runtime_error("eval_poly_ps_exact: unsupported degree class");
    }
    std::vector<double> t2(n2), t1(n1), t0(K);
    t2[0] = target_scale;
    if (n2 == 2) t2[1] = target_scale * rescale_prime(pctx, x16.chain_index()) / x16.scale();
    for (std::size_t k = 0; k < n1; ++k) {
        const double T = t2[k / 2];
        t1[k] = (k % 2 == 0) ? T : T * rescale_prime(pctx, x8.chain_index()) / x8.scale();
    }
    for (std::size_t k = 0; k < K; ++k) {
        const double T = t1[k / 2];
        t0[k] = (k % 2 == 0) ? T : T * rescale_prime(pctx, x4.chain_index()) / x4.scale();
    }

    // Baby chunk at target T: c0 + c1·x + c2·x² + c3·x·x², every term landing on T.
    auto baby = [&](std::size_t start, std::size_t len, double T) -> PhantomCiphertext {
        if (len < 2) throw std::runtime_error("eval_poly_ps_exact: 1-coefficient chunk");
        PhantomCiphertext acc = mult_const_to(ctx, x1, coeffs[start + 1], T);
        if (len >= 3) add_exact(pctx, acc, mult_const_to(ctx, x2, coeffs[start + 2], T));
        if (len == 4) {
            // c3·x at U, then ·x² rescaled at x2's level → U·s(x2)/q = T.
            const double q = rescale_prime(pctx, x2.chain_index());
            const double U = T * q / x2.scale();
            PhantomCiphertext c3x = mult_const_to(ctx, x1, coeffs[start + 3], U);
            PhantomCiphertext t3 = mul_exact(pctx, relin, std::move(c3x), x2);
            t3.set_scale(T);
            add_exact(pctx, acc, std::move(t3));
        }
        PhantomPlaintext c0 = encode_scalar(ctx, coeffs[start], acc.chain_index(), acc.scale());
        add_plain_inplace(pctx, acc, c0);
        return acc;
    };
    std::vector<PhantomCiphertext> b(K);
    for (std::size_t k = 0; k < K; ++k)
        b[k] = baby(4 * k, std::min<std::size_t>(4, d_plus_1 - 4 * k), t0[k]);

    auto combine = [&](std::vector<PhantomCiphertext>& in, const PhantomCiphertext& g,
                       const std::vector<double>& tout) {
        std::vector<PhantomCiphertext> out((in.size() + 1) / 2);
        for (std::size_t i = 0; i < in.size(); i += 2) {
            PhantomCiphertext acc = std::move(in[i]);
            if (i + 1 < in.size()) {
                PhantomCiphertext prod = mul_exact(pctx, relin, std::move(in[i + 1]), g);
                prod.set_scale(tout[i / 2]);
                acc.set_scale(tout[i / 2]);
                add_exact(pctx, acc, std::move(prod));
            }
            out[i / 2] = std::move(acc);
        }
        return out;
    };
    std::vector<PhantomCiphertext> g1 = combine(b, x4, t1);
    std::vector<PhantomCiphertext> g2 = combine(g1, x8, t2);
    if (g2.size() == 1) return std::move(g2[0]);
    PhantomCiphertext acc = std::move(g2[0]);
    PhantomCiphertext prod = mul_exact(pctx, relin, std::move(g2[1]), x16);
    prod.set_scale(target_scale);
    acc.set_scale(target_scale);
    add_exact(pctx, acc, std::move(prod));
    return acc;
}

}  // namespace obelisk::primitives

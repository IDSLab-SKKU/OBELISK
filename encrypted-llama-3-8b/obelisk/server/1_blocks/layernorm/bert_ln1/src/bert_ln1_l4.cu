// bert_ln1_l4 — BERT LN1 variant for input level L = 4 (new L_max=14 design).
//
// Diagram:
//
//   step                          before  after
//   1. S = Σ_h x_h                  4 →    4
//   2. nx_h = H · x_h               4 →    3
//   3. u_h = nx_h − S               3 →    3
//   4. w = Σ_h u_h²                 3 →    2
//   5. ct = w · (1/H²) + ε          2 →    1
//   6. Partial BTS (ct)             1 →   14   ← 1st BTS
//   7. r = invsqrt₁(ct)            14 →    1    13 levels
//   8. Partial BTS (r)              1 →   14   ← 2nd BTS
//   9. r = invsqrt₂(r, ct_saved)   14 →   13    3 levels (Newton)
//  10. r aligned to u's level     13 →    3    (mod-switch)
//  11. y_h = u_h · r · γ̃ + β       3 →    1    2 levels  (γ̃ = γ/√H)
//
// LN math: u_h = H·(x_h − mean), w = Σu² = H³·var, ct = w/H² = H·var,
// r = 1/√(H·var) = 1/(√H·√var).
// y_h = u_h · r · γ̃ = H·(x−mean) · 1/(√H·√var) · γ̃ = √H·(x−mean)·γ̃/√var.
// Match standard LN (x−mean)·γ/√var: γ̃ = γ/√H.

#include "bert_ln1_l4.cuh"
#include "ln_common.cuh"

#include "phantom.h"
#include "modswitch.cuh"   // primitives::modswitch_align_inplace / to_match_inplace

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::blocks::bert_ln1_l4 {

namespace common = obelisk::blocks::ln_common;

namespace {

bool trace_enabled() {
    static const bool en = (std::getenv("OBELISK_LAYERNORM_TRACE") != nullptr);
    return en;
}
void trace(const char* step, std::size_t before, std::size_t after) {
    if (trace_enabled()) {
        std::cout << "  [LN1 " << step << "] L: " << before << " → " << after << "\n";
    }
}

}  // namespace

Tensor bert_ln1(CkksContext&               ctx,
                Bts&                       bts,
                const Tensor&              input,
                const std::vector<double>& gamma,
                const std::vector<double>& beta,
                double                     eps) {
    const auto& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;

    if (input.empty()) throw std::runtime_error("bert_ln1_l4:empty input");
    const std::size_t H = input.size();
    if (gamma.size() != H || beta.size() != H) {
        throw std::runtime_error("bert_ln1_l4:gamma/beta size != hidden");
    }

    const std::size_t L_in = input[0].coeff_modulus_size();
    if (trace_enabled()) {
        std::cout << "  [LN1] L_in = " << L_in << ", H = " << H << "\n";
    }

    // ─── Step 1: S = Σ_h x_h ────────────────────────────────────────────
    PhantomCiphertext S = input[0];
    for (std::size_t h = 1; h < H; ++h) {
        add_inplace(pctx, S, input[h]);
    }
    trace("S = sum_i(x_i)", L_in, S.coeff_modulus_size());

    // ─── Step 2: nx_h = H · x_h  (1 level) ──────────────────────────────
    Tensor u(H);
    {
        auto Hpt = common::encode_scalar(ctx, static_cast<double>(H),
                                         input[0].chain_index(), canonical_scale);
        for (std::size_t h = 0; h < H; ++h) {
            u[h] = input[h];
            multiply_plain_inplace(pctx, u[h], Hpt);
            rescale_to_next_inplace(pctx, u[h]);
            u[h].set_scale(canonical_scale);
        }
    }
    trace("d * x_i", L_in, u[0].coeff_modulus_size());

    // ─── Step 3: u_h = nx_h − S  (0 levels) ─────────────────────────────
    PhantomCiphertext S_aligned = S;
    obelisk::primitives::modswitch_to_match_inplace(pctx, S_aligned, u[0]);
    for (std::size_t h = 0; h < H; ++h) {
        sub_inplace(pctx, u[h], S_aligned);
    }
    const std::size_t L_u = u[0].coeff_modulus_size();
    trace("u_i", L_u, L_u);

    // ─── Step 4: w = Σ_h u_h²  (1 level) ────────────────────────────────
    auto square_ct = [&](PhantomCiphertext& dst) {
        const PhantomCiphertext op = dst;
        multiply_inplace(pctx, dst, op);
        relinearize_inplace(pctx, dst, relin);
        rescale_to_next_inplace(pctx, dst);
        dst.set_scale(canonical_scale);
    };

    PhantomCiphertext w;
    {
        PhantomCiphertext acc = u[0];
        square_ct(acc);
        w = acc;
        for (std::size_t h = 1; h < H; ++h) {
            PhantomCiphertext sq = u[h];
            square_ct(sq);
            add_inplace(pctx, w, sq);
        }
    }
    const std::size_t L_w = w.coeff_modulus_size();
    trace("w = sum(u_i^2)", L_u, L_w);

    // ─── Step 5: ct = w · (1/H²) + ε  (1 level; at L=2 → L=1) ───────────
    // small_pt_scale (2^30) to avoid plaintext modulus overflow at L=2.
    PhantomCiphertext ct = w;
    {
        const double inv_H2 = 1.0 / (static_cast<double>(H) *
                                     static_cast<double>(H));
        const double small_pt_scale = std::pow(2.0, 30.0);
        auto pt = common::encode_scalar(ctx, inv_H2, ct.chain_index(), small_pt_scale);
        multiply_plain_inplace(pctx, ct, pt);
        rescale_to_next_inplace(pctx, ct);
        auto eps_pt = common::encode_scalar(ctx, eps, ct.chain_index(), ct.scale());
        add_plain_inplace(pctx, ct, eps_pt);
    }
    const std::size_t L_ct = ct.coeff_modulus_size();
    trace("ct = w / d^n", L_w, L_ct);

    // ─── Step 6: Partial BTS on ct  (1 → 14, actual L=16) ───────────────
    while (ct.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, ct);
    }
    PhantomCiphertext ct_bts = bts.apply(ct);
    ct_bts.set_scale(canonical_scale);
    const std::size_t L_ct_bts = ct_bts.coeff_modulus_size();
    trace("Partial BTS (ct)", 1, L_ct_bts);

    // Save copy for invsqrt₂.
    const PhantomCiphertext ct_saved = ct_bts;

    // ─── Step 7: invsqrt₁ = affine init + 4 Newton (13 levels) ──────────
    PhantomCiphertext r;
    {
        const double a = -1.29054537e-04;
        const double b =  1.29054537e-01;
        r = ct_bts;
        auto a_pt = common::encode_scalar(ctx, a, r.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, r, a_pt);
        rescale_to_next_inplace(pctx, r);
        r.set_scale(canonical_scale);
        auto b_pt = common::encode_scalar(ctx, b, r.chain_index(), canonical_scale);
        add_plain_inplace(pctx, r, b_pt);
    }
    trace("init r0", L_ct_bts, r.coeff_modulus_size());

    for (int n = 0; n < 4; ++n) {
        PhantomCiphertext x_aligned = ct_saved;
        obelisk::primitives::modswitch_align_inplace(pctx, x_aligned, r);
        r = common::newton_iter(ctx, relin, std::move(r), std::move(x_aligned),
                                canonical_scale);
        if (trace_enabled()) {
            std::cout << "  [LN1 N" << (n+1) << "] r.L = "
                      << r.coeff_modulus_size() << "\n";
        }
    }
    const std::size_t L_r_post_invsqrt1 = r.coeff_modulus_size();
    trace("invsqrt1 (init+4N)", L_ct_bts, L_r_post_invsqrt1);

    while (r.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, r);
    }

    // ─── Step 8: Partial BTS on r  (1 → 14, actual L=16) ────────────────
    r = bts.apply(r);
    r.set_scale(canonical_scale);
    const std::size_t L_r_post_bts = r.coeff_modulus_size();
    trace("Partial BTS (r)", 1, L_r_post_bts);

    // ─── Step 9: invsqrt₂ = 1 Newton (3 levels actual) ─────────────────
    {
        PhantomCiphertext x_aligned = ct_saved;
        obelisk::primitives::modswitch_align_inplace(pctx, x_aligned, r);
        r = common::newton_iter(ctx, relin, std::move(r), std::move(x_aligned),
                                canonical_scale);
    }
    const std::size_t L_r_post_invsqrt2 = r.coeff_modulus_size();
    trace("invsqrt2 (1N)", L_r_post_bts, L_r_post_invsqrt2);

    // ─── Step 10: align r and u to common (lower) level ─────────────────
    // For L_in=4 design, u sits BELOW r (u@L=3 vs r@L=13) → drop r down to u.
    // For higher L_in (e.g. L_in=15 from single_layer), u sits ABOVE r
    // (u@L=14 vs r@L=13) → drop all u down to r. Algorithm is unchanged
    // mathematically; only the alignment direction flips.
    if (r.coeff_modulus_size() > u[0].coeff_modulus_size()) {
        obelisk::primitives::modswitch_to_match_inplace(pctx, r, u[0]);
        trace("r aligned down", L_r_post_invsqrt2, r.coeff_modulus_size());
    } else if (u[0].coeff_modulus_size() > r.coeff_modulus_size()) {
        const std::size_t L_u_before = u[0].coeff_modulus_size();
        for (auto& uc : u) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, uc, r);
        }
        trace("u aligned down", L_u_before, u[0].coeff_modulus_size());
    }

    // ─── Step 11: y_h = u_h · r · γ̃[h] + β[h]   (2 levels) ─────────────
    Tensor out(H);
    const std::size_t L_pre_final = u[0].coeff_modulus_size();
    const double inv_sqrt_H = 1.0 / std::sqrt(static_cast<double>(H));
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext y = u[h];

        // u·r (ct·ct + rescale)
        multiply_inplace(pctx, y, r);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);

        // ·γ̃[h] (plain mult + rescale)
        auto gamma_pt = common::encode_scalar(ctx, gamma[h] * inv_sqrt_H,
                                              y.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, y, gamma_pt);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);

        // +β[h]  (add_plain)
        auto beta_pt = common::encode_scalar(ctx, beta[h],
                                             y.chain_index(), canonical_scale);
        add_plain_inplace(pctx, y, beta_pt);

        out[h] = std::move(y);
    }
    trace("y_i final", L_pre_final, out[0].coeff_modulus_size());

    return out;
}

}  // namespace obelisk::blocks::bert_ln1_l4

// bert_ln_l16_drain — EXPERIMENTAL drain-before-square LayerNorm.
// See bert_ln_l16_drain.cuh for the full level diagram and rationale.
//
// A/B counterpart of bert_ln_l16. Kept deliberately parallel in structure so
// the only measured differences are (a) variance squared at L=3 not L=15 and
// (b) a single post-BTS invsqrt (init + 4 Newton) instead of split 3N + 4N.

#include "bert_ln_l16_drain.cuh"
#include "ln_common.cuh"

#include "phantom.h"
#include "modswitch.cuh"   // primitives::modswitch_align_inplace / to_match_inplace

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace obelisk::blocks::bert_ln_l16_drain {

namespace common = obelisk::blocks::ln_common;

namespace {

bool trace_enabled() {
    return std::getenv("OBELISK_LN_TRACE") != nullptr;
}

void trace(const char* tag, std::size_t L_before, std::size_t L_after) {
    if (!trace_enabled()) return;
    std::cout << "  [bert_ln_l16_drain] " << tag
              << "  L: " << L_before << " → " << L_after << "\n";
}

// Drain a single ciphertext down to target level (number of moduli).
void drain_to_L(const PhantomContext& pctx, PhantomCiphertext& ct,
                std::size_t target_L) {
    while (ct.coeff_modulus_size() > target_L) {
        mod_switch_to_next_inplace(pctx, ct);
    }
}

constexpr std::size_t kVarSquareL = 3;  // level at which the 768 squarings run

}  // namespace

Tensor bert_ln(CkksContext&               ctx,
               Bts&                       bts,
               const Tensor&              input,
               const std::vector<double>& gamma,
               const std::vector<double>& beta,
               double                     eps) {
    if (input.empty()) throw std::runtime_error("bert_ln_l16_drain: empty input");
    const std::size_t H = input.size();
    if (gamma.size() != H || beta.size() != H) {
        throw std::runtime_error("bert_ln_l16_drain: gamma/beta size != hidden");
    }

    const auto& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const double inv_H = 1.0 / static_cast<double>(H);

    const std::size_t L_in = input[0].coeff_modulus_size();
    if (L_in != 16) {
        std::cerr << "[bert_ln_l16_drain] WARN: expected input L=16, got L="
                  << L_in << "\n";
    }

    // ─── Step 1: S = Σ_h x_h ───────────────────────────────────────────
    PhantomCiphertext S = input[0];
    for (std::size_t h = 1; h < H; ++h) {
        add_inplace(pctx, S, input[h]);
    }
    trace("S = Σ x", L_in, S.coeff_modulus_size());

    // ─── Step 2: ave = (1/H) · S ───────────────────────────────────────
    PhantomCiphertext ave = S;
    {
        auto inv_H_pt = common::encode_scalar(ctx, inv_H,
                                              ave.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, ave, inv_H_pt);
        rescale_to_next_inplace(pctx, ave);
        ave.set_scale(canonical_scale);
    }
    const std::size_t L_ave = ave.coeff_modulus_size();  // 15
    trace("ave = S/H", L_in, L_ave);

    // ─── Step 3: u_h = x_h − ave (main copy kept at L=15) ──────────────
    Tensor u(H);
    for (std::size_t h = 0; h < H; ++h) {
        u[h] = input[h];
        obelisk::primitives::modswitch_to_match_inplace(pctx, u[h], ave);
        sub_inplace(pctx, u[h], ave);
    }
    trace("u = x - ave", L_in, u[0].coeff_modulus_size());

    // ─── Step 4+5: DRAIN u copy to L=3, then w = Σ_h u_h² at L=3 ────────
    // Streaming: only one transient L=3 ct alive at a time.
    PhantomCiphertext w;
    {
        for (std::size_t h = 0; h < H; ++h) {
            PhantomCiphertext ud = u[h];          // copy (main u[h] stays L=15)
            drain_to_L(pctx, ud, kVarSquareL);    // 15 → 3 (free)
            const PhantomCiphertext op = ud;
            multiply_inplace(pctx, ud, op);        // u² at L=3 → rescale → L=2
            relinearize_inplace(pctx, ud, relin);
            rescale_to_next_inplace(pctx, ud);
            ud.set_scale(canonical_scale);
            if (h == 0) {
                w = ud;
            } else {
                add_inplace(pctx, w, ud);
            }
        }
    }
    const std::size_t L_w = w.coeff_modulus_size();  // 2
    trace("w = Σ u² (drained)", kVarSquareL, L_w);

    // ─── Step 6: ct_var = w · (1/H) + ε ────────────────────────────────
    PhantomCiphertext ct_var = w;
    {
        auto inv_H_pt = common::encode_scalar(ctx, inv_H,
                                              ct_var.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, ct_var, inv_H_pt);
        rescale_to_next_inplace(pctx, ct_var);
        ct_var.set_scale(canonical_scale);
        auto eps_pt = common::encode_scalar(ctx, eps,
                                            ct_var.chain_index(), canonical_scale);
        add_plain_inplace(pctx, ct_var, eps_pt);
    }
    trace("ct_var = w/H + ε", L_w, ct_var.coeff_modulus_size());

    // ─── Step 7: Partial BTS #1 (on the variance scalar) ───────────────
    drain_to_L(pctx, ct_var, 1);
    PhantomCiphertext var_bts = bts.apply(ct_var);
    var_bts.set_scale(canonical_scale);
    const std::size_t L_var_bts = var_bts.coeff_modulus_size();  // 16
    trace("Partial BTS #1", 1, L_var_bts);

    // ─── Step 8: invsqrt = affine init + 4 Newton (single stage) ───────
    // Same affine init constants as bert_ln_l16 (LN-var calibrated). The
    // bootstrapped variance var_bts (L=16) is the Newton x-source.
    PhantomCiphertext r;
    {
        const double a = -8.7455880e-02;
        const double b =  8.9815330e-01;
        r = var_bts;
        auto a_pt = common::encode_scalar(ctx, a, r.chain_index(),
                                          canonical_scale);
        multiply_plain_inplace(pctx, r, a_pt);
        rescale_to_next_inplace(pctx, r);
        r.set_scale(canonical_scale);
        auto b_pt = common::encode_scalar(ctx, b, r.chain_index(),
                                          canonical_scale);
        add_plain_inplace(pctx, r, b_pt);
    }
    trace("init r₀", L_var_bts, r.coeff_modulus_size());

    for (int n = 0; n < 4; ++n) {
        PhantomCiphertext x_aligned = var_bts;
        obelisk::primitives::modswitch_align_inplace(pctx, x_aligned, r);
        r = common::newton_iter(ctx, relin, std::move(r),
                                std::move(x_aligned), canonical_scale);
        if (trace_enabled()) {
            std::cout << "  [bert_ln_l16_drain N" << (n+1) << "] r.L = "
                      << r.coeff_modulus_size() << "\n";
        }
    }
    trace("invsqrt (init+4N)", L_var_bts, r.coeff_modulus_size());

    // ─── Step 9: Partial BTS #2 (on r) ─────────────────────────────────
    drain_to_L(pctx, r, 1);
    r = bts.apply(r);
    r.set_scale(canonical_scale);
    trace("Partial BTS #2", 1, r.coeff_modulus_size());

    // ─── Step 10+11: r'_h = γ_h·r (16→15), y_h = u_h·r'_h + β_h (15→14) ─
    Tensor out(H);
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext r_h = r;
        auto gamma_pt = common::encode_scalar(ctx, gamma[h],
                                              r_h.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, r_h, gamma_pt);
        rescale_to_next_inplace(pctx, r_h);
        r_h.set_scale(canonical_scale);

        obelisk::primitives::modswitch_align_inplace(pctx, u[h], r_h);

        PhantomCiphertext y = u[h];
        multiply_inplace(pctx, y, r_h);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);

        auto beta_pt = common::encode_scalar(ctx, beta[h],
                                             y.chain_index(), canonical_scale);
        add_plain_inplace(pctx, y, beta_pt);

        out[h] = std::move(y);
    }
    trace("y_h final", r.coeff_modulus_size(), out[0].coeff_modulus_size());

    return out;
}

}  // namespace obelisk::blocks::bert_ln_l16_drain

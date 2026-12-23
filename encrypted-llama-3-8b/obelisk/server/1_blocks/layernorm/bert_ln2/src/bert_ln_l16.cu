// bert_ln_l16 — BERT LayerNorm for input L=16, output L=14.
// New 2-partial-BTS design per the LN1 & LN2 depth table.
//
// Level diagram (see header for full table):
//   1. S = Σ x                         16 → 16   free
//   2. ave = S/H                       16 → 15   pt·ct
//   3. u = x − ave                     15 → 15   sub
//   4. w = Σ u²                        15 → 14   ct·ct
//   5. ct_var = w/H + ε                14 → 13   pt·ct + add_plain
//   6. invsqrt₁ = init + 3 Newton      13 → 1    init −1, 3·Newton −9, drain −2
//   7. Partial BTS #1                   1 → 16
//   8. invsqrt₂ = 4 Newton              16 → 1   r mod-switched to ct_saved L=13 first
//   9. Partial BTS #2                   1 → 16
//  10. r' = γ_h · r (per-h)             16 → 15
//  11. y_h = u_h · r' + β_h             15 → 14   final mul

#include "bert_ln_l16.cuh"
#include "ln_common.cuh"

#include "phantom.h"
#include "modswitch.cuh"   // primitives::modswitch_align_inplace / to_match_inplace
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (0-level, patch)

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::blocks::bert_ln_l16 {

namespace common = obelisk::blocks::ln_common;

namespace {

bool trace_enabled() {
    return std::getenv("OBELISK_LN_TRACE") != nullptr;
}

void trace(const char* tag, std::size_t L_before, std::size_t L_after) {
    if (!trace_enabled()) return;
    std::cout << "  [bert_ln_l16] " << tag
              << "  L: " << L_before << " → " << L_after << "\n";
}

// Scale trace: print the *true* recorded scale of a ct (before any
// set_scale snap) vs canonical, to localize constant scale drift. Gated on
// OBELISK_LN1_SCALE_TRACE.
bool scale_trace_enabled() {
    static const bool en = (std::getenv("OBELISK_LN1_SCALE_TRACE") != nullptr);
    return en;
}
void strace(const char* tag, const PhantomCiphertext& ct, double canonical) {
    if (!scale_trace_enabled()) return;
    const double s = ct.scale();
    std::cout.precision(15);
    std::cout << "  [LN1 SCALE] " << tag
              << "  L=" << ct.coeff_modulus_size()
              << "  true_scale=" << s
              << "  canonical=" << canonical
              << "  ratio(true/canon)=" << (s / canonical)
              << "  log2(ratio)=" << std::log2(s / canonical) << "\n";
}

}  // namespace

LnDual bert_ln_dual(CkksContext&               ctx,
                    Bts&                       bts,
                    Tensor                     input,
                    const std::vector<double>& gamma,
                    const std::vector<double>& beta,
                    double                     eps,
                    bool                       need_n,
                    std::size_t                out_n_target_L,
                    std::size_t                out_a_target_L,
                    bool                       need_a) {
    if (input.empty()) throw std::runtime_error("bert_ln_l16: empty input");
    const std::size_t H = input.size();
    if (gamma.size() != H || beta.size() != H) {
        throw std::runtime_error("bert_ln_l16: gamma/beta size != hidden");
    }

    const auto& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const double inv_H = 1.0 / static_cast<double>(H);

    const std::size_t L_in = input[0].coeff_modulus_size();
    if (L_in != 16) {
        std::cerr << "[bert_ln_l16] WARN: expected input L=16, got L="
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
        strace("ave pre-snap", ave, canonical_scale);
        ave.set_scale(canonical_scale);
    }
    const std::size_t L_ave = ave.coeff_modulus_size();  // 15
    trace("ave = S/H", L_in, L_ave);

    // ─── Step 3: u_h = x_h − ave  (mod-switch x down, sub free) ────────
    // MOVE input[h] into u[h] (input is dead after this) → no 768-ct copy, and
    // input's storage is freed here instead of being held by the caller through
    // the whole LN.
    Tensor u(H);
    for (std::size_t h = 0; h < H; ++h) {
        u[h] = std::move(input[h]);
        obelisk::primitives::modswitch_to_match_inplace(pctx, u[h], ave);
        sub_inplace(pctx, u[h], ave);
    }
    input.clear(); input.shrink_to_fit();   // 768-ct input freed (≈12 GiB @ L16)
    trace("u = x - ave", L_in, u[0].coeff_modulus_size());

    // ─── Step 4: w = Σ_h u_h² ──────────────────────────────────────────
    PhantomCiphertext w;
    {
        // First ct: w starts as u[0]².
        w = u[0];
        const PhantomCiphertext op0 = w;
        multiply_inplace(pctx, w, op0);
        relinearize_inplace(pctx, w, relin);
        rescale_to_next_inplace(pctx, w);
        strace("w (u0^2) pre-snap", w, canonical_scale);
        w.set_scale(canonical_scale);

        // Remaining: accumulate u[h]² into w.
        for (std::size_t h = 1; h < H; ++h) {
            PhantomCiphertext sq = u[h];
            const PhantomCiphertext oph = sq;
            multiply_inplace(pctx, sq, oph);
            relinearize_inplace(pctx, sq, relin);
            rescale_to_next_inplace(pctx, sq);
            sq.set_scale(canonical_scale);
            add_inplace(pctx, w, sq);
        }
    }
    const std::size_t L_w = w.coeff_modulus_size();  // 14
    trace("w = Σ u²", L_ave, L_w);

    // ─── Step 5: ct_var = w · (1/H) + ε ────────────────────────────────
    PhantomCiphertext ct_var = w;
    {
        auto inv_H_pt = common::encode_scalar(ctx, inv_H,
                                              ct_var.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, ct_var, inv_H_pt);
        rescale_to_next_inplace(pctx, ct_var);
        strace("ct_var pre-snap", ct_var, canonical_scale);
        ct_var.set_scale(canonical_scale);
        auto eps_pt = common::encode_scalar(ctx, eps,
                                            ct_var.chain_index(), canonical_scale);
        add_plain_inplace(pctx, ct_var, eps_pt);
    }
    const std::size_t L_ct = ct_var.coeff_modulus_size();  // 13
    trace("ct_var = w/H + ε", L_w, L_ct);

    // Save ct_var for Newton iterations across both invsqrt stages.
    const PhantomCiphertext ct_saved = ct_var;

    // ─── Step 6: invsqrt₁ = affine init + 3 Newton (10 lvl + 2 drain) ──
    //
    // ct_var ∈ ~[0.96, 6.79] (BERT layer-0 per-token variance, measured).
    // Affine init: r₀ ≈ a · ct_var + b  (LSQ fit, same as old bert_ln2_l14
    // since the underlying var range hasn't moved).
    PhantomCiphertext r;
    {
        const double a = -8.7455880e-02;
        const double b =  8.9815330e-01;
        r = ct_var;
        auto a_pt = common::encode_scalar(ctx, a, r.chain_index(),
                                          canonical_scale);
        multiply_plain_inplace(pctx, r, a_pt);
        rescale_to_next_inplace(pctx, r);
        r.set_scale(canonical_scale);
        auto b_pt = common::encode_scalar(ctx, b, r.chain_index(),
                                          canonical_scale);
        add_plain_inplace(pctx, r, b_pt);
    }
    trace("init r₀", L_ct, r.coeff_modulus_size());

    for (int n = 0; n < 3; ++n) {
        PhantomCiphertext x_aligned = ct_saved;
        obelisk::primitives::modswitch_align_inplace(pctx, x_aligned, r);
        r = common::newton_iter(ctx, relin, std::move(r),
                                std::move(x_aligned), canonical_scale);
        if (trace_enabled()) {
            std::cout << "  [bert_ln_l16 stg1 N" << (n+1) << "] r.L = "
                      << r.coeff_modulus_size() << "\n";
        }
    }
    trace("invsqrt₁ (init+3N)", L_ct, r.coeff_modulus_size());

    // Drain r to L=1 for BTS.
    while (r.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, r);
    }

    // ─── Step 7: Partial BTS #1 ────────────────────────────────────────
    strace("BTS#1 input (r drained)", r, canonical_scale);
    r = bts.apply(r);
    strace("BTS#1 output pre-snap", r, canonical_scale);
    r.set_scale(canonical_scale);
    trace("Partial BTS #1", 1, r.coeff_modulus_size());

    // ─── Step 8: invsqrt₂ = 4 Newton iters (last folds 1/P prescale) ────
    // r at L=16, ct_saved at L=13. First iter mod-switches r down to L=13.
    // Each subsequent iter drops r 3 lvl and ct_saved.copy() down to match.
    // After 4 iters: r at L=1 (exact fit).
    //
    // BTS#2 PRESCALE (kBts2Prescale): unlike BTS#1, the BTS#2 output is the
    // FINAL r — no Newton follows it to self-correct the bootstrap's value
    // error. The FHE-MP-CNN modular-reduction approximation injects a value
    // bias that grows super-linearly with message magnitude (≈ −0.034 on the
    // LN1 r≈1.4 message, ≈ −0.004 on the LN2 r≈0.44 message — measured via the
    // sin/cos cubic term). Left uncorrected it appears downstream as a clean
    // constant scale on the LN output (~−2.1% for LN1's variance range). To
    // remove it we emit r/P just before BTS#2 (folded into the LAST Newton's
    // constants for free), so the bootstrap sees a P× smaller message; we then
    // restore the magnitude with a level-free integer ×P after BTS#2. The
    // residual bias scales down ~1/P² (message ×1/P shrinks the cubic error
    // ~1/P³, the ×P restore brings back ~1/P²). P=16 ⇒ bias ÷~256.
    constexpr std::uint64_t kBts2Prescale = 16;
    for (int n = 0; n < 4; ++n) {
        PhantomCiphertext x_aligned = ct_saved;
        obelisk::primitives::modswitch_align_inplace(pctx, x_aligned, r);
        const double out_scale =
            (n == 3) ? (1.0 / static_cast<double>(kBts2Prescale)) : 1.0;
        r = common::newton_iter(ctx, relin, std::move(r),
                                std::move(x_aligned), canonical_scale, out_scale);
        if (trace_enabled()) {
            std::cout << "  [bert_ln_l16 stg2 N" << (n+1) << "] r.L = "
                      << r.coeff_modulus_size() << "\n";
        }
    }
    trace("invsqrt₂ (4N, last ×1/P)", 16, r.coeff_modulus_size());

    // Drain r to L=1 for BTS (no-op if exactly at L=1).
    while (r.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, r);
    }

    // ─── Step 9: Partial BTS #2 (on the P-shrunk message) ──────────────
    strace("BTS#2 input (r/P drained)", r, canonical_scale);
    r = bts.apply(r);
    strace("BTS#2 output pre-snap", r, canonical_scale);
    r.set_scale(canonical_scale);
    // Restore magnitude: r ← r · P  (level-free integer multiply; scale and
    // level unchanged). r is now the unbiased 1/√(var) at L=16.
    // ln_r_post_boot: optional real projection (restore becomes P/2) / imag probe.
    multiply_int_scalar_inplace(pctx, r,
        common::ln_r_post_boot(ctx, bts.galois_keys(), r, kBts2Prescale,
                               canonical_scale, "LN1 r post-BTS"));
    r.set_scale(canonical_scale);
    trace("Partial BTS #2 (+×P restore)", 1, r.coeff_modulus_size());

    // ─── Step 10+11: per-h r'_h = γ_h · r (16→15), y_h = u_h · r' + β_h (15→14)
    //
    // u_h is at L=L_ave=15 (untouched since step 3). r is at L=16. We
    // process h-by-h to keep peak memory bounded — only one r'_h alive
    // at a time.
    LnDual out;
    if (need_n) out.n.resize(H);
    if (need_a) out.a.resize(H);
    for (std::size_t h = 0; h < H; ++h) {
        // ── n_h = u_h · r  (normalized, one mult → L=15) — only if requested.
        if (need_n) {
            PhantomCiphertext u_n = u[h];
            PhantomCiphertext r_n = r;
            obelisk::primitives::modswitch_align_inplace(pctx, u_n, r_n);
            PhantomCiphertext n_h = u_n;
            multiply_inplace(pctx, n_h, r_n);
            relinearize_inplace(pctx, n_h, relin);
            rescale_to_next_inplace(pctx, n_h);
            n_h.set_scale(canonical_scale);
            // Per-h drain to the requested output level so out.n never accumulates
            // at the full level (cascade memory).
            while (out_n_target_L > 0 && n_h.coeff_modulus_size() > out_n_target_L)
                mod_switch_to_next_inplace(pctx, n_h);
            out.n[h] = std::move(n_h);
        }

        // n-only path (FFN re-derive): skip the affine a entirely — the residual
        // re-derives a = γ⊙n + β from n, so LN1's a would only be discarded.
        if (!need_a) { u[h] = PhantomCiphertext(); continue; }  // free u[h] here — the
        // skipped a-block's std::move(u[h]) used to release it; without this u stays
        // full-width (768 ct @ L15) alongside n and the LN peak spikes ~+12 GiB.

        // ── a_h = u_h · (γ_h·r) + β_h  (affine → L=14) ────────────────────
        // r'_h = γ[h] · r   (pt·ct + rescale → -1 lvl on a copy of r)
        PhantomCiphertext r_h = r;
        auto gamma_pt = common::encode_scalar(ctx, gamma[h],
                                              r_h.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, r_h, gamma_pt);
        rescale_to_next_inplace(pctx, r_h);
        r_h.set_scale(canonical_scale);

        // Align u[h] and r_h to a common level.
        obelisk::primitives::modswitch_align_inplace(pctx, u[h], r_h);

        // y_h = u_h · r_h  (ct·ct + rescale → -1 lvl). MOVE u[h] in → frees it
        // progressively, so u shrinks across the loop instead of staying full.
        PhantomCiphertext y = std::move(u[h]);
        multiply_inplace(pctx, y, r_h);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);

        // y += β[h]  (add_plain, free)
        auto beta_pt = common::encode_scalar(ctx, beta[h],
                                             y.chain_index(), canonical_scale);
        add_plain_inplace(pctx, y, beta_pt);

        while (out_a_target_L > 0 && y.coeff_modulus_size() > out_a_target_L)
            mod_switch_to_next_inplace(pctx, y);
        out.a[h] = std::move(y);
    }
    u.clear(); u.shrink_to_fit();
    trace("y_h final", r.coeff_modulus_size(),
          need_a ? out.a[0].coeff_modulus_size() : out.n[0].coeff_modulus_size());

    return out;
}

Tensor bert_ln(CkksContext&               ctx,
               Bts&                       bts,
               Tensor                     input,
               const std::vector<double>& gamma,
               const std::vector<double>& beta,
               double                     eps) {
    // .a-only path: skip the normalized .n output entirely (need_n=false).
    return bert_ln_dual(ctx, bts, std::move(input), gamma, beta, eps,
                        /*need_n=*/false).a;
}

}  // namespace obelisk::blocks::bert_ln_l16

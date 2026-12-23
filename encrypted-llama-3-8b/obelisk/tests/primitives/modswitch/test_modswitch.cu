// Accuracy + contract gate for primitives/modswitch.
// Generates random x inline, encrypts at the fresh level (coeff_modulus_size
// == 3 under test_minimal), and checks: target-level drop preserves value and
// lands at the target; no-op; upward throw; reference forms (to_match, align).
// Exercises both the PhantomContext core (drop) and the CkksContext overloads.
// Exits 0 on pass, 1 on fail.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "modswitch.cuh"
#include "phantom.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr double      kCosineThreshold = 0.99999;
constexpr double      kLInfThreshold   = 1e-3;

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0.0, nx = 0.0, ny = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        dot += x[i] * y[i];
        nx  += x[i] * x[i];
        ny  += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}

double l_inf(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        m = std::max(m, std::abs(x[i] - y[i]));
    }
    return m;
}

}  // namespace

int main() {
    obelisk::CkksContext ctx(obelisk::CkksParams::test_minimal());
    const std::size_t slots = ctx.slot_count();

    std::cout << "[modswitch] CKKS slots=" << slots
              << " (preset: test_minimal)\n";

    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> x(slots);
    for (std::size_t i = 0; i < slots; ++i) x[i] = dist(rng);

    PhantomPlaintext  pt;
    PhantomCiphertext ct;
    ctx.encoder().encode(ctx.context(), x, ctx.params().scale, pt);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    const std::size_t fresh_L = ct.coeff_modulus_size();
    std::cout << "[modswitch] fresh L = " << fresh_L << "\n";

    if (fresh_L < 3) {
        std::cout << "[modswitch] FAIL: fresh L=" << fresh_L
                  << " too small to exercise a real level drop\n";
        return 1;
    }
    const std::size_t target_L = fresh_L - 1;  // drop exactly one level

    bool ok = true;

    // (1) Value-preserving level drop L=fresh -> target_L.
    //     Exercises the PhantomContext *core* form directly.
    PhantomCiphertext ct_out =
        obelisk::primitives::modswitch(ctx.context(), ct, target_L);
    const std::size_t out_L = ct_out.coeff_modulus_size();

    PhantomPlaintext pt_out;
    std::vector<double> actual;
    ctx.secret_key().decrypt(ctx.context(), ct_out, pt_out);
    ctx.encoder().decode(ctx.context(), pt_out, actual);
    actual.resize(slots);

    const double cos  = cosine(actual, x);
    const double linf = l_inf(actual, x);
    const bool level_ok = (out_L == target_L);
    std::cout << "[modswitch] drop " << fresh_L << " -> " << out_L
              << "  cosine=" << cos << " (>= " << kCosineThreshold << ")"
              << "  L_inf=" << linf << " (<= " << kLInfThreshold << ")"
              << "  level_ok=" << (level_ok ? "yes" : "NO") << "\n";
    ok = ok && (cos >= kCosineThreshold) && (linf <= kLInfThreshold) && level_ok;

    // (2) No-op: target == current level leaves the level unchanged (CkksContext).
    PhantomCiphertext ct_noop = obelisk::primitives::modswitch(ctx, ct, fresh_L);
    const bool noop_ok = (ct_noop.coeff_modulus_size() == fresh_L);
    std::cout << "[modswitch] no-op (L=" << fresh_L << ") level_ok="
              << (noop_ok ? "yes" : "NO") << "\n";
    ok = ok && noop_ok;

    // (3) Upward request throws.
    bool threw = false;
    try {
        PhantomCiphertext tmp = obelisk::primitives::modswitch(ctx, ct, fresh_L + 1);
        (void)tmp;
    } catch (const std::exception&) {
        threw = true;
    }
    std::cout << "[modswitch] upward (L=" << (fresh_L + 1) << ") threw="
              << (threw ? "yes" : "NO") << "\n";
    ok = ok && threw;

    // Helper: decrypt+decode a ct to a slot vector.
    auto decode_ct = [&](const PhantomCiphertext& c) {
        PhantomPlaintext p;
        std::vector<double> v;
        ctx.secret_key().decrypt(ctx.context(), c, p);
        ctx.encoder().decode(ctx.context(), p, v);
        v.resize(slots);
        return v;
    };

    // Build a reference ct at a strictly lower level than the fresh ct.
    PhantomCiphertext ref_low = obelisk::primitives::modswitch(ctx, ct, target_L);

    // (4) Reference form: modswitch_to_match drops ct to ref_low's level.
    PhantomCiphertext ct_match = obelisk::primitives::modswitch_to_match(ctx, ct, ref_low);
    const bool match_level_ok = (ct_match.coeff_modulus_size() == target_L);
    const std::vector<double> match_vals = decode_ct(ct_match);
    const double match_cos  = cosine(match_vals, x);
    const double match_linf = l_inf(match_vals, x);
    std::cout << "[modswitch] to_match -> L=" << ct_match.coeff_modulus_size()
              << "  cosine=" << match_cos << "  L_inf=" << match_linf
              << "  level_ok=" << (match_level_ok ? "yes" : "NO") << "\n";
    ok = ok && match_level_ok && (match_cos >= kCosineThreshold)
            && (match_linf <= kLInfThreshold);
    // to_match with ref at a HIGHER level than ct must throw.
    bool match_threw = false;
    try {
        PhantomCiphertext tmp =
            obelisk::primitives::modswitch_to_match(ctx, ref_low, ct);  // ref=ct higher
        (void)tmp;
    } catch (const std::exception&) {
        match_threw = true;
    }
    std::cout << "[modswitch] to_match upward threw="
              << (match_threw ? "yes" : "NO") << "\n";
    ok = ok && match_threw;

    // (5) Symmetric align: a (fresh) + b (low) -> both at target_L, a preserved.
    PhantomCiphertext a_hi = ct;        // fresh, L=fresh_L
    PhantomCiphertext b_lo = ref_low;   // L=target_L
    obelisk::primitives::modswitch_align_inplace(ctx, a_hi, b_lo);
    const bool align_level_ok = (a_hi.coeff_modulus_size() == target_L)
                             && (b_lo.coeff_modulus_size() == target_L);
    const std::vector<double> align_vals = decode_ct(a_hi);
    const double align_cos = cosine(align_vals, x);
    std::cout << "[modswitch] align -> a@L=" << a_hi.coeff_modulus_size()
              << " b@L=" << b_lo.coeff_modulus_size()
              << "  cosine(a,x)=" << align_cos
              << "  level_ok=" << (align_level_ok ? "yes" : "NO") << "\n";
    ok = ok && align_level_ok && (align_cos >= kCosineThreshold);

    // (5b) Symmetric align, args swapped: low first, high second -> exercises
    // the other branch. Both must still land at the lower level.
    PhantomCiphertext c_lo = obelisk::primitives::modswitch(ctx, ct, target_L);  // low
    PhantomCiphertext d_hi = ct;                                                // fresh/high
    obelisk::primitives::modswitch_align_inplace(ctx, c_lo, d_hi);
    const bool align2_level_ok = (c_lo.coeff_modulus_size() == target_L)
                              && (d_hi.coeff_modulus_size() == target_L);
    const std::vector<double> align2_vals = decode_ct(d_hi);
    const double align2_cos = cosine(align2_vals, x);
    std::cout << "[modswitch] align(swapped) -> c@L=" << c_lo.coeff_modulus_size()
              << " d@L=" << d_hi.coeff_modulus_size()
              << "  cosine(d,x)=" << align2_cos
              << "  level_ok=" << (align2_level_ok ? "yes" : "NO") << "\n";
    ok = ok && align2_level_ok && (align2_cos >= kCosineThreshold);

    std::cout << "[modswitch] " << (ok ? "PASS" : "FAIL") << "\n";
    // --- cost probe -------------------------------------------------------
    // phantom's mod_switch drops RNS limbs; a library whose level-down is a
    // per-level Mult+Rescale costs more. Measure ours for comparison.
    {
        constexpr int kWarm = 3, kRep = 20;
        PhantomPlaintext  pt_c;
        PhantomCiphertext ct_c;
        ctx.encoder().encode(ctx.context(), x, ctx.params().scale, pt_c);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt_c, ct_c);
        const std::size_t L_in = ct_c.coeff_modulus_size();
        for (int i = 0; i < kWarm; ++i) {
            PhantomCiphertext t = ct_c;
            obelisk::primitives::modswitch_inplace(ctx, t, L_in - 1);
        }
        cudaDeviceSynchronize();
        auto t0 = std::chrono::system_clock::now();
        for (int i = 0; i < kRep; ++i) {
            PhantomCiphertext t = ct_c;
            obelisk::primitives::modswitch_inplace(ctx, t, L_in - 1);
        }
        cudaDeviceSynchronize();
        const double per = std::chrono::duration<double>(
            std::chrono::system_clock::now() - t0).count() / kRep;
        std::cout << "[modswitch] cost: 1-level drop = " << (per * 1e6)
                  << " us/ct (includes the ct deep copy)\n";
    }

    return ok ? 0 : 1;
}

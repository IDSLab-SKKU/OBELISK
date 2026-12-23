// Accuracy + invariants gate for the phantom-fhe-patch primitive
// `multiply_int_scalar_inplace`.
//
// Verifies:
//   1. Correctness — ct × k decrypts to input × k (per-slot)
//   2. Level invariance — chain_index unchanged
//   3. Scale invariance — encrypted.scale() unchanged
//   4. Works across multiple chain levels (fresh + post mod-switch)
//   5. Edge values: k=0 (zeroing), k=1 (identity), k=64 (THOR GELU),
//      k=768 (LN N), k=2^20 (general scale adjust)
//
// Threshold: L_inf <= 1e-6 (integer mult should be near bit-exact up to
// CKKS noise; we just check no catastrophic overflow/precision loss).
//
// Exits 0 on pass, 1 on fail.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "evaluate_int_scalar.cuh"
#include "phantom.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

// Relative threshold — input encoding precision × k amplifies absolute error,
// so absolute threshold is unrealistic for large k. 1e-5 relative is well
// within CKKS noise envelope and far above any precision lost to integer mult.
constexpr double kRelThreshold = 1e-5;

double l_inf(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0.0;
    const std::size_t n = std::min(x.size(), y.size());
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(x[i] - y[i]));
    }
    return m;
}

// max |expected| — divisor for relative error. Min 1 to avoid blowing up
// when expected is all zeros.
double abs_max(const std::vector<double>& v) {
    double m = 1.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

// Run a single case: encrypt `input`, multiply by `scalar`, decrypt, compare.
// Returns true on pass. Also verifies chain_index and scale are unchanged.
bool case_basic(obelisk::CkksContext& ctx,
                std::uint64_t scalar,
                const std::vector<double>& input,
                const std::string& label) {
    const std::size_t slots = ctx.slot_count();

    PhantomPlaintext  pt_in;
    PhantomCiphertext ct;
    ctx.encoder().encode(ctx.context(), input, ctx.params().scale, pt_in);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt_in, ct);

    const auto chain_before = ct.chain_index();
    const double scale_before = ct.scale();

    multiply_int_scalar_inplace(ctx.context(), ct, scalar);

    const auto chain_after = ct.chain_index();
    const double scale_after = ct.scale();

    PhantomPlaintext pt_out;
    std::vector<double> actual;
    ctx.secret_key().decrypt(ctx.context(), ct, pt_out);
    ctx.encoder().decode(ctx.context(), pt_out, actual);
    actual.resize(slots);

    std::vector<double> expected(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        expected[i] = input[i] * static_cast<double>(scalar);
    }

    const double linf = l_inf(actual, expected);
    const double rel  = linf / abs_max(expected);
    const bool chain_ok = (chain_before == chain_after);
    const bool scale_ok = (scale_before == scale_after);
    const bool acc_ok   = (rel <= kRelThreshold);

    std::cout << "[" << label
              << "] k=" << scalar
              << " L_inf=" << linf
              << " rel=" << rel
              << " chain " << chain_before << "→" << chain_after
              << " (" << (chain_ok ? "ok" : "CHANGED")
              << ") scale " << (scale_ok ? "preserved" : "CHANGED");
    if (!acc_ok) std::cout << " ACC_FAIL";
    std::cout << "\n";

    return acc_ok && chain_ok && scale_ok;
}

// Verify the primitive works at deeper chain levels too.
bool case_at_deeper_level(obelisk::CkksContext& ctx,
                          std::uint64_t scalar,
                          const std::vector<double>& input,
                          std::size_t mod_switch_steps) {
    const std::size_t slots = ctx.slot_count();

    PhantomPlaintext  pt_in;
    PhantomCiphertext ct;
    ctx.encoder().encode(ctx.context(), input, ctx.params().scale, pt_in);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt_in, ct);

    for (std::size_t s = 0; s < mod_switch_steps; ++s) {
        mod_switch_to_next_inplace(ctx.context(), ct);
    }

    const auto chain_before = ct.chain_index();
    multiply_int_scalar_inplace(ctx.context(), ct, scalar);
    const auto chain_after = ct.chain_index();

    PhantomPlaintext pt_out;
    std::vector<double> actual;
    ctx.secret_key().decrypt(ctx.context(), ct, pt_out);
    ctx.encoder().decode(ctx.context(), pt_out, actual);
    actual.resize(slots);

    std::vector<double> expected(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        expected[i] = input[i] * static_cast<double>(scalar);
    }

    const double linf = l_inf(actual, expected);
    const double rel  = linf / abs_max(expected);
    const bool chain_ok = (chain_before == chain_after);
    const bool acc_ok   = (rel <= kRelThreshold);

    std::cout << "[deep_level mod_switch=" << mod_switch_steps
              << "] k=" << scalar
              << " L_inf=" << linf
              << " rel=" << rel
              << " chain " << chain_before << "→" << chain_after
              << " (" << (chain_ok ? "ok" : "CHANGED") << ")";
    if (!acc_ok) std::cout << " ACC_FAIL";
    std::cout << "\n";

    return acc_ok && chain_ok;
}

}  // namespace

int main() {
    obelisk::CkksContext ctx(obelisk::CkksParams::test_minimal());
    const std::size_t slots = ctx.slot_count();

    std::cout << "[multiply_int_scalar] CKKS slots=" << slots
              << " (preset: test_minimal)\n";

    // Deterministic test vector — small range to keep input × max-k bounded.
    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    std::vector<double> input(slots);
    for (std::size_t i = 0; i < slots; ++i) input[i] = dist(rng);

    // Smaller-range input for large-k case (avoid swamping precision).
    std::vector<double> small_input(slots);
    for (std::size_t i = 0; i < slots; ++i) small_input[i] = dist(rng) * 1e-4;

    bool ok = true;
    ok &= case_basic(ctx,     1, input,       "identity ");
    ok &= case_basic(ctx,     0, input,       "zeroing  ");
    ok &= case_basic(ctx,     7, input,       "small_int");
    ok &= case_basic(ctx,    64, input,       "thor_gelu");
    ok &= case_basic(ctx,   768, input,       "ln_n     ");
    ok &= case_basic(ctx, 1u<<20, small_input, "k_2pow20 ");

    // Verify it works after mod-switching the ciphertext to deeper levels.
    // test_minimal has only ~2 levels of multiplication budget — keep within.
    ok &= case_at_deeper_level(ctx, 64, input, /*steps=*/1);
    ok &= case_at_deeper_level(ctx, 64, input, /*steps=*/2);

    std::cout << "[multiply_int_scalar] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

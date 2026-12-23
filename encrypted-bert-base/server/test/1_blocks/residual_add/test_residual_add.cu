// Accuracy gate for blocks/residual_add.
// Generates random a, b inline (residual_add is too trivial to justify an
// external fixture file), runs the block, and compares against the plain
// reference computed inline. Exits 0 on pass, 1 on fail.
//

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "residual_add.cuh"
#include "phantom.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr double kCosineThreshold = 0.999999;
constexpr double kLInfThreshold   = 1e-3;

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

    std::cout << "[residual_add] CKKS slots=" << slots
              << " (preset: test_minimal)\n";

    // Generate random a, b. seed is fixed so failures are reproducible.
    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(slots), b(slots), expected(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
        expected[i] = a[i] + b[i];
    }

    // Encode + encrypt.
    PhantomPlaintext   pt_a, pt_b;
    PhantomCiphertext  ct_a, ct_b;
    ctx.encoder().encode(ctx.context(), a, ctx.params().scale, pt_a);
    ctx.encoder().encode(ctx.context(), b, ctx.params().scale, pt_b);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt_a, ct_a);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt_b, ct_b);

    // Block under test.
    PhantomCiphertext ct_out =
        obelisk::blocks::residual_add(ctx, ct_a, ct_b);

    // Decrypt + decode.
    PhantomPlaintext pt_out;
    std::vector<double> actual;
    ctx.secret_key().decrypt(ctx.context(), ct_out, pt_out);
    ctx.encoder().decode(ctx.context(), pt_out, actual);
    actual.resize(slots);

    const double cos  = cosine(actual, expected);
    const double linf = l_inf(actual, expected);

    std::cout << "[residual_add] cosine = " << cos
              << " (threshold >= " << kCosineThreshold << ")\n"
              << "[residual_add] L_inf  = " << linf
              << " (threshold <= " << kLInfThreshold << ")\n";

    const bool ok = (cos >= kCosineThreshold) && (linf <= kLInfThreshold);
    std::cout << "[residual_add] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

// Accuracy + contract gate for blocks::matmul_ctct.
//
// This slot was previously reserved ("qkt moved to tests/2_pipeline/attention/
// 2_qkt/"), so the block had no gate of its own. matmul_ctct's contract is
// purely arithmetic — result = sum_c A[c]*B[c], slot-wise — so an inline
// reference is exact; no BERT fixture is needed.
//
// Fixture: mt19937_64(0), uniform(-0.5, 0.5), A then B per index.
//
// PASS: cosine >= 0.99999, max|err| <= 1e-3, level L -> L-1, scale == requested.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "matmul_ctct.cuh"
#include "modswitch.cuh"
#include "phantom.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr double      kCosineThreshold = 0.99999;
constexpr double      kLInfThreshold   = 1e-3;
constexpr std::size_t kLen             = 64;   // BERT head_dim

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double d = 0, nx = 0, ny = 0;
    for (std::size_t i = 0; i < x.size(); ++i) { d += x[i]*y[i]; nx += x[i]*x[i]; ny += y[i]*y[i]; }
    return d / (std::sqrt(nx) * std::sqrt(ny));
}
double l_inf(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0; for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i]-y[i]));
    return m;
}

}  // namespace

int main() {
    // default_preset (N=2^16 -> 32768 slots), mod-switched to L=14 (32768 slots,
    // ~14 RNS primes), the shape of the deployed attention products.
    // test_minimal would be N=2^15 with 4 primes — not a comparable workload.
    obelisk::CkksContext ctx(obelisk::CkksParams::default_preset());
    const std::size_t slots = ctx.slot_count();
    constexpr std::size_t kTargetL = 14;
    std::cout << "[matmul_ctct] phantom slots=" << slots << " len=" << kLen
              << " target L=" << kTargetL << "\n";

    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    std::vector<std::vector<double>> A(kLen), B(kLen);
    std::vector<double> expected(slots, 0.0);
    for (std::size_t c = 0; c < kLen; ++c) {
        A[c].resize(slots); B[c].resize(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            A[c][i] = dist(rng);
            B[c][i] = dist(rng);
            expected[i] += A[c][i] * B[c][i];
        }
    }

    obelisk::Tensor ctA(kLen), ctB(kLen);
    for (std::size_t c = 0; c < kLen; ++c) {
        PhantomPlaintext pa, pb;
        ctx.encoder().encode(ctx.context(), A[c], ctx.params().scale, pa);
        ctx.encoder().encode(ctx.context(), B[c], ctx.params().scale, pb);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pa, ctA[c]);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pb, ctB[c]);
        obelisk::primitives::modswitch_inplace(ctx, ctA[c], kTargetL);
        obelisk::primitives::modswitch_inplace(ctx, ctB[c], kTargetL);
    }

    const std::size_t L_in = ctA[0].coeff_modulus_size();
    const double out_scale = ctx.params().scale;

    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    PhantomCiphertext out =
        obelisk::blocks::matmul_ctct(ctx, ctA, 0, ctB, 0, kLen, out_scale);
    cudaDeviceSynchronize();
    const double dt = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    PhantomPlaintext pt_out;
    std::vector<double> actual;
    ctx.secret_key().decrypt(ctx.context(), out, pt_out);
    ctx.encoder().decode(ctx.context(), pt_out, actual);
    actual.resize(slots);

    const double cos  = cosine(actual, expected);
    const double linf = l_inf(actual, expected);
    const std::size_t L_out = out.coeff_modulus_size();

    std::cout << "[matmul_ctct] elapsed = " << (dt * 1e3) << " ms\n"
              << "[matmul_ctct] level   " << L_in << " -> " << L_out << " (expect -1)\n"
              << "[matmul_ctct] scale   " << out.scale() << " (expect " << out_scale << ")\n"
              << "[matmul_ctct] cosine  = " << cos  << " (>= " << kCosineThreshold << ")\n"
              << "[matmul_ctct] L_inf   = " << linf << " (<= " << kLInfThreshold << ")\n";

    const bool ok = (cos >= kCosineThreshold) && (linf <= kLInfThreshold)
                    && (L_out == L_in - 1) && (out.scale() == out_scale);
    std::cout << "[matmul_ctct] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

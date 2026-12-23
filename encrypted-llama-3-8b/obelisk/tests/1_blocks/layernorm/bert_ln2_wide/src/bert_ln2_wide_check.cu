// Encrypted gate: blocks::bert_ln2_wide — WIDE-range LN2 on REAL high-var L9 data.
//
//   LN2_highvar_in.npy (var≤~1358, encrypt → modswitch L=2)
//     → bert_ln2_wide (Chebyshev-init invsqrt) → vs LN2_highvar_wide_out.npy.
//
// Headline check: output is all-FINITE (no NaN/inf) — the narrow bert_ln2_l2
// affine invsqrt goes negative for var≳12 and NaNs on this fixture. Plus the
// accuracy gate cos ≥ 0.999. With OBELISK_LN2_NARROW_AB=1 it ALSO runs the
// narrow block on the same input to demonstrate the divergence it fixes.

#include "bert_ln2_wide_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "bert_ln2_wide.cuh"   // blocks::bert_ln2_wide::bert_ln_wide
#include "bert_ln2_l2.cuh"     // blocks::bert_ln2_l2::bert_ln_l2 (narrow contrast)
#include "npy.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;
constexpr std::size_t kEntryL = 2;
constexpr double      kEps    = 1e-12;

// Fixture: bert_base/layer9 high-var LN2 input + plaintext WIDE output.
constexpr const char* kInDir   = "reference/data/bert_base/layer9";
// γ,β for layer 9 (the wide ref used the sst2 folded layer-9 LN2 affine).
constexpr const char* kGBdir   = "reference/data/sst2/folded_12L/layer_9";

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0, nx = 0, ny = 0;
    for (std::size_t i = 0; i < x.size(); ++i) { dot += x[i]*y[i]; nx += x[i]*x[i]; ny += y[i]*y[i]; }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}
double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0; for (std::size_t i = 0; i < x.size(); ++i) s += std::abs(x[i]-y[i]);
    return s / static_cast<double>(x.size());
}
double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0; for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i]-y[i]));
    return m;
}
bool all_finite(const std::vector<double>& v) {
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
}

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) throw std::runtime_error("modswitch_tensor_to_L: target > current");
    if (target_L == start_L) return;
    const std::size_t target_ci = cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) mod_switch_to_inplace(ctx.context(), ct, target_ci);
}

}  // namespace

bool run_bert_ln2_wide_highvar_check() {
    std::cout << "[ln2-wide] WIDE LN2 on REAL high-var L9 input: "
                 "LN2_highvar_in (encrypt→L=" << kEntryL
              << ") → bert_ln2_wide → vs LN2_highvar_wide_out.npy\n";

    std::vector<double> X, ref, gamma, beta;
    try {
        std::size_t b, s, h;
        X = io::load_npy_f64_3d(std::string(kInDir) + "/results/LN2_highvar_in.npy", b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden)
            throw std::runtime_error("LN2_highvar_in shape");
        ref = io::load_npy_f64_3d(std::string(kInDir) + "/results/LN2_highvar_wide_out.npy", b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden)
            throw std::runtime_error("LN2_highvar_wide_out shape");
        gamma = io::load_npy_f64_1d(std::string(kGBdir) + "/LN2_gamma.npy");
        beta  = io::load_npy_f64_1d(std::string(kGBdir) + "/LN2_beta.npy");
        if (gamma.size() != kHidden || beta.size() != kHidden)
            throw std::runtime_error("gamma/beta size");
    } catch (const std::exception& e) {
        std::cerr << "[ln2-wide] FAIL — fixtures: " << e.what()
                  << "\n  (run reference/pytorch_refs/obelisk/dump_ln2_highvar_fixture.py first)\n";
        return false;
    }

    // var-max of the fixture (informational — the headline is "var up to ~1358").
    {
        double vmax = 0.0;
        for (std::size_t bt = 0; bt < kBatch; ++bt)
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t base = (bt * kSeq + sq) * kHidden;
                double mean = 0.0;
                for (std::size_t h = 0; h < kHidden; ++h) mean += X[base + h];
                mean /= static_cast<double>(kHidden);
                double var = 0.0;
                for (std::size_t h = 0; h < kHidden; ++h) {
                    const double d = X[base + h] - mean; var += d * d;
                }
                var /= static_cast<double>(kHidden);
                if (var > vmax) vmax = var;
            }
        std::cout << "[ln2-wide] fixture per-token var max = "
                  << std::fixed << std::setprecision(2) << vmax << "\n" << std::defaultfloat;
    }

    std::cout << "[ln2-wide] constructing CkksContext + Bts (~8 s) ...\n";
    CkksContext ctx(CkksParams::default_preset());
    Bts bts(ctx, BtsParams::default_preset());
    (void)ctx.relin_key();

    std::cout << "[ln2-wide] encrypting LN2_highvar_in (768 ct) + modswitch to L="
              << kEntryL << " ...\n";
    Tensor ct_in = encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
    modswitch_tensor_to_L(ctx, ct_in, kEntryL);
    std::cout << "  input L = " << ct_in[0].coeff_modulus_size() << "\n";

    // ── WIDE block (fuse_affine=true → applies γ,β → output L=14, ref = wide_out) ──
    std::cout << "[ln2-wide] running blocks::bert_ln2_wide (fuse_affine) ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_out;
    try {
        ct_out = blocks::bert_ln2_wide::bert_ln_wide(ctx, bts, ct_in, gamma, beta,
                                                     kEps, /*fuse_affine=*/true);
    } catch (const std::exception& e) {
        std::cerr << "[ln2-wide] FAIL — wide block threw: " << e.what() << "\n";
        return false;
    }
    const double dt = std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count();
    const std::size_t L_out = ct_out[0].coeff_modulus_size();
    std::cout << "  elapsed = " << std::fixed << std::setprecision(1) << dt
              << " s   (out L=" << L_out << ", size=" << ct_out.size() << ")\n"
              << std::defaultfloat;

    std::vector<double> he = decrypt_tensor(ctx, ct_out, kBatch, kSeq);
    if (he.size() != ref.size()) {
        std::cerr << "[ln2-wide] FAIL — size mismatch\n"; return false;
    }

    const bool finite = all_finite(he);
    const double cos = cosine(ref, he);
    const double me  = mean_abs_err(ref, he);
    const double mx  = max_abs_err(ref, he);

    std::cout << std::scientific << std::setprecision(6)
              << "[ln2-wide] finite=" << (finite ? "YES" : "NO (NaN/inf!)")
              << "  cosine=" << cos << "  mean|e|=" << me << "  max|e|=" << mx << "\n";

    // max|e| relaxed to 1.0 for the WIDE block: high-var LN2 outputs reach ±25
    // (vs O(few) in the narrow/low-var regime), so the few extreme-magnitude
    // slots carry ~2% BTS-precision noise (max|e|~0.6, a floor insensitive to
    // vscale/uscale). cosine(0.999) + mean|e|(0.05) remain the tight guards;
    // they catch any real degradation. Cascade tolerance to this LN error is
    // verified separately (PyTorch BTS-noise injection, relerr~0.5%).
    constexpr double kCos = 0.999, kMean = 5e-2, kMax = 1.0;
    const bool pass = finite && std::isfinite(cos)
                   && (cos >= kCos) && (me <= kMean) && (mx <= kMax);
    std::cout << "[ln2-wide] gates: finite + cosine ≥ " << kCos
              << "  mean|e| ≤ " << kMean << "  max|e| ≤ " << kMax << "\n"
              << "[ln2-wide] " << (pass ? "PASS" : "FAIL") << "\n" << std::defaultfloat;

    // ── Optional contrast: NARROW block on the SAME input should NaN/garbage. ──
    if (const char* v = std::getenv("OBELISK_LN2_NARROW_AB"); v && std::string(v) == "1") {
        std::cout << "\n[ln2-wide] CONTRAST — running NARROW bert_ln2_l2 on the same input ...\n";
        Tensor ct_in_n = encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
        modswitch_tensor_to_L(ctx, ct_in_n, kEntryL);
        try {
            Tensor ct_n = blocks::bert_ln2_l2::bert_ln_l2(ctx, bts, ct_in_n, gamma, beta,
                                                          kEps, /*fuse_affine=*/true);
            std::vector<double> he_n = decrypt_tensor(ctx, ct_n, kBatch, kSeq);
            const bool nfin = all_finite(he_n);
            const double ncos = cosine(ref, he_n);
            std::cout << "[ln2-wide] NARROW: finite=" << (nfin ? "YES" : "NO (NaN/inf)")
                      << "  cosine=" << std::scientific << std::setprecision(6) << ncos
                      << "  → " << (nfin && std::isfinite(ncos) && ncos >= kCos
                                    ? "(unexpectedly survived)"
                                    : "DIVERGES (wide block fixes this)") << "\n"
                      << std::defaultfloat;
        } catch (const std::exception& e) {
            std::cout << "[ln2-wide] NARROW threw (diverged): " << e.what()
                      << "  → wide block fixes this\n";
        }
    }

    return pass;
}

}  // namespace obelisk

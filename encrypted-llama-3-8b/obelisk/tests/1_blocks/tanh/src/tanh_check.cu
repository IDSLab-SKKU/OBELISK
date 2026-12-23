#include "tanh_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "tanh_block.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// Gate thresholds: PRIMARY only;
// the vs-std::tanh comparison is informational (poly fit quality is gated
// elsewhere, at the logit level).
constexpr double kCosThr_Primary    = 0.9999;
constexpr double kMaxErrThr_Primary = 5e-3;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;   // kBatch * kSeq = 32768 = default_preset sparse_slots
constexpr std::size_t kHidden = 1;     // block is hidden-axis agnostic; 1 ct is sufficient

constexpr const char* kWindowPath = "reference/data/rte/tanh_window.npy";
constexpr const char* kCoeffsPath = "reference/data/rte/tanh_coeffs.npy";

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0, nx = 0, ny = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        dot += x[i] * y[i];
        nx  += x[i] * x[i];
        ny  += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}

double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

// Horner evaluation of the monomial poly (coeffs low-to-high) in long double,
// so the "double-precision reference" isn't itself limited by catastrophic
// cancellation in the accumulation — this is the ground truth the HE path
// is graded against (PRIMARY gate).
double horner_eval(const std::vector<double>& coeffs, double t) {
    long double acc = static_cast<long double>(coeffs.back());
    for (std::size_t i = coeffs.size() - 1; i-- > 0; ) {
        acc = acc * static_cast<long double>(t) + static_cast<long double>(coeffs[i]);
    }
    return static_cast<double>(acc);
}

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) {
        throw std::runtime_error("modswitch_tensor_to_L: target_L > current");
    }
    if (target_L == start_L) return;
    const std::size_t target_chain_index =
        cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) {
        mod_switch_to_inplace(ctx.context(), ct, target_chain_index);
    }
}

}  // namespace

bool run_tanh_check() {
    namespace fs = std::filesystem;
    if (!fs::exists(kWindowPath) || !fs::exists(kCoeffsPath)) {
        std::cout << "[tanh] SKIP (fails closed) — missing calibration artifacts:\n"
                  << "         " << kWindowPath << "\n"
                  << "         " << kCoeffsPath << "\n"
                  << "       Generate with:\n"
                  << "         python3 reference/pytorch_refs/obelisk/calibrate_tanh_window.py --task rte\n";
        return false;
    }

    std::vector<double> window_v, coeffs;
    try {
        window_v = io::load_npy_f64_1d(kWindowPath);
        coeffs   = io::load_npy_f64_1d(kCoeffsPath);
    } catch (const std::exception& e) {
        std::cerr << "[tanh] FAIL — fixture load error: " << e.what() << "\n";
        return false;
    }
    if (window_v.size() != 1) {
        std::cerr << "[tanh] FAIL — " << kWindowPath << " shape must be (1,), got ("
                  << window_v.size() << ",)\n";
        return false;
    }
    if (coeffs.size() != 16 && coeffs.size() != 32) {
        std::cerr << "[tanh] FAIL — " << kCoeffsPath
                  << " length must be 16 or 32, got " << coeffs.size() << "\n";
        return false;
    }
    const double W_win = window_v[0];
    const std::size_t cost = blocks::tanh_level_cost(coeffs.size());
    const std::size_t target_L = cost + 2;   // one level of headroom above the minimum (cost+1)

    std::cout << "[tanh] W_win = " << W_win << ", coeffs.size() = " << coeffs.size()
              << " (level cost = " << cost << ")\n";

    // Deterministic t grid spanning [-1, 1], flat [batch, seq, hidden=1] order.
    const std::size_t n_slots = kBatch * kSeq;
    std::vector<double> t_flat(n_slots);
    for (std::size_t i = 0; i < n_slots; ++i) {
        t_flat[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n_slots - 1);
    }

    // Reference: same poly in double (long-double Horner) — PRIMARY gate.
    // Also std::tanh(W_win * t) — informational only.
    std::vector<double> ref_poly(n_slots), ref_tanh(n_slots);
    for (std::size_t i = 0; i < n_slots; ++i) {
        ref_poly[i] = horner_eval(coeffs, t_flat[i]);
        ref_tanh[i] = std::tanh(W_win * t_flat[i]);
    }

    std::cout << "[tanh] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    std::cout << "[tanh] encrypting t grid (" << n_slots << " slots, 1 ciphertext) ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_tensor(ctx, t_flat, kBatch, kSeq, kHidden);
    auto dt_enc = std::chrono::duration<double>(
                      std::chrono::system_clock::now() - t0).count();
    std::cout << "[tanh] encrypt elapsed: " << dt_enc
              << " s (fresh L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::cout << "[tanh] mod-switching to L=" << target_L
              << " (= tanh_level_cost+2, one level above the minimum) ...\n";
    try {
        modswitch_tensor_to_L(ctx, ct_X, target_L);
    } catch (const std::exception& e) {
        std::cerr << "[tanh] FAIL — mod-switch error: " << e.what() << "\n";
        return false;
    }
    const std::size_t input_L = ct_X[0].coeff_modulus_size();
    std::cout << "[tanh] input level L=" << input_L << "\n";

    std::cout << "[tanh] running tanh_block(...) ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor ct_Y;
    try {
        ct_Y = blocks::tanh_block(ctx, ct_X, coeffs);
    } catch (const std::exception& e) {
        std::cerr << "[tanh] FAIL — block threw: " << e.what() << "\n";
        return false;
    }
    auto dt_tanh = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    const std::size_t output_L = ct_Y[0].coeff_modulus_size();
    std::cout << "[tanh] tanh_block elapsed: " << dt_tanh
              << " s (output L=" << output_L << ")\n";

    if (ct_Y.size() != kHidden) {
        std::cerr << "[tanh] FAIL — output size " << ct_Y.size() << " != " << kHidden << "\n";
        return false;
    }

    const std::size_t expected_output_L = input_L - cost;
    bool level_ok = (output_L == expected_output_L);
    if (!level_ok) {
        std::cerr << "[tanh] FAIL — output level mismatch: got L=" << output_L
                  << ", expected L=" << expected_output_L
                  << " (input L=" << input_L << " - cost " << cost << ")\n";
    }

    auto Y = decrypt_tensor(ctx, ct_Y, kBatch, kSeq);
    if (Y.size() != ref_poly.size()) {
        std::cerr << "[tanh] FAIL — decrypt size mismatch (" << Y.size()
                  << " vs " << ref_poly.size() << ")\n";
        return false;
    }

    // PRIMARY: HE eval vs same poly in double precision.
    const double primary_cos     = cosine(ref_poly, Y);
    const double primary_max_err = max_abs_err(ref_poly, Y);
    const bool primary_pass = primary_cos >= kCosThr_Primary && primary_max_err <= kMaxErrThr_Primary;

    // INFORMATIONAL only: vs std::tanh(W_win * t) — not gated.
    const double tanh_cos     = cosine(ref_tanh, Y);
    const double tanh_max_err = max_abs_err(ref_tanh, Y);

    std::cout << "[tanh] informational vs std::tanh(W_win*t): max|e|=" << std::scientific
              << std::setprecision(4) << tanh_max_err << "  cos=" << std::fixed
              << std::setprecision(6) << tanh_cos
              << "  (expect max|e| ~0.8 — poly-fit quality gated at logit level, not here)\n";

    const bool ok = primary_pass && level_ok;
    std::cout << "[tanh] max|e|=" << std::scientific << std::setprecision(4) << primary_max_err
              << " (thr " << std::scientific << std::setprecision(1) << kMaxErrThr_Primary << ")"
              << "  cos=" << std::fixed << std::setprecision(6) << primary_cos
              << " (thr " << std::fixed << std::setprecision(6) << kCosThr_Primary << ")"
              << "  L_in=" << input_L << " L_out=" << output_L
              << "  → " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace obelisk

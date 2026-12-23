#include "gelu_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "gelu.cuh"
#include "gelu_coeffs.cuh"
#include "npy.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// ─── Accuracy gates ───────────────────────────────────────────────────
//
// THOR composite GELU on bert-base layer-0 Inter range ([-20.05, 13.57]):
// composite is essentially exact (max |err| < 0.01 in this range — see
// gen_thor_gelu_fixtures.py sanity check). HE noise after 11 levels of
// CKKS multiplications dominates, especially at low output level where
// the modulus chain is tight.
//
// Method A (mult_int_scalar) noise profile — relevant for current depth-11
// implementation:
//   The final `x · (comp + 0.5)` multiply uses `x = mult_int_scalar(s, 64)`
//   where s is the pre-scaled input. mult_int_scalar amplifies x's noise by
//   the integer factor (64×) — this is mathematically inherent (THOR has
//   the same trait at CCS'25). Output noise gets a `1 · 64·ε_input` term
//   that wasn't present in the prior depth-12 design.
//
// Empirical noise profile (Blackwell, default_preset, L_in=13):
//   cosine ≈ 0.99997 (HE noise + Method A amplification, still well above
//                     plaintext composite accuracy)
//   mean   ≈ 2e-5 (uniform across most slots)
//   max    scales with |Inter|_max and the 64× factor from mult_int_scalar.
//          Empirical: max |err| ≈ |Inter|_max · ~3.4e-2 (so ~0.46 at the
//          full Inter envelope [-20, 14]; ~0.1 in old depth-12 design).
//
//   The thresholds below are calibrated for the Method A profile. Final
//   validation comes from the 12-layer cascade test — per-block noise that
//   stays within these gates has historically been absorbed by downstream
//   ops without task accuracy loss.
//
//   Primary  (vs THOR composite plaintext on the same Inter — isolates
//             pure HE noise floor; cosine and mean catch any systematic
//             drift, max captures tail outliers proportional to input
//             magnitude)
constexpr double kCosThr_Primary    = 0.9999;     // was 0.99999 — Method A
constexpr double kMaxErrThr_Primary = 6e-1;       // was 3e-1 — covers ~|x|·3.4e-2 envelope
constexpr double kMeanErrThr_Primary = 5e-5;      // was 1e-4 — still conservative
//   Diagnostic (vs true erf-GELU — composite approximation residue + HE
//               noise on top). The 10-level deg-15 ∘ deg-28 composite has a
//               larger vs-exact residue than the old 11-level deg-31 (max|err|
//               ~2.6e-2 over the [-64,150] fit window vs ~7e-3), so its vs-exact
//               cosine floor on bert_base/layer0 is ~0.99990, not 0.99995. Relaxed
//               0.9999 → 0.9998 to reflect the 10-level accuracy budget — this
//               is the deliberate cost of saving 1 level (deg-15 p1). The PRIMARY
//               gate (HE correctness, 0.9999) stays strict, and the realistic
//               5-dataset ffn-gelu gate (cosine ≥ 0.999, max|e| ≤ 1) PASSES on
//               all datasets; cascade task accuracy is -0.15pp (within ≤1pp).
constexpr double kCosThr_Diag       = 0.9998;
constexpr double kMaxErrThr_Diag    = 6e-1;       // was 3e-1 — consistent with Primary
constexpr double kMeanErrThr_Diag   = 5e-3;

constexpr std::size_t kBatch     = 256;
constexpr std::size_t kSeq       = 128;
constexpr std::size_t kHiddenInt = 3072;   // FFN intermediate hidden (full layer 0)

// Default GPU-friendly subset of hidden ct's tested. The block is generic
// over the hidden axis (residual_add-style — same composite applied to
// every ct), so a slice of the 3072 ciphertexts validates the same
// correctness invariant. At L=14, 512 ct × 14 MiB ≈ 7 GB input + PS
// intermediates fits L40S comfortably; Blackwell handles the full 3072
// (~42 GB input + ~30 GB PS buffers ≈ 72 GB peak).
// Override with OBELISK_GELU_HIDDEN=N (capped to kHiddenInt).
constexpr std::size_t kHiddenSubsetDefault = 512;

// Target input level for the GELU step. With the new depth-11 GELU (THOR
// composite + mult_int_scalar x-recovery), the block needs L ≥ kGeluLevelCost+1
// = 12 to leave one prime after 11 rescales. We test at L=13 (one spare
// prime above minimum) to match the typical single_layer FC1-output level
// and verify the block tolerates the extra spare level.
// Override with OBELISK_GELU_L=N (must be ≥ 12).
constexpr std::size_t kTargetL = 13;

constexpr const char* kBertDir = "reference/data/bert_base/layer0";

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

double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) s += std::abs(x[i] - y[i]);
    return s / static_cast<double>(n);
}

double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

// Cross-check the .cuh coefficient arrays against the .npy that the
// reference generator wrote. Bit-identical equality is required: tiny
// drift means the test ground truth has diverged from the implementation.
bool check_coeffs_against_npy() {
    auto check_one = [](const char* path,
                        const double* cuh_arr,
                        std::size_t cuh_size,
                        const char* tag,
                        bool apply_0_5_factor) -> bool {
        std::vector<double> npy_coeffs;
        try {
            npy_coeffs = io::load_npy_f64_1d(path);
        } catch (const std::exception& e) {
            std::cerr << "[gelu] FAIL — cannot load " << path
                      << ": " << e.what() << "\n";
            return false;
        }
        if (npy_coeffs.size() != cuh_size) {
            std::cerr << "[gelu] FAIL — " << tag << " coeff count mismatch: "
                      << npy_coeffs.size() << " vs " << cuh_size << "\n";
            return false;
        }
        for (std::size_t i = 0; i < cuh_size; ++i) {
            // p2 .npy already has × 0.5 baked in via gen_thor_gelu_fixtures.py;
            // the .cuh array also has × 0.5 baked in (literal expressions).
            // So apply_0_5_factor is always false for our current generator
            // — kept for documentation in case generator behaviour changes.
            (void)apply_0_5_factor;
            if (npy_coeffs[i] != cuh_arr[i]) {
                std::cerr << "[gelu] FAIL — " << tag << " coeff[" << i
                          << "] mismatch: npy=" << std::setprecision(17)
                          << npy_coeffs[i] << " cuh=" << cuh_arr[i] << "\n";
                return false;
            }
        }
        std::cout << "[gelu] coeff cross-check " << tag << " vs "
                  << path << " — OK (" << cuh_size << " coeffs)\n";
        return true;
    };

    const std::string p1_path = std::string(kBertDir) + "/weights/thor_gelu_p1_coeffs.npy";
    const std::string p2_path = std::string(kBertDir) + "/weights/thor_gelu_p2_coeffs.npy";
    if (!check_one(p1_path.c_str(), blocks::kGeluP1Coeffs,
                   blocks::kGeluP1NumCoeffs, "p1", false)) return false;
    if (!check_one(p2_path.c_str(), blocks::kGeluP2Coeffs,
                   blocks::kGeluP2NumCoeffs, "p2", false)) return false;
    return true;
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

struct GateRow {
    const char* label;
    double cos;
    double mean_err;
    double max_err;
    double cos_thr;
    double mean_thr;
    double max_thr;
    bool   passed;
};

}  // namespace

bool run_gelu_check() {
    std::cout << "[gelu] coeff table self-check ...\n";
    if (!check_coeffs_against_npy()) return false;

    // Hidden subset: default 512 ct's; override via OBELISK_GELU_HIDDEN.
    std::size_t hidden_subset = kHiddenSubsetDefault;
    if (const char* env = std::getenv("OBELISK_GELU_HIDDEN")) {
        const long v = std::strtol(env, nullptr, 10);
        if (v > 0 && static_cast<std::size_t>(v) <= kHiddenInt) {
            hidden_subset = static_cast<std::size_t>(v);
        } else {
            std::cerr << "[gelu] WARN OBELISK_GELU_HIDDEN=" << env
                      << " out of range; using default "
                      << kHiddenSubsetDefault << "\n";
        }
    }

    // Target level override: OBELISK_GELU_L=N (must be ≥ kGeluLevelCost+1).
    std::size_t target_L = kTargetL;
    if (const char* env = std::getenv("OBELISK_GELU_L")) {
        const long v = std::strtol(env, nullptr, 10);
        if (v >= static_cast<long>(blocks::kGeluLevelCost + 1)) {
            target_L = static_cast<std::size_t>(v);
        } else {
            std::cerr << "[gelu] WARN OBELISK_GELU_L=" << env
                      << " too small (need ≥ " << blocks::kGeluLevelCost + 1
                      << "); using default " << kTargetL << "\n";
        }
    }

    // Reference uses raw Inter (no clip — THOR composite handles outliers).
    // GELU_thor_ref.npy is the plaintext composite output, the primary gate.
    // GELU_exact_ref.npy is true erf-GELU on raw Inter (no clip), the
    // diagnostic gate (NOT GELU_clipped_ref.npy — that file clipped Inter
    // first, which is the obsolete pre-THOR pipeline).
    const std::string in_path        = std::string(kBertDir) + "/results/Inter.npy";
    const std::string ref_thor_path  = std::string(kBertDir) + "/results/GELU_thor_ref.npy";
    const std::string ref_true_path  = std::string(kBertDir) + "/results/GELU_exact_ref.npy";

    std::cout << "[gelu] loading fixtures ...\n";
    std::size_t b = 0, s = 0, h = 0;
    std::vector<double> Inter_full, GELU_thor_full, GELU_true_full;
    try {
        Inter_full     = io::load_npy_f64_3d(in_path,       b, s, h);
        if (b != kBatch || s != kSeq || h != kHiddenInt) {
            throw std::runtime_error(in_path + ": unexpected shape");
        }
        GELU_thor_full = io::load_npy_f64_3d(ref_thor_path, b, s, h);
        GELU_true_full = io::load_npy_f64_3d(ref_true_path, b, s, h);
    } catch (const std::exception& e) {
        std::cerr << "[gelu] FAIL — fixture load error: " << e.what() << "\n";
        return false;
    }

    // Slice the first `hidden_subset` hidden dims for each [b, s, h] tensor.
    // Row-major: tensor[bi, si, hi] = flat[(bi*seq + si)*H_full + hi].
    auto slice_hidden = [&](const std::vector<double>& full) {
        std::vector<double> out;
        out.reserve(kBatch * kSeq * hidden_subset);
        for (std::size_t bi = 0; bi < kBatch; ++bi) {
            for (std::size_t si = 0; si < kSeq; ++si) {
                const std::size_t base = (bi * kSeq + si) * kHiddenInt;
                for (std::size_t hi = 0; hi < hidden_subset; ++hi) {
                    out.push_back(full[base + hi]);
                }
            }
        }
        return out;
    };
    std::vector<double> Inter         = slice_hidden(Inter_full);
    std::vector<double> GELU_thor_ref = slice_hidden(GELU_thor_full);
    std::vector<double> GELU_true_ref = slice_hidden(GELU_true_full);

    double inter_min = Inter[0], inter_max = Inter[0];
    for (double v : Inter) { inter_min = std::min(inter_min, v); inter_max = std::max(inter_max, v); }

    std::cout << "[gelu] hidden subset = " << hidden_subset
              << " of " << kHiddenInt
              << " (override with OBELISK_GELU_HIDDEN=N)\n";
    std::cout << "[gelu] Inter range  = [" << std::fixed << std::setprecision(2)
              << inter_min << ", " << inter_max << "]"
              << "  (THOR safe: ≥ -64; positives saturate via p1 contraction)\n";
    std::cout << "[gelu] target level L = " << target_L
              << "  (override with OBELISK_GELU_L=N)\n";
    std::cout << "[gelu] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    // GELU's new contract (depth 11): expects s = x/64 as input. The 1/64
    // scaling is normally folded into the upstream FFN1 weights at the
    // single_layer level. In this standalone block gate we apply the same
    // scaling at the plaintext level before encryption — zero HE cost,
    // same effect, keeps the GELU reference (computed on un-scaled x) valid.
    std::vector<double> Inter_scaled(Inter.size());
    for (std::size_t i = 0; i < Inter.size(); ++i) {
        Inter_scaled[i] = Inter[i] * blocks::kGeluInputScale;   // = Inter[i] / 64
    }

    std::cout << "[gelu] pre-scaling input by 1/64 (caller responsibility — "
              << "normally folded into FFN1 weights)\n";
    std::cout << "[gelu] encrypting pre-scaled Inter ("
              << hidden_subset << " ciphertexts) ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_tensor(ctx, Inter_scaled, kBatch, kSeq, hidden_subset);
    auto dt_enc = std::chrono::duration<double>(
                      std::chrono::system_clock::now() - t0).count();
    std::cout << "[gelu] encrypt elapsed: " << dt_enc
              << " s (fresh L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::cout << "[gelu] mod-switching to L=" << target_L << " ...\n";
    t0 = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, ct_X, target_L);
    auto dt_ms = std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count();
    std::cout << "[gelu] mod-switch elapsed: " << dt_ms
              << " s (now L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::cout << "[gelu] running gelu(...) — THOR composite, depth "
              << blocks::kGeluLevelCost << " ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor ct_Y;
    try {
        ct_Y = blocks::gelu(ctx, ct_X);
    } catch (const std::exception& e) {
        std::cerr << "[gelu] FAIL — block threw: " << e.what() << "\n";
        return false;
    }
    auto dt_gelu = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[gelu] gelu elapsed: " << dt_gelu
              << " s (output L=" << ct_Y[0].coeff_modulus_size() << ")\n";

    if (ct_Y.size() != hidden_subset) {
        std::cerr << "[gelu] FAIL — output size " << ct_Y.size()
                  << " != " << hidden_subset << "\n";
        return false;
    }

    auto Y = decrypt_tensor(ctx, ct_Y, kBatch, kSeq);
    if (Y.size() != GELU_thor_ref.size()) {
        std::cerr << "[gelu] FAIL — decrypt size mismatch ("
                  << Y.size() << " vs " << GELU_thor_ref.size() << ")\n";
        return false;
    }

    GateRow primary {
        "vs THOR composite ref",
        cosine(GELU_thor_ref, Y),
        mean_abs_err(GELU_thor_ref, Y),
        max_abs_err(GELU_thor_ref, Y),
        kCosThr_Primary, kMeanErrThr_Primary, kMaxErrThr_Primary,
        false,
    };
    primary.passed =
        primary.cos      >= primary.cos_thr  &&
        primary.mean_err <= primary.mean_thr &&
        primary.max_err  <= primary.max_thr;

    GateRow diag {
        "vs true erf-GELU",
        cosine(GELU_true_ref, Y),
        mean_abs_err(GELU_true_ref, Y),
        max_abs_err(GELU_true_ref, Y),
        kCosThr_Diag, kMeanErrThr_Diag, kMaxErrThr_Diag,
        false,
    };
    diag.passed =
        diag.cos      >= diag.cos_thr  &&
        diag.mean_err <= diag.mean_thr &&
        diag.max_err  <= diag.max_thr;

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(11) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[gelu] summary (L_in=" << target_L << ", gelu="
              << std::fixed << std::setprecision(3) << dt_gelu << " s)\n"
              << "  ┌────────────────────────┬─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │ gate                   │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├────────────────────────┼─────────────┼─────────────┼─────────────┼──────┤\n";
    for (const auto& g : {primary, diag}) {
        std::cout << "  │ " << std::left << std::setw(22) << g.label << std::right
                  << " │ " << sci(g.cos)
                  << " │ " << sci(g.mean_err)
                  << " │ " << sci(g.max_err)
                  << " │ " << (g.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └────────────────────────┴─────────────┴─────────────┴─────────────┴──────┘\n";

    const bool ok = primary.passed && diag.passed;
    std::cout << "[gelu] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace obelisk

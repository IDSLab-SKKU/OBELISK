// Stage gate: pipeline::residual_addition — 5-dataset chain validation.
//
// ResAttn = X + Y_O   (X = encoder-layer input embedding at L=15, Y_O =
// self_output projection output at L=1). The pipeline stage modswitches X
// down to Y_O's level and per-ct adds.
//
// Single-fixture (bert_base/layer0) is not exposed because the stage has no
// algorithmic state to debug standalone — it's a pure ct+ct add. The 5ds
// chain test exercises ct_io chaining (X.ctbin + Y_O.ctbin) and writes
// ResAttn.ctbin for the next stage (BTS + LayerNorm).

#include "residual_addition_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "npy.cuh"
#include "residual_addition.cuh"   // pipeline::residual_addition

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

constexpr double kCosineThreshold     = 0.9999;
constexpr double kMeanAbsErrThreshold = 5e-3;
constexpr double kMaxAbsErrThreshold  = 0.5;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

constexpr std::array<const char*, 5> kChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

std::string ra_ref_dir(const std::string& ds)  { return "reference/data/" + ds + "/layer0"; }
std::string ra_x_path(const std::string& ds)   { return "obelisk/client/data/" + ds + "/X.ctbin"; }
std::string ra_y_o_path(const std::string& ds) { return "obelisk/server/data/" + ds + "/5_self_output/Y_O.ctbin"; }
std::string ra_out_dir(const std::string& ds)  { return "obelisk/server/data/" + ds + "/6_residual_addition"; }

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0, nx = 0, ny = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        dot += x[i] * y[i];
        nx  += x[i] * x[i];
        ny  += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}
double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) s += std::abs(x[i] - y[i]);
    return s / static_cast<double>(x.size());
}
double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0;
    for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

struct RaDsResult {
    std::string ds;
    double cosine_val = 0;
    double mean_err   = 0;
    double max_err    = 0;
    double elapsed_load_X = 0;
    double elapsed_load_YO = 0;
    double elapsed_stage = 0;
    double elapsed_save = 0;
    std::size_t L_X_in = 0;
    std::size_t L_Y_O = 0;
    std::size_t L_out = 0;
    bool passed = false;
};

}  // namespace

bool run_residual_addition_check_5ds() {
    std::cout << "[residual_addition-5ds] chain validation across 5 datasets\n"
              << "[residual_addition-5ds] loads X.ctbin (L=15) + Y_O.ctbin (L=1) → pipeline::residual_addition\n";

    std::cout << "[residual_addition-5ds] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    const char* only = std::getenv("OBELISK_RESIDUAL_ADDITION_5DS_ONLY");
    std::vector<RaDsResult> results;

    for (const char* ds_c : kChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        RaDsResult r;
        r.ds = ds_c;

        // ── 1. Load reference ResAttn.npy ───────────────────────────────
        std::cout << "\n[residual_addition-5ds/" << r.ds << "] loading ResAttn.npy ref ...\n";
        std::vector<double> ResAttn_ref;
        try {
            std::size_t d0=0, d1=0, d2=0;
            ResAttn_ref = io::load_npy_f64_3d(ra_ref_dir(r.ds) + "/results/ResAttn.npy",
                                              d0, d1, d2);
            if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
                throw std::runtime_error("ResAttn.npy unexpected shape");
            }
        } catch (const std::exception& e) {
            std::cerr << "[residual_addition-5ds/" << r.ds << "] FAIL — ref: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // ── 2. Load X.ctbin (encoder-layer input — L=15) ────────────────
        std::cout << "[residual_addition-5ds/" << r.ds << "] loading X.ctbin (encoder input, L=15) ...\n";
        Tensor ct_X;
        auto t_x = std::chrono::system_clock::now();
        try {
            ct_X = io::load_tensor(ra_x_path(r.ds), ctx);
            if (ct_X.size() != kHidden) {
                throw std::runtime_error("X.ctbin size=" + std::to_string(ct_X.size()) +
                                         " != hidden=" + std::to_string(kHidden));
            }
        } catch (const std::exception& e) {
            std::cerr << "[residual_addition-5ds/" << r.ds << "] FAIL — X load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_X_in = ct_X[0].coeff_modulus_size();
        r.elapsed_load_X = std::chrono::duration<double>(
                               std::chrono::system_clock::now() - t_x).count();
        std::cout << "  X loaded (L=" << r.L_X_in << ") in " << r.elapsed_load_X << " s\n";

        // ── 3. Load Y_O.ctbin (self_output output — L=1) ────────────────
        std::cout << "[residual_addition-5ds/" << r.ds << "] loading Y_O.ctbin (self_output, L=1) ...\n";
        Tensor ct_Y_O;
        auto t_y = std::chrono::system_clock::now();
        try {
            ct_Y_O = io::load_tensor(ra_y_o_path(r.ds), ctx);
            if (ct_Y_O.size() != kHidden) {
                throw std::runtime_error("Y_O.ctbin size=" + std::to_string(ct_Y_O.size()) +
                                         " != hidden=" + std::to_string(kHidden));
            }
        } catch (const std::exception& e) {
            std::cerr << "[residual_addition-5ds/" << r.ds << "] FAIL — Y_O load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_Y_O = ct_Y_O[0].coeff_modulus_size();
        r.elapsed_load_YO = std::chrono::duration<double>(
                                std::chrono::system_clock::now() - t_y).count();
        std::cout << "  Y_O loaded (L=" << r.L_Y_O << ") in " << r.elapsed_load_YO << " s\n";

        // ── 4. Run pipeline::residual_addition (handles modswitch + add) ─
        std::cout << "  running pipeline::residual_addition ...\n";
        auto t_s = std::chrono::system_clock::now();
        Tensor ct_ResAttn;
        try {
            ct_ResAttn = pipeline::residual_addition(ctx, std::move(ct_X), ct_Y_O);
        } catch (const std::exception& e) {
            std::cerr << "[residual_addition-5ds/" << r.ds << "] FAIL — stage threw: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.elapsed_stage = std::chrono::duration<double>(
                              std::chrono::system_clock::now() - t_s).count();
        r.L_out = ct_ResAttn[0].coeff_modulus_size();
        std::cout << "  stage elapsed = " << r.elapsed_stage
                  << " s (out L=" << r.L_out << ")\n";
        ct_Y_O.clear(); ct_Y_O.shrink_to_fit();   // no longer needed

        // ── 5. Decrypt + compare ────────────────────────────────────────
        std::vector<double> ResAttn_he;
        try {
            ResAttn_he = decrypt_tensor(ctx, ct_ResAttn, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[residual_addition-5ds/" << r.ds << "] FAIL — decrypt: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        if (ResAttn_he.size() != ResAttn_ref.size()) {
            std::cerr << "[residual_addition-5ds/" << r.ds << "] FAIL — size mismatch\n";
            results.push_back(r);
            continue;
        }
        r.cosine_val = cosine(ResAttn_ref, ResAttn_he);
        r.mean_err   = mean_abs_err(ResAttn_ref, ResAttn_he);
        r.max_err    = max_abs_err(ResAttn_ref, ResAttn_he);
        r.passed = (r.cosine_val >= kCosineThreshold)
                && (r.mean_err   <= kMeanAbsErrThreshold)
                && (r.max_err    <= kMaxAbsErrThreshold);
        std::cout << "[residual_addition-5ds/" << r.ds << "] cosine=" << r.cosine_val
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|="  << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        // ── 6. Save ResAttn.ctbin (PASS only) ──────────────────────────
        if (r.passed) {
            try {
                std::filesystem::create_directories(ra_out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(ra_out_dir(r.ds) + "/ResAttn.ctbin", ct_ResAttn);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[residual_addition-5ds/" << r.ds << "] saved ResAttn.ctbin → "
                          << ra_out_dir(r.ds) << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[residual_addition-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }
        results.push_back(r);
    }

    // Summary.
    std::cout << "\n[residual_addition-5ds] summary\n"
              << "  ┌─────────┬─────────────┬──────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │  L_X→L_out  │ stage(s) │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼─────────────┼──────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    bool all_pass = true;
    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    for (const auto& r : results) {
        if (!r.passed) all_pass = false;
        std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                  << " │ "  << std::setw(2) << r.L_X_in
                  << "→"    << std::setw(2) << r.L_out
                  << "    │ " << std::setw(6) << std::setprecision(4) << r.elapsed_stage << "  │ "
                  << sci(r.cosine_val) << " │ "
                  << sci(r.mean_err)   << " │ "
                  << sci(r.max_err)    << " │ "
                  << (r.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └─────────┴─────────────┴──────────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[residual_addition-5ds] gates: cosine ≥ " << kCosineThreshold
              << "  mean|e| ≤ " << kMeanAbsErrThreshold
              << "  max|e| ≤ "  << kMaxAbsErrThreshold << "\n";
    std::cout << "[residual_addition-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

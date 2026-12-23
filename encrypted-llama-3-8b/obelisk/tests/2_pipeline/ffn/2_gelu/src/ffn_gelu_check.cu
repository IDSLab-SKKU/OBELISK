// 5-dataset chain validation for pipeline::ffn_gelu.
//
// Loads <ds>/9_ffn_intermediate/Y_inter.ctbin (L=13), runs bias_add(b_inter/64)
// + THOR composite GELU, compares against GELU_out.npy (= erf-GELU(Inter)),
// saves Y at L=3 to <ds>/10_ffn_gelu/GELU_out.ctbin.

#include "ffn_gelu_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "ffn_gelu.cuh"
#include "npy.cuh"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk {

namespace {

void print_gpu_mem(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double free_g  = free_b  / (1024.0 * 1024.0 * 1024.0);
    const double total_g = total_b / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [mem " << tag << "] used="
              << std::fixed << std::setprecision(2) << (total_g - free_g)
              << " GiB  free=" << free_g << " GiB / total=" << total_g
              << " GiB\n" << std::defaultfloat;
}

// Chain gates — GELU sits at the end of the FFN approximation path. The
// THOR composite has a built-in residual (~|Inter|·3.4e-2 on the outlier
// tail per the standalone gelu_check), so absolute errors scale with the
// input magnitude (Inter |max| ≈ 18 on GLUE datasets → max|e| up to ~0.6).
constexpr double kCosineThreshold     = 0.999;
constexpr double kMeanAbsErrThreshold = 0.1;
constexpr double kMaxAbsErrThreshold  = 1.0;

constexpr std::size_t kBatch    = 256;
constexpr std::size_t kSeq      = 128;
constexpr std::size_t kHidden   = 3072;   // post-FC1
constexpr std::size_t kTargetL  = 13;     // GELU input level

constexpr const char* kBertDir = "reference/data/bert_base/layer0";

constexpr std::array<const char*, 5> kChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

std::string ref_dir(const std::string& ds) { return "reference/data/" + ds + "/layer0"; }
std::string in_path(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/9_ffn_intermediate/Y_inter.ctbin";
}
std::string out_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/10_ffn_gelu";
}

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

std::vector<double> load_vector_1d(const std::string& path,
                                   std::size_t expected_len) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 1 || arr.shape[0] != expected_len) {
        throw std::runtime_error(path + ": expected shape [" +
                                 std::to_string(expected_len) + "]");
    }
    return std::move(arr.data);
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

struct DsResult {
    std::string ds;
    double cosine_val = 0;
    double mean_err   = 0;
    double max_err    = 0;
    double elapsed_load = 0;
    double elapsed_stage = 0;
    double elapsed_save  = 0;
    std::size_t L_in = 0;
    std::size_t L_out = 0;
    bool passed = false;
};

}  // namespace

bool run_ffn_gelu_check_5ds() {
    std::cout << "[ffn-gelu-5ds] chain validation across 5 datasets\n"
              << "[ffn-gelu-5ds] loads Y_inter.ctbin (L=" << kTargetL
              << ") + bert_base/layer0/weights/b_inter.npy → GELU_out.ctbin (L=3)\n";

    // ── Universal b_inter ─────────────────────────────────────────────────
    std::vector<double> b_inter;
    try {
        b_inter = load_vector_1d(std::string(kBertDir) + "/weights/b_inter.npy", kHidden);
    } catch (const std::exception& e) {
        std::cerr << "[ffn-gelu-5ds] FAIL — b_inter load: " << e.what() << "\n";
        return false;
    }

    std::cout << "[ffn-gelu-5ds] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");
    (void)ctx.relin_key();   // GELU's PS evaluation uses relin

    const char* only = std::getenv("OBELISK_FFN_GELU_5DS_ONLY");
    std::vector<DsResult> results;

    for (const char* ds_c : kChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        DsResult r;
        r.ds = ds_c;

        // ── 1. Load per-ds GELU_out reference ──────────────────────────
        std::cout << "\n[ffn-gelu-5ds/" << r.ds
                  << "] loading GELU_out.npy reference ...\n";
        std::vector<double> Y_ref;
        try {
            std::size_t d0=0, d1=0, d2=0;
            Y_ref = io::load_npy_f64_3d(ref_dir(r.ds) + "/results/GELU_out.npy",
                                        d0, d1, d2);
            if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
                throw std::runtime_error("GELU_out.npy unexpected shape");
            }
        } catch (const std::exception& e) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds << "] FAIL — ref: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // ── 2. Load Y_inter.ctbin ──────────────────────────────────────
        std::cout << "[ffn-gelu-5ds/" << r.ds
                  << "] loading Y_inter.ctbin (target L=" << kTargetL << ") ...\n";
        Tensor ct_in;
        auto t_l = std::chrono::system_clock::now();
        try {
            ct_in = io::load_tensor(in_path(r.ds), ctx);
            if (ct_in.size() != kHidden) {
                throw std::runtime_error("Y_inter.ctbin size=" +
                    std::to_string(ct_in.size()) +
                    " != hidden=" + std::to_string(kHidden));
            }
        } catch (const std::exception& e) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds << "] FAIL — load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_in = ct_in[0].coeff_modulus_size();
        r.elapsed_load = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_l).count();
        std::cout << "  loaded (L=" << r.L_in << ") in " << r.elapsed_load << " s\n";

        if (r.L_in > kTargetL) {
            modswitch_tensor_to_L(ctx, ct_in, kTargetL);
            std::cout << "  mod-switched to L=" << ct_in[0].coeff_modulus_size() << "\n";
        } else if (r.L_in < kTargetL) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds
                      << "] FAIL — Y_inter.ctbin L=" << r.L_in
                      << " < target L=" << kTargetL << "\n";
            results.push_back(r);
            continue;
        }
        print_gpu_mem("after-load");

        // ── 3. Run pipeline::ffn_gelu ──────────────────────────────────
        std::cout << "  running pipeline::ffn_gelu ...\n";
        auto t_s = std::chrono::system_clock::now();
        Tensor ct_out;
        try {
            ct_out = pipeline::ffn_gelu(ctx, std::move(ct_in), b_inter);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds << "] FAIL — stage threw: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.elapsed_stage = std::chrono::duration<double>(
                              std::chrono::system_clock::now() - t_s).count();
        r.L_out = ct_out[0].coeff_modulus_size();
        std::cout << "  stage elapsed = " << r.elapsed_stage
                  << " s (out L=" << r.L_out
                  << ", out size=" << ct_out.size() << ")\n";
        print_gpu_mem("after-stage");

        if (ct_out.size() != kHidden) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds
                      << "] FAIL — output size " << ct_out.size()
                      << " != " << kHidden << "\n";
            results.push_back(r);
            continue;
        }

        // ── 4. Decrypt + compare ───────────────────────────────────────
        std::vector<double> Y_he;
        try {
            Y_he = decrypt_tensor(ctx, ct_out, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds << "] FAIL — decrypt: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        if (Y_he.size() != Y_ref.size()) {
            std::cerr << "[ffn-gelu-5ds/" << r.ds
                      << "] FAIL — size mismatch\n";
            results.push_back(r);
            continue;
        }
        r.cosine_val = cosine(Y_ref, Y_he);
        r.mean_err   = mean_abs_err(Y_ref, Y_he);
        r.max_err    = max_abs_err(Y_ref, Y_he);
        r.passed = (r.cosine_val >= kCosineThreshold)
                && (r.mean_err   <= kMeanAbsErrThreshold)
                && (r.max_err    <= kMaxAbsErrThreshold);
        std::cout << "[ffn-gelu-5ds/" << r.ds
                  << "] cosine=" << r.cosine_val
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|="  << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        // ── 5. Save (PASS only) ────────────────────────────────────────
        if (r.passed) {
            try {
                std::filesystem::create_directories(out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(out_dir(r.ds) + "/GELU_out.ctbin", ct_out);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[ffn-gelu-5ds/" << r.ds
                          << "] saved GELU_out.ctbin → " << out_dir(r.ds)
                          << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[ffn-gelu-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }
        results.push_back(r);
        ct_out.clear();
        ct_out.shrink_to_fit();
    }

    // Summary
    std::cout << "\n[ffn-gelu-5ds] summary\n"
              << "  ┌─────────┬─────────────┬──────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │  L_in→L_out │ stage(s) │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼─────────────┼──────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    bool all_pass = !results.empty();
    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    for (const auto& r : results) {
        if (!r.passed) all_pass = false;
        std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                  << " │ "  << std::setw(2) << r.L_in
                  << "→"    << std::setw(2) << r.L_out
                  << "    │ " << std::setw(6) << std::setprecision(4) << r.elapsed_stage << "  │ "
                  << sci(r.cosine_val) << " │ "
                  << sci(r.mean_err)   << " │ "
                  << sci(r.max_err)    << " │ "
                  << (r.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └─────────┴─────────────┴──────────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[ffn-gelu-5ds] gates: cosine ≥ " << kCosineThreshold
              << "  mean|e| ≤ " << kMeanAbsErrThreshold
              << "  max|e| ≤ "  << kMaxAbsErrThreshold << "\n";
    std::cout << "[ffn-gelu-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

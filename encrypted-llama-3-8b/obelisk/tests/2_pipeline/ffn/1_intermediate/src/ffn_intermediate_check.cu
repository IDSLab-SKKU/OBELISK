#include "ffn_intermediate_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "ffn_intermediate.cuh"
#include "npy.cuh"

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

#include <cuda_runtime.h>

namespace obelisk {

namespace {

// Single-fixture (bert_base/layer0, fresh-encrypt LN1.npy) gates — matmul_ptct
// only, no cascade noise. Stays at the strict matmul_ptct budget.
constexpr double kCosineThreshold     = 0.99999;
constexpr double kMeanAbsErrThreshold = 5e-2;
constexpr double kMaxAbsErrThreshold  = 5e-2;

// 5-ds chain gates — looser to accommodate the LN1 mean|e|~1e-2 noise that
// gets amplified by √H_in≈28× through the 768→3072 accumulator. cosine
// stays tight (cascade fidelity check); max|e| relaxed to 0.5 (≈ 3% of
// post-matmul magnitude |max|≈17).
constexpr double kChainCosineThreshold     = 0.9999;
constexpr double kChainMeanAbsErrThreshold = 5e-2;
constexpr double kChainMaxAbsErrThreshold  = 0.5;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidIn  = 768;
constexpr std::size_t kHidOut = 3072;

// FFN intermediate entry level: LN1_out lands at L≈10 after
// ln1. self_output_projection uses L=15 because its peak memory
// is comfortable there, but ffn_intermediate has 4× more output ct's so
// L=15 OOMs on L40S (~60 GB peak). L=10 is both deployment-realistic and
// memory-safe (~40 GB peak).
constexpr std::size_t kTargetL = 10;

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

std::vector<double> load_weight_2d(const std::string& path,
                                   std::size_t d0_expected,
                                   std::size_t d1_expected) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 2) {
        throw std::runtime_error(path + ": expected 2-D weight, got rank " +
                                 std::to_string(arr.shape.size()));
    }
    if (arr.shape[0] != d0_expected || arr.shape[1] != d1_expected) {
        throw std::runtime_error(path + ": expected shape [" +
                                 std::to_string(d0_expected) + ", " +
                                 std::to_string(d1_expected) + "], got [" +
                                 std::to_string(arr.shape[0]) + ", " +
                                 std::to_string(arr.shape[1]) + "]");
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

}  // namespace

bool run_ffn_intermediate_check() {
    std::cout << "[ffn_intermediate] loading fixtures from "
              << kBertDir << " ...\n";

    std::vector<double> LN1_out;
    std::vector<double> W_inter;
    std::vector<double> Y_inter_ref;
    try {
        std::size_t d0 = 0, d1 = 0, d2 = 0;
        LN1_out = io::load_npy_f64_3d(std::string(kBertDir) + "/results/LN1_out.npy",
                                       d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kHidIn) {
            throw std::runtime_error("LN1_out.npy unexpected shape");
        }
        W_inter = load_weight_2d(std::string(kBertDir) + "/weights/W_inter.npy",
                                 kHidIn, kHidOut);
        Y_inter_ref = io::load_npy_f64_3d(std::string(kBertDir) + "/results/Y_inter.npy",
                                           d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kHidOut) {
            throw std::runtime_error("Y_inter.npy unexpected shape");
        }
    } catch (const std::exception& e) {
        std::cerr << "[ffn_intermediate] FAIL — fixture: " << e.what() << "\n";
        return false;
    }

    std::cout << "[ffn_intermediate] target level L = " << kTargetL
              << " (FFN intermediate entry)\n"
              << "[ffn_intermediate] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    std::cout << "[ffn_intermediate] encrypting LN1_out ("
              << kHidIn << " ct) ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_tensor(ctx, LN1_out, kBatch, kSeq, kHidIn);
    auto dt_enc = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[ffn_intermediate] encrypt elapsed: " << dt_enc
              << " s (fresh L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::cout << "[ffn_intermediate] mod-switching to L=" << kTargetL
              << " ...\n";
    t0 = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, ct_X, kTargetL);
    auto dt_ms = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[ffn_intermediate] mod-switch elapsed: " << dt_ms
              << " s (now L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::cout << "[ffn_intermediate] running pipeline::ffn_intermediate ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor ct_Y;
    try {
        ct_Y = pipeline::ffn_intermediate(ctx, ct_X, W_inter, kHidOut);
    } catch (const std::exception& e) {
        std::cerr << "[ffn_intermediate] FAIL — call threw: "
                  << e.what() << "\n";
        return false;
    }
    auto dt_call = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[ffn_intermediate] elapsed: " << dt_call
              << " s (out L=" << ct_Y[0].coeff_modulus_size()
              << ", out size=" << ct_Y.size() << ")\n";

    if (ct_Y.size() != kHidOut) {
        std::cerr << "[ffn_intermediate] FAIL — output size " << ct_Y.size()
                  << " != expected " << kHidOut << "\n";
        return false;
    }

    std::vector<double> Y_inter;
    try {
        Y_inter = decrypt_tensor(ctx, ct_Y, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[ffn_intermediate] FAIL — decrypt threw: "
                  << e.what() << "\n";
        return false;
    }
    if (Y_inter.size() != Y_inter_ref.size()) {
        std::cerr << "[ffn_intermediate] FAIL — decrypt size "
                  << Y_inter.size() << " vs ref " << Y_inter_ref.size() << "\n";
        return false;
    }

    const double cos      = cosine(Y_inter_ref, Y_inter);
    const double mean_err = mean_abs_err(Y_inter_ref, Y_inter);
    const double max_err  = max_abs_err(Y_inter_ref, Y_inter);
    const bool   passed   = (cos      >= kCosineThreshold)
                         && (mean_err <= kMeanAbsErrThreshold)
                         && (max_err  <= kMaxAbsErrThreshold);

    std::cout << "[ffn_intermediate] cosine="  << cos
              << "  mean|e|=" << mean_err
              << "  max|e|="  << max_err
              << "  " << (passed ? "PASS" : "FAIL") << "\n";

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(11) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[ffn_intermediate] summary (L=" << kTargetL
              << ", elapsed = " << dt_call << " s)\n"
              << "  ┌─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────────┼─────────────┼─────────────┼──────┤\n"
              << "  │ " << sci(cos)      << " │ "
                        << sci(mean_err) << " │ "
                        << sci(max_err)  << " │ "
                        << (passed ? "PASS" : "FAIL") << " │\n"
              << "  └─────────────┴─────────────┴─────────────┴──────┘\n";
    std::cout << "[ffn_intermediate] " << (passed ? "PASS" : "FAIL") << "\n";
    return passed;
}

// ────────────────────────────────────────────────────────────────────────
// 5-dataset chain driver
// ────────────────────────────────────────────────────────────────────────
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

constexpr std::array<const char*, 5> kChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};
constexpr std::size_t kChainTargetL = 14;   // attention LN1 lands at L=14

std::string chain_ref_dir(const std::string& ds) { return "reference/data/" + ds + "/layer0"; }
std::string chain_in_path(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/8_layernorm1/LN1.ctbin";
}
std::string chain_out_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/9_ffn_intermediate";
}

struct InterDsResult {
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

bool run_ffn_intermediate_check_5ds() {
    std::cout << "[ffn-intermediate-5ds] chain validation across 5 datasets\n"
              << "[ffn-intermediate-5ds] loads LN1.ctbin (L=" << kChainTargetL
              << ") + bert_base/layer0/weights/W_inter.npy (universal) → Y_inter.ctbin (L="
              << (kChainTargetL - 1) << ")\n";

    // ── Universal W_inter (pre-folded by 1/64 for THOR GELU input scale) ─
    // The downstream GELU block expects s = Inter/64 as input (THOR
    // composite GELU contract). Folding 1/64 into W_inter at the matmul
    // step keeps the level cost at exactly 1 (Pt-ct MatMul 14→13) per the
    // design table. The saved Y_inter.ctbin therefore represents
    // (LN1·W_inter)/64 = (Inter − b_inter)/64. The reference Y_ref is
    // also pre-scaled by 1/64 below for the gate to compare apples to apples.
    constexpr double kThorGeluFold = 1.0 / 64.0;
    std::vector<double> W_inter;
    try {
        W_inter = load_weight_2d(std::string(kBertDir) + "/weights/W_inter.npy",
                                 kHidIn, kHidOut);
        for (auto& v : W_inter) v *= kThorGeluFold;
    } catch (const std::exception& e) {
        std::cerr << "[ffn-intermediate-5ds] FAIL — W_inter load: "
                  << e.what() << "\n";
        return false;
    }

    std::cout << "[ffn-intermediate-5ds] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    const char* only = std::getenv("OBELISK_FFN_INTERMEDIATE_5DS_ONLY");
    std::vector<InterDsResult> results;

    for (const char* ds_c : kChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        InterDsResult r;
        r.ds = ds_c;

        // ── 1. Load per-ds Y_inter reference ────────────────────────────
        // Pre-scale by 1/64 to match the THOR-folded W_inter so the gate
        // compares HE output (= LN1·W_inter/64) against an equivalently
        // scaled plaintext reference.
        std::cout << "\n[ffn-intermediate-5ds/" << r.ds
                  << "] loading Y_inter.npy reference ...\n";
        std::vector<double> Y_ref;
        try {
            std::size_t d0=0, d1=0, d2=0;
            Y_ref = io::load_npy_f64_3d(chain_ref_dir(r.ds) + "/results/Y_inter.npy",
                                        d0, d1, d2);
            if (d0 != kBatch || d1 != kSeq || d2 != kHidOut) {
                throw std::runtime_error("Y_inter.npy unexpected shape");
            }
            for (auto& v : Y_ref) v *= kThorGeluFold;
        } catch (const std::exception& e) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds << "] FAIL — ref: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // ── 2. Load LN1.ctbin ──────────────────────────────────────────
        std::cout << "[ffn-intermediate-5ds/" << r.ds
                  << "] loading LN1.ctbin (target L=" << kChainTargetL << ") ...\n";
        Tensor ct_in;
        auto t_l = std::chrono::system_clock::now();
        try {
            ct_in = io::load_tensor(chain_in_path(r.ds), ctx);
            if (ct_in.size() != kHidIn) {
                throw std::runtime_error("LN1.ctbin size=" +
                    std::to_string(ct_in.size()) +
                    " != hidden=" + std::to_string(kHidIn));
            }
        } catch (const std::exception& e) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds << "] FAIL — load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_in = ct_in[0].coeff_modulus_size();
        r.elapsed_load = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_l).count();
        std::cout << "  loaded (L=" << r.L_in << ") in " << r.elapsed_load << " s\n";

        // Mod-switch down to target L if needed (attention may have left
        // some headroom; matmul_ptct expects all ct at the same L).
        if (r.L_in > kChainTargetL) {
            modswitch_tensor_to_L(ctx, ct_in, kChainTargetL);
            std::cout << "  mod-switched to L=" << ct_in[0].coeff_modulus_size() << "\n";
        } else if (r.L_in < kChainTargetL) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds
                      << "] FAIL — LN1.ctbin L=" << r.L_in
                      << " < target L=" << kChainTargetL << "\n";
            results.push_back(r);
            continue;
        }
        print_gpu_mem("after-load");

        // ── 3. Run pipeline::ffn_intermediate ──────────────────────────
        std::cout << "  running pipeline::ffn_intermediate ...\n";
        auto t_s = std::chrono::system_clock::now();
        Tensor ct_out;
        try {
            ct_out = pipeline::ffn_intermediate(ctx, ct_in, W_inter, kHidOut);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds << "] FAIL — stage threw: "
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

        if (ct_out.size() != kHidOut) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds
                      << "] FAIL — output size " << ct_out.size()
                      << " != " << kHidOut << "\n";
            results.push_back(r);
            continue;
        }

        // Free input ct now that the stage is done (matmul_ptct held both
        // input + output in memory; once we have the output we can drop
        // input to relieve peak before decrypt).
        ct_in.clear();
        ct_in.shrink_to_fit();

        // ── 4. Decrypt + compare ───────────────────────────────────────
        std::vector<double> Y_he;
        try {
            Y_he = decrypt_tensor(ctx, ct_out, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds << "] FAIL — decrypt: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        if (Y_he.size() != Y_ref.size()) {
            std::cerr << "[ffn-intermediate-5ds/" << r.ds
                      << "] FAIL — size mismatch\n";
            results.push_back(r);
            continue;
        }
        r.cosine_val = cosine(Y_ref, Y_he);
        r.mean_err   = mean_abs_err(Y_ref, Y_he);
        r.max_err    = max_abs_err(Y_ref, Y_he);
        r.passed = (r.cosine_val >= kChainCosineThreshold)
                && (r.mean_err   <= kChainMeanAbsErrThreshold)
                && (r.max_err    <= kChainMaxAbsErrThreshold);
        std::cout << "[ffn-intermediate-5ds/" << r.ds
                  << "] cosine=" << r.cosine_val
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|="  << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        // ── 5. Save (PASS only) ────────────────────────────────────────
        if (r.passed) {
            try {
                std::filesystem::create_directories(chain_out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(chain_out_dir(r.ds) + "/Y_inter.ctbin", ct_out);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[ffn-intermediate-5ds/" << r.ds
                          << "] saved Y_inter.ctbin → " << chain_out_dir(r.ds)
                          << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[ffn-intermediate-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }
        results.push_back(r);
        ct_out.clear();
        ct_out.shrink_to_fit();
    }

    // ── Summary ────────────────────────────────────────────────────────────
    std::cout << "\n[ffn-intermediate-5ds] summary\n"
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
    std::cout << "[ffn-intermediate-5ds] gates: cosine ≥ " << kChainCosineThreshold
              << "  mean|e| ≤ " << kChainMeanAbsErrThreshold
              << "  max|e| ≤ "  << kChainMaxAbsErrThreshold << "\n";
    std::cout << "[ffn-intermediate-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

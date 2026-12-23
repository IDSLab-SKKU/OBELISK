#include "ffn_final_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "ffn_final.cuh"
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

// Thresholds. cosine and mean|err| inherit the matmul_ptct family scaling.
// max|err| is loosened: Y_outer's range is [-47, 15] (vs Y_O's ~1), and FC2
// accumulates 3072 multiplications (vs 768 for self_output) — tail outliers
// scale with both magnitude and fan-in. 1.0 abs ≈ 2% of |Y_outer|_max, which
// is well inside numerical noise for FC2 at L=6.
constexpr double kCosineThreshold     = 0.99999;
constexpr double kMeanAbsErrThreshold = 5e-2;
constexpr double kMaxAbsErrThreshold  = 1.0;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;
constexpr std::size_t kInter  = 3072;

// Standalone entry level. In the production chain FC1 (L=14→13) → 10-level
// composite GELU (L=13→3) → FC2 enters at L=3. The standalone gate uses L=6
// here — a spare-headroom level that keeps the 3072 input ct's within the
// L40S 48 GB GPU budget (per-ct memory scales with L; L=15 would OOM) while
// still exercising the matmul; the 5-dataset chain gate uses the real L=3
// entry (kChainTargetL).
constexpr std::size_t kTargetL = 6;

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

}  // namespace

bool run_ffn_final_check() {
    std::cout << "[ffn_final] loading fixtures from " << kBertDir << " ...\n";

    std::vector<double> GELU_clipped;
    std::vector<double> W_outer;
    std::vector<double> Y_outer_ref;
    try {
        std::size_t d0 = 0, d1 = 0, d2 = 0;
        GELU_clipped = io::load_npy_f64_3d(
            std::string(kBertDir) + "/results/GELU_clipped_ref.npy", d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kInter) {
            throw std::runtime_error("GELU_clipped_ref.npy unexpected shape");
        }
        W_outer = load_weight_2d(std::string(kBertDir) + "/weights/W_outer.npy",
                                  kInter, kHidden);
        Y_outer_ref = io::load_npy_f64_3d(
            std::string(kBertDir) + "/results/Y_outer.npy", d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
            throw std::runtime_error("Y_outer.npy unexpected shape");
        }
    } catch (const std::exception& e) {
        std::cerr << "[ffn_final] FAIL — fixture: " << e.what() << "\n";
        return false;
    }

    std::cout << "[ffn_final] target level L = " << kTargetL
              << " (FFN FC2 standalone entry; full pipeline would arrive lower)\n"
              << "[ffn_final] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    // Per-ct encrypt + immediate mod-switch. 3072 fresh-level ciphertexts
    // (~31 MB each at L=30) would exhaust the 48 GB GPU; we drop each ct
    // to kTargetL before the next is allocated, capping peak memory to
    // (kInter × ~10 MB) + 1 fresh ct.
    std::cout << "[ffn_final] encrypting + mod-switching " << kInter
              << " ct (per-ct, target L=" << kTargetL << ") ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_in(kInter);
    std::vector<double> column(kBatch * kSeq);
    const std::size_t slot_count = kBatch * kSeq;
    std::size_t target_chain_index = 0;  // resolved after first encrypt
    try {
        for (std::size_t h = 0; h < kInter; ++h) {
            // Gather column h with the same interleaved batching used by
            // codec::encrypt_tensor (slot = seq * batch + b).
            for (std::size_t b = 0; b < kBatch; ++b) {
                const std::size_t row_off = b * kSeq * kInter;
                for (std::size_t s = 0; s < kSeq; ++s) {
                    column[s * kBatch + b] =
                        GELU_clipped[row_off + s * kInter + h];
                }
            }
            PhantomPlaintext pt;
            ctx.encoder().encode(ctx.context(), column, ctx.params().scale, pt);
            ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct_in[h]);
            if (h == 0) {
                const std::size_t fresh_L = ct_in[0].coeff_modulus_size();
                if (kTargetL > fresh_L) {
                    throw std::runtime_error("kTargetL > fresh L");
                }
                target_chain_index =
                    ct_in[0].chain_index() + (fresh_L - kTargetL);
            }
            if (ct_in[h].coeff_modulus_size() != kTargetL) {
                mod_switch_to_inplace(ctx.context(), ct_in[h],
                                       target_chain_index);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[ffn_final] FAIL — per-ct encrypt threw: "
                  << e.what() << "\n";
        return false;
    }
    auto dt_enc = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[ffn_final] encrypt+modswitch elapsed: " << dt_enc
              << " s (L=" << ct_in[0].coeff_modulus_size() << ")\n";

    std::cout << "[ffn_final] running pipeline::ffn_final ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor ct_Y_outer;
    try {
        ct_Y_outer = pipeline::ffn_final(ctx, ct_in, W_outer, kHidden);
    } catch (const std::exception& e) {
        std::cerr << "[ffn_final] FAIL — call threw: " << e.what() << "\n";
        return false;
    }
    auto dt_call = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[ffn_final] elapsed: " << dt_call
              << " s (out L=" << ct_Y_outer[0].coeff_modulus_size() << ")\n";

    std::vector<double> Y_outer;
    try {
        Y_outer = decrypt_tensor(ctx, ct_Y_outer, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[ffn_final] FAIL — decrypt threw: " << e.what() << "\n";
        return false;
    }
    if (Y_outer.size() != Y_outer_ref.size()) {
        std::cerr << "[ffn_final] FAIL — decrypt size "
                  << Y_outer.size() << " vs ref " << Y_outer_ref.size() << "\n";
        return false;
    }

    const double cos      = cosine(Y_outer_ref, Y_outer);
    const double mean_err = mean_abs_err(Y_outer_ref, Y_outer);
    const double max_err  = max_abs_err(Y_outer_ref, Y_outer);
    const bool   passed   = (cos      >= kCosineThreshold)
                         && (mean_err <= kMeanAbsErrThreshold)
                         && (max_err  <= kMaxAbsErrThreshold);

    std::cout << "[ffn_final] cosine="   << cos
              << "  mean|e|=" << mean_err
              << "  max|e|="  << max_err
              << "  " << (passed ? "PASS" : "FAIL") << "\n";

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(11) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[ffn_final] summary (L=" << kTargetL
              << ", elapsed = " << dt_call << " s)\n"
              << "  ┌─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────────┼─────────────┼─────────────┼──────┤\n"
              << "  │ " << sci(cos)      << " │ "
                        << sci(mean_err) << " │ "
                        << sci(max_err)  << " │ "
                        << (passed ? "PASS" : "FAIL") << " │\n"
              << "  └─────────────┴─────────────┴─────────────┴──────┘\n";
    std::cout << "[ffn_final] " << (passed ? "PASS" : "FAIL") << "\n";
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

// Chain gates — Y_outer = GELU·W_outer accumulates the GELU residual (max|e|
// ~0.6 per slot) over the 3072-fan-in matmul: noise grows as ~√3072 ≈ 55×
// on the max-element tail. Empirical chain max|e| settles around 1.5 — pad
// the gate to 2.0 with cosine ≥ 0.999.
constexpr double kChainCosineThreshold     = 0.999;
constexpr double kChainMeanAbsErrThreshold = 0.1;
constexpr double kChainMaxAbsErrThreshold  = 2.0;

constexpr std::array<const char*, 5> kChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};
constexpr std::size_t kChainTargetL = 3;       // GELU output

std::string chain_ref_dir(const std::string& ds) { return "reference/data/" + ds + "/layer0"; }
std::string chain_in_path(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/10_ffn_gelu/GELU_out.ctbin";
}
std::string chain_out_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/11_ffn_final";
}

struct OutDsResult {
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

bool run_ffn_final_check_5ds() {
    std::cout << "[ffn-output-5ds] chain validation across 5 datasets\n"
              << "[ffn-output-5ds] loads GELU_out.ctbin (L=" << kChainTargetL
              << ") + bert_base/layer0/weights/W_outer.npy (universal) → Y_outer.ctbin (L="
              << (kChainTargetL - 1) << ")\n";

    std::vector<double> W_outer;
    try {
        W_outer = load_weight_2d(std::string(kBertDir) + "/weights/W_outer.npy",
                                 kInter, kHidden);
    } catch (const std::exception& e) {
        std::cerr << "[ffn-output-5ds] FAIL — W_outer load: "
                  << e.what() << "\n";
        return false;
    }

    std::cout << "[ffn-output-5ds] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    const char* only = std::getenv("OBELISK_FFN_OUTPUT_5DS_ONLY");
    std::vector<OutDsResult> results;

    for (const char* ds_c : kChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        OutDsResult r;
        r.ds = ds_c;

        // ── 1. Load per-ds Y_outer reference ───────────────────────────
        std::cout << "\n[ffn-output-5ds/" << r.ds
                  << "] loading Y_outer.npy reference ...\n";
        std::vector<double> Y_ref;
        try {
            std::size_t d0=0, d1=0, d2=0;
            Y_ref = io::load_npy_f64_3d(chain_ref_dir(r.ds) + "/results/Y_outer.npy",
                                        d0, d1, d2);
            if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
                throw std::runtime_error("Y_outer.npy unexpected shape");
            }
        } catch (const std::exception& e) {
            std::cerr << "[ffn-output-5ds/" << r.ds << "] FAIL — ref: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // ── 2. Load GELU_out.ctbin ─────────────────────────────────────
        std::cout << "[ffn-output-5ds/" << r.ds
                  << "] loading GELU_out.ctbin (target L=" << kChainTargetL << ") ...\n";
        Tensor ct_in;
        auto t_l = std::chrono::system_clock::now();
        try {
            ct_in = io::load_tensor(chain_in_path(r.ds), ctx);
            if (ct_in.size() != kInter) {
                throw std::runtime_error("GELU_out.ctbin size=" +
                    std::to_string(ct_in.size()) +
                    " != H_in=" + std::to_string(kInter));
            }
        } catch (const std::exception& e) {
            std::cerr << "[ffn-output-5ds/" << r.ds << "] FAIL — load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_in = ct_in[0].coeff_modulus_size();
        r.elapsed_load = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_l).count();
        std::cout << "  loaded (L=" << r.L_in << ") in " << r.elapsed_load << " s\n";

        if (r.L_in > kChainTargetL) {
            modswitch_tensor_to_L(ctx, ct_in, kChainTargetL);
            std::cout << "  mod-switched to L=" << ct_in[0].coeff_modulus_size() << "\n";
        } else if (r.L_in < kChainTargetL) {
            std::cerr << "[ffn-output-5ds/" << r.ds
                      << "] FAIL — GELU_out.ctbin L=" << r.L_in
                      << " < target L=" << kChainTargetL << "\n";
            results.push_back(r);
            continue;
        }
        print_gpu_mem("after-load");

        // ── 3. Run pipeline::ffn_final ────────────────────────────────
        std::cout << "  running pipeline::ffn_final ...\n";
        auto t_s = std::chrono::system_clock::now();
        Tensor ct_out;
        try {
            ct_out = pipeline::ffn_final(ctx, ct_in, W_outer, kHidden);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-output-5ds/" << r.ds << "] FAIL — stage threw: "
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
            std::cerr << "[ffn-output-5ds/" << r.ds
                      << "] FAIL — output size " << ct_out.size()
                      << " != " << kHidden << "\n";
            results.push_back(r);
            continue;
        }

        // Drop input ct to free GPU memory before decrypt.
        ct_in.clear();
        ct_in.shrink_to_fit();

        // ── 4. Decrypt + compare ───────────────────────────────────────
        std::vector<double> Y_he;
        try {
            Y_he = decrypt_tensor(ctx, ct_out, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-output-5ds/" << r.ds << "] FAIL — decrypt: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        if (Y_he.size() != Y_ref.size()) {
            std::cerr << "[ffn-output-5ds/" << r.ds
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
        std::cout << "[ffn-output-5ds/" << r.ds
                  << "] cosine=" << r.cosine_val
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|="  << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        // ── 5. Save (PASS only) ────────────────────────────────────────
        if (r.passed) {
            try {
                std::filesystem::create_directories(chain_out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(chain_out_dir(r.ds) + "/Y_outer.ctbin", ct_out);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[ffn-output-5ds/" << r.ds
                          << "] saved Y_outer.ctbin → " << chain_out_dir(r.ds)
                          << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[ffn-output-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }
        results.push_back(r);
        ct_out.clear();
        ct_out.shrink_to_fit();
    }

    // Summary
    std::cout << "\n[ffn-output-5ds] summary\n"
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
    std::cout << "[ffn-output-5ds] gates: cosine ≥ " << kChainCosineThreshold
              << "  mean|e| ≤ " << kChainMeanAbsErrThreshold
              << "  max|e| ≤ "  << kChainMaxAbsErrThreshold << "\n";
    std::cout << "[ffn-output-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

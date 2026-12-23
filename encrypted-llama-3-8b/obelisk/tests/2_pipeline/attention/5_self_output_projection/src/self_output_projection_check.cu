#include "self_output_projection_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"            // 5ds chain: load AttnOut.ctbin, save Y_O.ctbin
#include "npy.cuh"
#include "self_output_projection.cuh"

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

// As in the matmul_ptct check — self_output_projection is just a single
// matmul_ptct call wrapped, same accuracy budget applies.
constexpr double kCosineThreshold     = 0.99999;
constexpr double kMeanAbsErrThreshold = 1e-3;
constexpr double kMaxAbsErrThreshold  = 5e-2;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

// SelfOutput pipeline entry level: post-BTS, after ModSwitch 16→15.
// For this standalone gate we just fresh-encrypt and modswitch directly there.
constexpr std::size_t kTargetL = 15;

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

bool run_self_output_projection_check() {
    std::cout << "[self_output_projection] loading fixtures from "
              << kBertDir << " ...\n";

    std::vector<double> AttnOut;
    std::vector<double> W_O;
    std::vector<double> b_O;
    std::vector<double> Y_O_ref;
    try {
        std::size_t d0 = 0, d1 = 0, d2 = 0;
        AttnOut = io::load_npy_f64_3d(std::string(kBertDir) + "/results/AttnOut.npy",
                                       d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
            throw std::runtime_error("AttnOut.npy unexpected shape");
        }
        W_O = load_weight_2d(std::string(kBertDir) + "/weights/W_O.npy",
                             kHidden, kHidden);
        auto b_arr = io::load_npy_f64(std::string(kBertDir) + "/weights/b_O.npy");
        if (b_arr.shape.size() != 1 || b_arr.shape[0] != kHidden) {
            throw std::runtime_error("b_O.npy expected shape [768]");
        }
        b_O = std::move(b_arr.data);
        Y_O_ref = io::load_npy_f64_3d(std::string(kBertDir) + "/results/Y_O.npy",
                                       d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
            throw std::runtime_error("Y_O.npy unexpected shape");
        }
        // bert_base/layer0/results/Y_O.npy was generated as AttnOut @ W_O (no bias) by an
        // older pipeline before bias was folded into the stage. Add b_O on
        // the fly so the reference matches the new stage semantics.
        for (std::size_t b = 0; b < kBatch; ++b) {
            for (std::size_t s = 0; s < kSeq; ++s) {
                for (std::size_t h = 0; h < kHidden; ++h) {
                    Y_O_ref[(b * kSeq + s) * kHidden + h] += b_O[h];
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[self_output_projection] FAIL — fixture: " << e.what() << "\n";
        return false;
    }

    std::cout << "[self_output_projection] target level L = " << kTargetL
              << " (SelfOutput entry)\n"
              << "[self_output_projection] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    std::cout << "[self_output_projection] encrypting AttnOut ("
              << kHidden << " ct) ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_AttnOut = encrypt_tensor(ctx, AttnOut, kBatch, kSeq, kHidden);
    auto dt_enc = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[self_output_projection] encrypt elapsed: " << dt_enc
              << " s (fresh L=" << ct_AttnOut[0].coeff_modulus_size() << ")\n";

    std::cout << "[self_output_projection] mod-switching to L=" << kTargetL
              << " ...\n";
    t0 = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, ct_AttnOut, kTargetL);
    auto dt_ms = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[self_output_projection] mod-switch elapsed: " << dt_ms
              << " s (now L=" << ct_AttnOut[0].coeff_modulus_size() << ")\n";

    std::cout << "[self_output_projection] running pipeline::self_output_projection ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor ct_Y_O;
    try {
        ct_Y_O = pipeline::self_output_projection(ctx, ct_AttnOut, W_O, b_O, kHidden);
    } catch (const std::exception& e) {
        std::cerr << "[self_output_projection] FAIL — call threw: "
                  << e.what() << "\n";
        return false;
    }
    auto dt_call = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[self_output_projection] elapsed: " << dt_call
              << " s (out L=" << ct_Y_O[0].coeff_modulus_size() << ")\n";

    std::vector<double> Y_O;
    try {
        Y_O = decrypt_tensor(ctx, ct_Y_O, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[self_output_projection] FAIL — decrypt threw: "
                  << e.what() << "\n";
        return false;
    }
    if (Y_O.size() != Y_O_ref.size()) {
        std::cerr << "[self_output_projection] FAIL — decrypt size "
                  << Y_O.size() << " vs ref " << Y_O_ref.size() << "\n";
        return false;
    }

    const double cos      = cosine(Y_O_ref, Y_O);
    const double mean_err = mean_abs_err(Y_O_ref, Y_O);
    const double max_err  = max_abs_err(Y_O_ref, Y_O);
    const bool   passed   = (cos      >= kCosineThreshold)
                         && (mean_err <= kMeanAbsErrThreshold)
                         && (max_err  <= kMaxAbsErrThreshold);

    std::cout << "[self_output_projection] cosine="   << cos
              << "  mean|e|=" << mean_err
              << "  max|e|="  << max_err
              << "  " << (passed ? "PASS" : "FAIL") << "\n";

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(11) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[self_output_projection] summary (L=" << kTargetL
              << ", elapsed = " << dt_call << " s)\n"
              << "  ┌─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────────┼─────────────┼─────────────┼──────┤\n"
              << "  │ " << sci(cos)      << " │ "
                        << sci(mean_err) << " │ "
                        << sci(max_err)  << " │ "
                        << (passed ? "PASS" : "FAIL") << " │\n"
              << "  └─────────────┴─────────────┴─────────────┴──────┘\n";
    std::cout << "[self_output_projection] " << (passed ? "PASS" : "FAIL") << "\n";
    return passed;
}

// ─────────────────────────────────────────────────────────────────────────
// 5-dataset chain validation. Reads sm_v's AttnOut.ctbin (L=2) for each
// dataset, runs pipeline::self_output_projection (Pt-ct MatMul with W_O,
// L=2 → L=1), and compares against Y_O.npy = AttnOut @ W_O (no bias).
// On PASS saves Y_O.ctbin → obelisk/server/data/<ds>/5_self_output/ for the
// next stage (bias_add b_O → residual → BTS → LayerNorm).
// ─────────────────────────────────────────────────────────────────────────

namespace {

constexpr std::array<const char*, 5> kSoChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

std::string so_ref_dir(const std::string& ds)    { return "reference/data/" + ds + "/layer0"; }
std::string so_sm_v_dir(const std::string& ds)   { return "obelisk/server/data/" + ds + "/4_sm_v"; }
std::string so_out_dir(const std::string& ds)    { return "obelisk/server/data/" + ds + "/5_self_output"; }

struct SoDsResult {
    std::string ds;
    double cosine_val = 0;
    double mean_err   = 0;
    double max_err    = 0;
    double elapsed_load = 0;
    double elapsed_block = 0;
    double elapsed_save = 0;
    std::size_t L_in  = 0;
    std::size_t L_out = 0;
    bool passed = false;
};

}  // namespace

bool run_self_output_projection_check_5ds() {
    // 5ds chain consumes sm_v output ct (post several ct·ct + rescale at L=2),
    // so accumulated CKKS noise + softmax-poly approx is larger than the
    // single-fixture L=15 fresh-encrypt path. Gate thresholds are relaxed
    // proportionally — same conventions as sm_v-5ds.
    constexpr double kCos5ds  = 0.9999;
    constexpr double kMean5ds = 5e-3;
    constexpr double kMax5ds  = 0.5;

    std::cout << "[self_output-5ds] chain validation across 5 datasets\n"
              << "[self_output-5ds] loads AttnOut.ctbin (sm_v) + W_O.npy\n";

    std::cout << "[self_output-5ds] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    const char* only = std::getenv("OBELISK_SELF_OUTPUT_5DS_ONLY");
    std::vector<SoDsResult> results;

    for (const char* ds_c : kSoChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        SoDsResult r;
        r.ds = ds_c;

        std::cout << "\n[self_output-5ds/" << r.ds << "] loading W_O, b_O, Y_O ref ...\n";
        std::vector<double> W_O;
        std::vector<double> b_O;
        std::vector<double> Y_O_ref;
        try {
            W_O = load_weight_2d(so_ref_dir(r.ds) + "/weights/W_O.npy", kHidden, kHidden);
            auto b_arr = io::load_npy_f64(so_ref_dir(r.ds) + "/weights/b_O.npy");
            if (b_arr.shape.size() != 1 || b_arr.shape[0] != kHidden) {
                throw std::runtime_error("b_O.npy expected shape [768]");
            }
            b_O = std::move(b_arr.data);
            std::size_t d0=0, d1=0, d2=0;
            Y_O_ref = io::load_npy_f64_3d(so_ref_dir(r.ds) + "/results/Y_O.npy", d0, d1, d2);
            if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
                throw std::runtime_error("Y_O.npy unexpected shape");
            }
        } catch (const std::exception& e) {
            std::cerr << "[self_output-5ds/" << r.ds << "] FAIL — ref load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        std::cout << "[self_output-5ds/" << r.ds << "] loading AttnOut.ctbin (sm_v output) ...\n";
        Tensor ct_AttnOut;
        auto t_l = std::chrono::system_clock::now();
        try {
            ct_AttnOut = io::load_tensor(so_sm_v_dir(r.ds) + "/AttnOut.ctbin", ctx);
            if (ct_AttnOut.size() != kHidden) {
                throw std::runtime_error("AttnOut.ctbin size=" +
                    std::to_string(ct_AttnOut.size()) +
                    " != hidden=" + std::to_string(kHidden));
            }
        } catch (const std::exception& e) {
            std::cerr << "[self_output-5ds/" << r.ds << "] FAIL — AttnOut load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_in = ct_AttnOut[0].coeff_modulus_size();
        r.elapsed_load = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_l).count();
        std::cout << "  loaded AttnOut (L=" << r.L_in << ") in " << r.elapsed_load << " s\n";

        std::cout << "  running pipeline::self_output_projection ...\n";
        auto t_blk = std::chrono::system_clock::now();
        Tensor ct_Y_O;
        try {
            ct_Y_O = pipeline::self_output_projection(ctx, ct_AttnOut, W_O, b_O, kHidden);
        } catch (const std::exception& e) {
            std::cerr << "[self_output-5ds/" << r.ds << "] FAIL — block threw: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.elapsed_block = std::chrono::duration<double>(
                              std::chrono::system_clock::now() - t_blk).count();
        r.L_out = ct_Y_O[0].coeff_modulus_size();
        std::cout << "  block elapsed = " << r.elapsed_block << " s (out L=" << r.L_out << ")\n";

        std::vector<double> Y_O;
        try {
            Y_O = decrypt_tensor(ctx, ct_Y_O, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[self_output-5ds/" << r.ds << "] FAIL — decrypt: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        if (Y_O.size() != Y_O_ref.size()) {
            std::cerr << "[self_output-5ds/" << r.ds << "] FAIL — decrypt size "
                      << Y_O.size() << " vs ref " << Y_O_ref.size() << "\n";
            results.push_back(r);
            continue;
        }
        r.cosine_val = cosine(Y_O_ref, Y_O);
        r.mean_err   = mean_abs_err(Y_O_ref, Y_O);
        r.max_err    = max_abs_err(Y_O_ref, Y_O);
        r.passed = (r.cosine_val >= kCos5ds)
                && (r.mean_err   <= kMean5ds)
                && (r.max_err    <= kMax5ds);

        std::cout << "[self_output-5ds/" << r.ds << "] cosine=" << r.cosine_val
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|="  << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        if (r.passed) {
            try {
                std::filesystem::create_directories(so_out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(so_out_dir(r.ds) + "/Y_O.ctbin", ct_Y_O);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[self_output-5ds/" << r.ds << "] saved Y_O.ctbin → "
                          << so_out_dir(r.ds) << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[self_output-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }
        results.push_back(r);
    }

    // Summary.
    std::cout << "\n[self_output-5ds] summary\n"
              << "  ┌─────────┬───────────┬──────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │  L_in→L_out │ blk(s)   │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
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
                  << " │ "  << std::setw(2) << r.L_in
                  << "→"    << std::setw(2) << r.L_out
                  << "    │ " << std::setw(6) << std::setprecision(4) << r.elapsed_block << "  │ "
                  << sci(r.cosine_val) << " │ "
                  << sci(r.mean_err)   << " │ "
                  << sci(r.max_err)    << " │ "
                  << (r.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └─────────┴─────────────┴──────────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[self_output-5ds] gates: cosine ≥ " << kCos5ds
              << "  mean|e| ≤ " << kMean5ds
              << "  max|e| ≤ "  << kMax5ds << "\n";
    std::cout << "[self_output-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

// Stage gate: pipeline::bts_attn — 5-dataset chain validation.
//
// BTS lifts ResAttn from L=1 back to L=L_post_bts (~16) so the downstream
// LayerNorm1 + FFN have usable level budget. The block is value-preserving
// up to BTS's approximation noise.
//
// Cost: ~0.6 s per ct × 768 ct ≈ 7-8 min per dataset on Blackwell-class
// GPUs. The Bts engine takes ~8 s of one-time setup and is shared across
// all 5 datasets.

#include "bts_attn_check.cuh"

#include "bts.cuh"               // obelisk::Bts, BtsParams
#include "bts_attn.cuh"          // pipeline::bts_attn
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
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

// Looser than residual_addition: CKKS BTS injects approximation noise that
// drops cosine by ~3e-4..3e-3 (modular-reduction polynomial + linear-transform
// quantization). Measured sst2 chain run: cos 0.99973, mean|e| 1.9e-3,
// max|e| 0.38 — relative error ~2.7% at worst slot.
constexpr double kCosineThreshold     = 0.999;
constexpr double kMeanAbsErrThreshold = 1e-2;
constexpr double kMaxAbsErrThreshold  = 0.5;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

constexpr std::array<const char*, 5> kChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

std::string bt_ref_dir(const std::string& ds)  { return "reference/data/" + ds + "/layer0"; }
std::string bt_in_path(const std::string& ds)  {
    return "obelisk/server/data/" + ds + "/6_residual_addition/ResAttn.ctbin";
}
std::string bt_out_dir(const std::string& ds)  {
    return "obelisk/server/data/" + ds + "/7_bts_attn";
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

struct BtDsResult {
    std::string ds;
    double cosine_val = 0;
    double mean_err   = 0;
    double max_err    = 0;
    double elapsed_load = 0;
    double elapsed_bts  = 0;
    double elapsed_save = 0;
    std::size_t L_in  = 0;
    std::size_t L_out = 0;
    bool passed = false;
};

}  // namespace

bool run_bts_attn_check_5ds() {
    std::cout << "[bts_attn-5ds] chain validation across 5 datasets\n"
              << "[bts_attn-5ds] loads ResAttn.ctbin (L=1) → pipeline::bts_attn (→L=16)\n";

    std::cout << "[bts_attn-5ds] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    std::cout << "[bts_attn-5ds] constructing Bts engine (one-time setup, ~8 s) ...\n";
    auto t_bts = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "  Bts setup elapsed = " << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_bts).count() << " s\n";
    print_gpu_mem("after-bts");

    const char* only = std::getenv("OBELISK_BTS_ATTN_5DS_ONLY");
    std::vector<BtDsResult> results;

    for (const char* ds_c : kChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        BtDsResult r;
        r.ds = ds_c;

        // ── 1. Load reference ResAttn.npy (BTS preserves value) ────────
        std::cout << "\n[bts_attn-5ds/" << r.ds << "] loading ResAttn.npy ref ...\n";
        std::vector<double> ResAttn_ref;
        try {
            std::size_t d0=0, d1=0, d2=0;
            ResAttn_ref = io::load_npy_f64_3d(bt_ref_dir(r.ds) + "/results/ResAttn.npy",
                                              d0, d1, d2);
            if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
                throw std::runtime_error("ResAttn.npy unexpected shape");
            }
        } catch (const std::exception& e) {
            std::cerr << "[bts_attn-5ds/" << r.ds << "] FAIL — ref: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // ── 2. Load ResAttn.ctbin (residual_addition output — L=1) ─────
        std::cout << "[bts_attn-5ds/" << r.ds << "] loading ResAttn.ctbin (residual_addition, L=1) ...\n";
        Tensor ct_in;
        auto t_l = std::chrono::system_clock::now();
        try {
            ct_in = io::load_tensor(bt_in_path(r.ds), ctx);
            if (ct_in.size() != kHidden) {
                throw std::runtime_error("ResAttn.ctbin size=" + std::to_string(ct_in.size()) +
                                         " != hidden=" + std::to_string(kHidden));
            }
        } catch (const std::exception& e) {
            std::cerr << "[bts_attn-5ds/" << r.ds << "] FAIL — load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_in = ct_in[0].coeff_modulus_size();
        r.elapsed_load = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_l).count();
        std::cout << "  loaded (L=" << r.L_in << ") in " << r.elapsed_load << " s\n";
        print_gpu_mem("after-load");

        // ── 3. Run pipeline::bts_attn ──────────────────────────────────
        std::cout << "  running pipeline::bts_attn over " << kHidden
                  << " ct (this takes minutes) ...\n";
        auto t_b = std::chrono::system_clock::now();
        Tensor ct_out;
        try {
            ct_out = pipeline::bts_attn(ctx, bts, std::move(ct_in));
        } catch (const std::exception& e) {
            std::cerr << "[bts_attn-5ds/" << r.ds << "] FAIL — stage threw: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.elapsed_bts = std::chrono::duration<double>(
                            std::chrono::system_clock::now() - t_b).count();
        r.L_out = ct_out[0].coeff_modulus_size();
        std::cout << "  bts elapsed = " << r.elapsed_bts
                  << " s   (≈ " << (r.elapsed_bts / kHidden) << " s/ct)"
                  << "   out L=" << r.L_out << "\n";
        print_gpu_mem("after-bts");

        // ── 4. Decrypt + compare ───────────────────────────────────────
        std::vector<double> ResAttn_he;
        try {
            ResAttn_he = decrypt_tensor(ctx, ct_out, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[bts_attn-5ds/" << r.ds << "] FAIL — decrypt: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        if (ResAttn_he.size() != ResAttn_ref.size()) {
            std::cerr << "[bts_attn-5ds/" << r.ds << "] FAIL — size mismatch\n";
            results.push_back(r);
            continue;
        }
        r.cosine_val = cosine(ResAttn_ref, ResAttn_he);
        r.mean_err   = mean_abs_err(ResAttn_ref, ResAttn_he);
        r.max_err    = max_abs_err(ResAttn_ref, ResAttn_he);
        r.passed = (r.cosine_val >= kCosineThreshold)
                && (r.mean_err   <= kMeanAbsErrThreshold)
                && (r.max_err    <= kMaxAbsErrThreshold);
        std::cout << "[bts_attn-5ds/" << r.ds << "] cosine=" << r.cosine_val
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|="  << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        // ── 5. Save (PASS only) ────────────────────────────────────────
        if (r.passed) {
            try {
                std::filesystem::create_directories(bt_out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(bt_out_dir(r.ds) + "/ResAttn.ctbin", ct_out);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[bts_attn-5ds/" << r.ds << "] saved ResAttn.ctbin → "
                          << bt_out_dir(r.ds) << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[bts_attn-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }
        results.push_back(r);
    }

    // Summary.
    std::cout << "\n[bts_attn-5ds] summary\n"
              << "  ┌─────────┬─────────────┬──────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │  L_in→L_out │  bts(s)  │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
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
                  << "    │ " << std::setw(6) << std::setprecision(4) << r.elapsed_bts << "  │ "
                  << sci(r.cosine_val) << " │ "
                  << sci(r.mean_err)   << " │ "
                  << sci(r.max_err)    << " │ "
                  << (r.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └─────────┴─────────────┴──────────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[bts_attn-5ds] gates: cosine ≥ " << kCosineThreshold
              << "  mean|e| ≤ " << kMeanAbsErrThreshold
              << "  max|e| ≤ "  << kMaxAbsErrThreshold << "\n";
    std::cout << "[bts_attn-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

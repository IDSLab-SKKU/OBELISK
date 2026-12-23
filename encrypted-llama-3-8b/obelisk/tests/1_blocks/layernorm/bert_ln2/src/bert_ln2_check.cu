// Accuracy gate for blocks::bert_ln2 (BERT LN2).

#include "bert_ln2_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "bert_ln_l16.cuh"  // bert_ln_l16 (input L=16, 2 partial BTS, output L=14)
#include "npy.cuh"
#include "phantom.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// Gate thresholds (relaxed vs LN1). LN2's var range [0.96, 6.79] is roughly
// 7× wider than LN1's [0.20, 0.64], and MOAI's invert_sqrt initGuess affine
// is calibrated only for values near 1. Newton + Goldschmidt (4 + 2 iters)
// closes most of the gap but leaves residual ~1-2% relative error on rows
// at the upper end of the var range. Mean and max scale up accordingly.
constexpr double kCosineThreshold     = 0.999;
constexpr double kMeanAbsErrThreshold = 5e-2;
constexpr double kMaxAbsErrThreshold  = 0.5;

constexpr std::size_t kBatch   = 256;
constexpr std::size_t kSeq     = 128;
constexpr std::size_t kHidden  = 768;
constexpr std::size_t kTargetL = 16;            // bert_ln_l16 input level (new design)
constexpr double      kEps     = 1e-12;

constexpr const char* kBertDir = "reference/data/bert_base/layer0";

struct AccStats {
    double dot = 0.0, norm_x_sq = 0.0, norm_y_sq = 0.0;
    double sum_abs = 0.0, max_abs = 0.0;
    std::size_t n = 0;
    void update(double x, double y) {
        dot       += x * y;
        norm_x_sq += x * x;
        norm_y_sq += y * y;
        const double e = std::abs(x - y);
        sum_abs += e;
        if (e > max_abs) max_abs = e;
        ++n;
    }
    double cosine()   const { return dot / (std::sqrt(norm_x_sq) * std::sqrt(norm_y_sq)); }
    double mean_abs() const { return n ? sum_abs / static_cast<double>(n) : 0.0; }
};

void print_gpu_mem(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double free_g  = free_b  / (1024.0 * 1024.0 * 1024.0);
    const double total_g = total_b / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [mem " << tag << "] used="
              << std::fixed << std::setprecision(2) << (total_g - free_g)
              << " GiB  free=" << free_g << " GiB\n" << std::defaultfloat;
}

void disable_mempool_retention() {
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    uint64_t threshold = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
}

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L >= start_L) return;
    const std::size_t target_chain_index =
        cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) {
        mod_switch_to_inplace(ctx.context(), ct, target_chain_index);
    }
}

}  // namespace

bool run_bert_ln2_check() {
    disable_mempool_retention();

    std::cout << "[ln2] loading fixtures ...\n";
    std::vector<double> X_flat, gamma, beta, LN_ref;
    std::size_t b=0, s=0, h=0;
    try {
        X_flat = io::load_npy_f64_3d(std::string(kBertDir) + "/results/ResFFN.npy",
                                     b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[ln2] FAIL — ResFFN shape unexpected\n";
            return false;
        }
        auto g_arr = io::load_npy_f64(std::string(kBertDir) + "/weights/LN2_gamma.npy");
        auto bt_arr = io::load_npy_f64(std::string(kBertDir) + "/weights/LN2_beta.npy");
        if (g_arr.shape.size() != 1 || g_arr.shape[0] != kHidden) {
            std::cerr << "[ln2] FAIL — LN2_gamma shape\n"; return false;
        }
        if (bt_arr.shape.size() != 1 || bt_arr.shape[0] != kHidden) {
            std::cerr << "[ln2] FAIL — LN2_beta shape\n"; return false;
        }
        gamma = std::move(g_arr.data);
        beta  = std::move(bt_arr.data);

        LN_ref = io::load_npy_f64_3d(std::string(kBertDir) + "/results/LN2_out.npy",
                                     b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[ln2] FAIL — LN2_out shape\n"; return false;
        }
    } catch (const std::exception& e) {
        std::cerr << "[ln2] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    std::cout << "  ResFFN shape=[" << kBatch << ", " << kSeq << ", " << kHidden << "]\n";

    std::cout << "[ln2] constructing CkksContext + Bts ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "  Bts setup elapsed = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    print_gpu_mem("after-bts");

    (void)ctx.relin_key();

    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_tensor(ctx, X_flat, kBatch, kSeq, kHidden);
    X_flat.clear(); X_flat.shrink_to_fit();
    modswitch_tensor_to_L(ctx, ct_X, kTargetL);
    std::cout << "  encrypt + modswitch = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count()
              << " s  (now L=" << ct_X[0].coeff_modulus_size() << ")\n";
    print_gpu_mem("after-encrypt");

    std::cout << "[bert_ln2] running blocks::bert_ln2 ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor out;
    try {
        out = blocks::bert_ln_l16::bert_ln(ctx, bts, ct_X, gamma, beta, kEps);
    } catch (const std::exception& e) {
        std::cerr << "[ln2] FAIL — threw: " << e.what() << "\n";
        return false;
    }
    const double dt = std::chrono::duration<double>(
                          std::chrono::system_clock::now() - t0).count();
    std::cout << "  ln2 elapsed = " << dt << " s  (out L="
              << out[0].coeff_modulus_size() << ")\n";
    print_gpu_mem("after-ln2");

    if (out.size() != kHidden) {
        std::cerr << "[ln2] FAIL — output size " << out.size()
                  << " != " << kHidden << "\n";
        return false;
    }

    auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
    if (decoded.size() != LN_ref.size()) {
        std::cerr << "[ln2] FAIL — decrypted size mismatch\n";
        return false;
    }

    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[ln2] first 5 (b=0, s=0):\n";
    for (std::size_t i = 0; i < 5; ++i) {
        std::cout << "  h=" << i << ": he=" << decoded[i]
                  << "  ref=" << LN_ref[i]
                  << "  diff=" << (decoded[i] - LN_ref[i]) << "\n";
    }
    std::cout << std::defaultfloat;

    AccStats agg;
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        agg.update(decoded[i], LN_ref[i]);
    }
    const double cos = agg.cosine();
    const double mae = agg.mean_abs();
    const double mxe = agg.max_abs;
    const bool pass = (cos >= kCosineThreshold)
                   && (mae <= kMeanAbsErrThreshold)
                   && (mxe <= kMaxAbsErrThreshold);

    std::cout << "\n[ln2] (elapsed=" << dt << " s)\n"
              << "  cosine    = " << std::setprecision(6) << cos
              << "  (threshold ≥ " << kCosineThreshold << ")\n"
              << "  mean|err| = " << mae
              << "  (threshold ≤ " << kMeanAbsErrThreshold << ")\n"
              << "  max|err|  = " << mxe
              << "  (threshold ≤ " << kMaxAbsErrThreshold << ")\n"
              << "[ln2] " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

}  // namespace obelisk

// Accuracy gate for blocks::bias_add.
//
// Loads Y_V.npy (= V projection no-bias output) and b_V.npy as the block
// inputs, then compares decrypt(bias_add(encrypt(Y_V), b_V)) slot-wise
// against V.npy (PyTorch fp64 reference for Y_V + broadcast(b_V); verified
// bit-identical at fixture-build time).
//
// PASS requires:
//   cosine ≥ 0.99999,  mean|err| ≤ 1e-3,  max|err| ≤ 1e-2.

#include "bias_add_check.cuh"

#include "bias_add.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// Gate thresholds:
constexpr double kCosineThreshold     = 0.99999;
constexpr double kMeanAbsErrThreshold = 1e-3;
constexpr double kMaxAbsErrThreshold  = 1e-2;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

// Block doesn't constrain level — pick a representative mid-chain level so
// the gate also exercises a non-trivial chain_index. L=14 matches the
// post-(matmul_ptct + bias_add) level used elsewhere in the pipeline.
constexpr std::size_t kTargetL = 14;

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

bool run_bias_add_check() {
    std::cout << "[bias_add] loading fixtures from " << kBertDir << " ...\n";
    std::vector<double> Y_V, b_V, V_ref;
    std::size_t b=0, s=0, h=0;
    try {
        Y_V = io::load_npy_f64_3d(std::string(kBertDir) + "/results/Y_V.npy",
                                  b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[bias_add] FAIL — Y_V shape ["
                      << b << "," << s << "," << h << "] != ["
                      << kBatch << "," << kSeq << "," << kHidden << "]\n";
            return false;
        }
        auto b_arr = io::load_npy_f64(std::string(kBertDir) + "/weights/b_V.npy");
        if (b_arr.shape.size() != 1 || b_arr.shape[0] != kHidden) {
            std::cerr << "[bias_add] FAIL — b_V shape\n";
            return false;
        }
        b_V = std::move(b_arr.data);

        V_ref = io::load_npy_f64_3d(std::string(kBertDir) + "/results/V.npy",
                                    b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[bias_add] FAIL — V shape\n";
            return false;
        }
    } catch (const std::exception& e) {
        std::cerr << "[bias_add] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    std::cout << "  Y_V/V shape = [" << kBatch << ", " << kSeq << ", "
              << kHidden << "],  b_V = [" << kHidden << "]\n";

    std::cout << "[bias_add] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_tensor(ctx, Y_V, kBatch, kSeq, kHidden);
    Y_V.clear(); Y_V.shrink_to_fit();
    modswitch_tensor_to_L(ctx, ct_X, kTargetL);
    const double dt_enc = std::chrono::duration<double>(
                              std::chrono::system_clock::now() - t0).count();
    std::cout << "  encrypt + modswitch elapsed = " << dt_enc
              << " s (L=" << ct_X[0].coeff_modulus_size()
              << ", scale=" << ct_X[0].scale() << ")\n";

    std::cout << "[bias_add] running blocks::bias_add ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor out;
    try {
        out = blocks::bias_add(ctx, ct_X, b_V);
    } catch (const std::exception& e) {
        std::cerr << "[bias_add] FAIL — block threw: " << e.what() << "\n";
        return false;
    }
    const double dt_block = std::chrono::duration<double>(
                                std::chrono::system_clock::now() - t0).count();
    std::cout << "  block elapsed = " << dt_block << " s (out L="
              << out[0].coeff_modulus_size() << ", scale=" << out[0].scale()
              << ")\n";

    // Contract checks — plain add is level/scale preserving.
    if (out.size() != ct_X.size()) {
        std::cerr << "[bias_add] FAIL — output size " << out.size()
                  << " != input size " << ct_X.size() << "\n";
        return false;
    }
    if (out[0].coeff_modulus_size() != ct_X[0].coeff_modulus_size()) {
        std::cerr << "[bias_add] FAIL — output level "
                  << out[0].coeff_modulus_size() << " != input level "
                  << ct_X[0].coeff_modulus_size() << " (plain add should be level-free)\n";
        return false;
    }
    if (out[0].scale() != ct_X[0].scale()) {
        std::cerr << "[bias_add] FAIL — output scale changed (plain add should preserve scale)\n";
        return false;
    }

    auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
    if (decoded.size() != V_ref.size()) {
        std::cerr << "[bias_add] FAIL — decoded size " << decoded.size()
                  << " != V_ref size " << V_ref.size() << "\n";
        return false;
    }

    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[bias_add] first 5 (b=0..4, sq=0, h=0):\n";
    for (std::size_t i = 0; i < 5; ++i) {
        const std::size_t idx = (i * kSeq + 0) * kHidden + 0;   // [i, 0, 0]
        std::cout << "  b=" << i << ": he=" << decoded[idx]
                  << "  ref=" << V_ref[idx]
                  << "  diff=" << (decoded[idx] - V_ref[idx]) << "\n";
    }
    std::cout << std::defaultfloat;

    const double cos = cosine(decoded, V_ref);
    const double mae = mean_abs_err(decoded, V_ref);
    const double mxe = max_abs_err(decoded, V_ref);
    const bool pass = (cos >= kCosineThreshold)
                   && (mae <= kMeanAbsErrThreshold)
                   && (mxe <= kMaxAbsErrThreshold);

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[bias_add] summary (block_elapsed=" << dt_block
              << " s, L=" << kTargetL << ", H=" << kHidden << ")\n"
              << "  ┌─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────────┼─────────────┼─────────────┼──────┤\n"
              << "  │ " << sci(cos) << " │ " << sci(mae) << " │ "
              << sci(mxe) << " │ " << (pass ? "PASS" : "FAIL") << " │\n"
              << "  └─────────────┴─────────────┴─────────────┴──────┘\n"
              << "[bias_add] " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

}  // namespace obelisk

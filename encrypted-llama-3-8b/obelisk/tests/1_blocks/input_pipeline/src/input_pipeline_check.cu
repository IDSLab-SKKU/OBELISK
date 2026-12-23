#include "input_pipeline_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {

namespace {

constexpr double kCosineThreshold     = 0.999999;
constexpr double kMeanAbsErrThreshold = 1e-3;
constexpr double kMaxAbsErrThreshold  = 1e-2;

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

}  // namespace

bool run_input_pipeline_check() {
    const std::string fixture_path = "reference/data/bert_base/layer0/inputs/bert_embed.npy";

    std::cout << "[input_pipeline] loading fixture " << fixture_path << "...\n";
    std::size_t d0 = 0, d1 = 0, d2 = 0;
    std::vector<double> tensor;
    try {
        tensor = io::load_npy_f64_3d(fixture_path, d0, d1, d2);
    } catch (const std::exception& e) {
        std::cerr << "[input_pipeline] FAIL — fixture load error: " << e.what() << "\n"
                  << "                 generate with: "
                     "`python reference/pytorch_refs/bert_embed.py`\n";
        return false;
    }
    std::cout << "[input_pipeline] fixture shape: [" << d0 << ", " << d1 << ", " << d2 << "]"
              << "  (" << tensor.size() << " values)\n";

    std::cout << "[input_pipeline] constructing CkksContext (default_preset)...\n";
    CkksContext ctx(CkksParams::default_preset());

    if (ctx.params().sparse_slots != d0 * d1) {
        std::cerr << "[input_pipeline] FAIL — sparse_slots=" << ctx.params().sparse_slots
                  << " but batch*seq=" << (d0 * d1) << ". Column packing requires match.\n";
        return false;
    }

    std::cout << "[input_pipeline] encrypting (" << d2 << " ciphertexts, "
              << ctx.params().sparse_slots << " slots each)...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor cts = encrypt_tensor(ctx, tensor, d0, d1, d2);
    auto dt_enc = std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count();
    std::cout << "[input_pipeline] encrypt elapsed: " << dt_enc << " s\n";

    std::cout << "[input_pipeline] decrypting...\n";
    t0 = std::chrono::system_clock::now();
    auto recovered = decrypt_tensor(ctx, cts, d0, d1);
    auto dt_dec = std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count();
    std::cout << "[input_pipeline] decrypt elapsed: " << dt_dec << " s\n";

    if (recovered.size() != tensor.size()) {
        std::cerr << "[input_pipeline] FAIL — decrypted size " << recovered.size()
                  << " != original " << tensor.size() << "\n";
        return false;
    }

    const double cos  = cosine(tensor, recovered);
    const double mae  = mean_abs_err(tensor, recovered);
    const double linf = max_abs_err(tensor, recovered);

    std::cout << "[input_pipeline] cosine    = " << cos
              << "  (threshold >= " << kCosineThreshold << ")\n"
              << "[input_pipeline] mean |e|  = " << mae
              << "  (threshold <= " << kMeanAbsErrThreshold << ")\n"
              << "[input_pipeline] max  |e|  = " << linf
              << "  (threshold <= " << kMaxAbsErrThreshold << ")\n";

    const bool ok = (cos >= kCosineThreshold)
                 && (mae <= kMeanAbsErrThreshold)
                 && (linf <= kMaxAbsErrThreshold);
    std::cout << "[input_pipeline] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace obelisk

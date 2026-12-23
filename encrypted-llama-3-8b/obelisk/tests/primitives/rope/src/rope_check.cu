#include "rope_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "rope.cuh"

#include "phantom.h"

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// Spec gate: cosine >= 0.99999 (quasi-exact op, matmul_ptct-class noise).
constexpr double kCosineThreshold = 0.99999;

// Packing geometry (default_preset: sparse_slots = batch*seq = 32768).
constexpr std::size_t kBatch   = 256;
constexpr std::size_t kSeq     = 128;
constexpr std::size_t kHeadDim = 128;   // HD (fixtures are [seq, n_heads, HD])

// Modest input level: keeps peak memory low (per-head loop = HD cts live) while
// the cosine gate is level-independent. Output must land at L_in - 1.
constexpr std::size_t kInputL = 6;

constexpr const char* kDir = "reference/data/llama/layer0";

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0.0, nx = 0.0, ny = 0.0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        dot += x[i] * y[i];
        nx  += x[i] * x[i];
        ny  += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}

double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

bool all_finite(const std::vector<double>& v) {
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
}

// Load an [HD/2, seq] table (rope_cos.npy / rope_sin.npy) as rows.
std::vector<std::vector<double>> load_table_rows(const std::string& path,
                                                 std::size_t half, std::size_t seq) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 2 || arr.shape[0] != half || arr.shape[1] != seq) {
        throw std::runtime_error(path + ": expected [" + std::to_string(half) + "," +
                                 std::to_string(seq) + "] table");
    }
    std::vector<std::vector<double>> rows(half, std::vector<double>(seq));
    for (std::size_t i = 0; i < half; ++i)
        for (std::size_t sq = 0; sq < seq; ++sq)
            rows[i][sq] = arr.data[i * seq + sq];
    return rows;
}

// Modswitch every ct in a Tensor down to target_L (mirrors matmul_ptct_check).
void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) {
        throw std::runtime_error("rope_check: target_L > current ct level");
    }
    if (target_L == start_L) return;
    const std::size_t target_chain_index =
        cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) {
        mod_switch_to_inplace(ctx.context(), ct, target_chain_index);
    }
}

struct SliceResult {
    double   min_cos = 2.0;
    double   max_cos = -2.0;
    double   max_err = 0.0;
    bool     finite  = true;
    bool     level_ok = true;
    std::size_t l_out = 0;
    bool     passed  = false;
};

// Run RoPE on one Q/K slice (fixture [seq, n_heads, HD]), looping per head so
// peak memory stays at HD ciphertexts.
SliceResult run_slice(CkksContext& ctx, const char* name,
                      const std::string& in_file, const std::string& exp_file,
                      const std::vector<std::vector<double>>& cos_rows,
                      const std::vector<std::vector<double>>& sin_rows) {
    SliceResult r;
    std::size_t s0 = 0, nh = 0, hd = 0;
    auto in_flat  = io::load_npy_f64_3d(std::string(kDir) + "/results/" + in_file,
                                        s0, nh, hd);
    std::size_t es = 0, enh = 0, ehd = 0;
    auto exp_flat = io::load_npy_f64_3d(std::string(kDir) + "/results/" + exp_file,
                                        es, enh, ehd);
    if (s0 != kSeq || hd != kHeadDim || es != kSeq || enh != nh || ehd != kHeadDim) {
        throw std::runtime_error(std::string(name) + ": fixture shape mismatch");
    }
    const std::size_t n_heads = nh;
    std::cout << "[rope/" << name << "] " << in_file << " [" << s0 << "," << n_heads
              << "," << hd << "]  (" << n_heads << " heads, per-head loop, L_in="
              << kInputL << ")\n";

    for (std::size_t h = 0; h < n_heads; ++h) {
        // Broadcast the single-sequence head over batch:
        //   flat[b, sq, c] = fixture[sq, h, c]  for all b.
        std::vector<double> flat(kBatch * kSeq * kHeadDim);
        for (std::size_t b = 0; b < kBatch; ++b) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const double* src = &in_flat[(sq * n_heads + h) * kHeadDim];
                double* dst = &flat[((b * kSeq + sq) * kHeadDim)];
                for (std::size_t c = 0; c < kHeadDim; ++c) dst[c] = src[c];
            }
        }

        Tensor ct_head = encrypt_tensor(ctx, flat, kBatch, kSeq, kHeadDim);
        modswitch_tensor_to_L(ctx, ct_head, kInputL);
        const std::size_t l_in = ct_head[0].coeff_modulus_size();

        Tensor out = primitives::rope(ctx, ct_head, cos_rows, sin_rows,
                                      kHeadDim, kBatch, kSeq);
        const std::size_t l_out = out[0].coeff_modulus_size();
        r.l_out = l_out;
        if (l_out != l_in - 1) r.level_ok = false;

        auto dec = decrypt_tensor(ctx, out, kBatch, kSeq);   // [batch, seq, HD]

        // Un-broadcast: lane b=0, compare to POST-rope fixture[sq, h, c].
        std::vector<double> got(kSeq * kHeadDim), exp(kSeq * kHeadDim);
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            for (std::size_t c = 0; c < kHeadDim; ++c) {
                got[sq * kHeadDim + c] = dec[(sq * kHeadDim) + c];   // b=0
                exp[sq * kHeadDim + c] = exp_flat[(sq * n_heads + h) * kHeadDim + c];
            }
        }

        if (!all_finite(got)) r.finite = false;
        const double cos = cosine(exp, got);
        const double mxe = max_abs_err(exp, got);
        r.min_cos = std::min(r.min_cos, cos);
        r.max_cos = std::max(r.max_cos, cos);
        r.max_err = std::max(r.max_err, mxe);
    }

    r.passed = r.finite && r.level_ok && (r.min_cos >= kCosineThreshold);
    std::cout << "[rope/" << name << "] per-head cosine ["
              << std::setprecision(9) << r.min_cos << ", " << r.max_cos
              << "]  max|err|=" << std::scientific << r.max_err << std::defaultfloat
              << "  L_out=" << r.l_out << " (=L_in-1? " << (r.level_ok ? "yes" : "NO")
              << ")  finite=" << (r.finite ? "yes" : "NO")
              << "  " << (r.passed ? "PASS" : "FAIL") << "\n";
    return r;
}

}  // namespace

bool run_rope_check() {
    try {
        const std::size_t half = kHeadDim / 2;
        auto cos_rows = load_table_rows(std::string(kDir) + "/weights/rope_cos.npy",
                                        half, kSeq);
        auto sin_rows = load_table_rows(std::string(kDir) + "/weights/rope_sin.npy",
                                        half, kSeq);

        std::cout << "[rope] constructing CkksContext (default_preset) ...\n";
        CkksContext ctx(CkksParams::default_preset());

        SliceResult q = run_slice(ctx, "Q", "rope_q_in.npy", "rope_q.npy",
                                  cos_rows, sin_rows);
        SliceResult k = run_slice(ctx, "K", "rope_k_in.npy", "rope_k.npy",
                                  cos_rows, sin_rows);

        const bool ok = q.passed && k.passed;
        std::cout << "\n[rope] summary  (gate: cosine >= " << kCosineThreshold
                  << ", L_out == L_in-1, all finite)\n"
                  << "  Q: min cosine " << std::setprecision(9) << q.min_cos
                  << "  max|err| " << std::scientific << q.max_err << std::defaultfloat
                  << "  L_out " << q.l_out << "\n"
                  << "  K: min cosine " << std::setprecision(9) << k.min_cos
                  << "  max|err| " << std::scientific << k.max_err << std::defaultfloat
                  << "  L_out " << k.l_out << "\n"
                  << "[rope] " << (ok ? "PASS" : "FAIL") << "\n";
        return ok;
    } catch (const std::exception& e) {
        std::cerr << "[rope] FAIL — exception: " << e.what() << "\n";
        return false;
    }
}

}  // namespace obelisk

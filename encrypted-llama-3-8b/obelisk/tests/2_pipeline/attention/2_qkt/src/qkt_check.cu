// Accuracy gate for pipeline::qkt across 5 datasets, using the client/server
// chained ct flow.
//
// For each dataset ds ∈ {sst2, qnli, rte, mrpc, benign}:
//   1. load encrypted Y_Q / Y_K from obelisk/server/data/<ds>/1_qkv/  (pre-bias,
//      produced by the qkv_projection_check run)
//   2. bias_add_inplace with b_Q.npy / b_K.npy from reference/data/<ds>/  →
//      post-bias Q, K (= what pipeline::qkt's contract requires)
//   3. run pipeline::qkt  → 12 × 128 ct in anti-diagonal layout
//   4. decrypt each ct and compare slot-by-slot against
//      reference/data/<ds>/results/QKT_antidiag.npy
//        decoded(Out[h][i]).slot[sq * batch + b]  vs  QKT_anti[h, i, b, sq]
//   5. on full gate PASS: save each per-head Tensor as
//      obelisk/server/data/<ds>/2_qkt/Logits_h{NN}.ctbin    (12 files / ds)
//      so the next stage (softmax / sm_v) can load ct directly.
//
// Per-block thresholds:
//   cosine ≥ 0.9999, mean|err| ≤ 1e-2, max|err| ≤ 1.0   (per head, per dataset)
//
// Note on 1/√d_k: the qkt block does NOT apply it; softmax absorbs the scale
// downstream. Reference QKT_antidiag.npy is therefore raw Q·K^T (no scaling).

#include "qkt_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "npy.cuh"
#include "attention_config.cuh"
#include "bias_add.cuh"
#include "qkt.cuh"
#include "phantom.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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
    const double used_g  = total_g - free_g;
    std::cout << "  [mem " << tag << "] used=" << std::fixed << std::setprecision(2)
              << used_g << " GiB  free=" << free_g << " GiB / total="
              << total_g << " GiB\n";
    std::cout << std::defaultfloat;
}

// The complex-paired qkt path (OBELISK_QKT_COMPLEX=1) intentionally returns
// 2×QKT — the downstream softmax folds the ½ into its 1/√d_k scale. For this
// standalone gate we undo that factor (plaintext post-scale on the decoded
// slots only, the HE path is unchanged) so the comparison against the raw
// QKT_antidiag reference stays apples-to-apples on mean|e| / max|e|. cosine is
// scale-invariant and would pass either way.
double qkt_he_scale() {
    static const double s = []() {
        const char* e = std::getenv("OBELISK_QKT_COMPLEX");
        return (e != nullptr && std::string(e) == "1") ? 0.5 : 1.0;
    }();
    return s;
}

// Per-block accuracy thresholds.
constexpr double kCosineThreshold     = 0.9999;
constexpr double kMeanAbsErrThreshold = 1e-2;
constexpr double kMaxAbsErrThreshold  = 1.0;

constexpr std::size_t kBatch   = 256;
constexpr std::size_t kSeq     = 128;
constexpr std::size_t kHidden  = 768;
constexpr std::size_t kHeads   = 12;
constexpr std::size_t kHeadDim = 64;

// Entry level for QK^T: post-(matmul_ptct + bias_add) ⇒ L=14.
constexpr std::size_t kExpectedInputL = 14;

constexpr std::array<const char*, 5> kDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

std::string ref_dir(const std::string& ds)     { return "reference/data/"  + ds + "/layer0"; }
std::string qkv_ct_dir(const std::string& ds)  { return "obelisk/server/data/" + ds + "/1_qkv"; }
std::string qkt_out_dir(const std::string& ds) { return "obelisk/server/data/" + ds + "/2_qkt"; }

// Stats accumulator updated incrementally so we never materialize a giant
// flattened tensor in RAM (~400 MB if we did).
struct AccStats {
    double dot       = 0.0;
    double norm_x_sq = 0.0;
    double norm_y_sq = 0.0;
    double sum_abs   = 0.0;
    double max_abs   = 0.0;
    std::size_t n    = 0;

    void update(double x, double y) {
        dot       += x * y;
        norm_x_sq += x * x;
        norm_y_sq += y * y;
        const double e = std::abs(x - y);
        sum_abs += e;
        if (e > max_abs) max_abs = e;
        ++n;
    }

    double cosine() const {
        return dot / (std::sqrt(norm_x_sq) * std::sqrt(norm_y_sq));
    }
    double mean_abs() const { return n ? sum_abs / static_cast<double>(n) : 0.0; }
};

std::vector<double> load_4d(const std::string& path,
                            std::array<std::size_t, 4>& dims_out) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 4) {
        throw std::runtime_error(path + ": expected rank-4, got " +
                                 std::to_string(arr.shape.size()));
    }
    for (std::size_t i = 0; i < 4; ++i) dims_out[i] = arr.shape[i];
    return std::move(arr.data);
}

std::vector<double> load_bias_1d(const std::string& path) {
    auto v = io::load_npy_f64_1d(path);
    if (v.size() != kHidden) {
        throw std::runtime_error(path + ": expected length " +
                                 std::to_string(kHidden) + ", got " +
                                 std::to_string(v.size()));
    }
    return v;
}

// Decrypt one ct → slot vector (length sparse_slots). Mirrors decrypt_tensor's
// inner loop but works on a single ct (qkt output isn't column-packed).
std::vector<double> decrypt_single_ct(const CkksContext& ctx,
                                      const PhantomCiphertext& ct) {
    PhantomPlaintext pt;
    auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct, pt);
    std::vector<double> slots;
    ctx.encoder().decode(ctx.context(), pt, slots);
    return slots;
}

struct DatasetResult {
    std::string                 ds;
    std::array<AccStats, kHeads> per_head{};
    AccStats                    aggregate{};
    double                      elapsed_qkt = 0;
    bool                        loaded      = false;
    bool                        all_passed  = false;
};

DatasetResult run_one_dataset(CkksContext& ctx,
                              const std::string& ds,
                              const AttentionConfig& cfg) {
    DatasetResult res;
    res.ds = ds;

    // ── 1. Load plain reference (b_Q, b_K, QKT_antidiag) ────────────────
    std::cout << "\n[qkt/" << ds << "] loading plain refs from "
              << ref_dir(ds) << " ...\n";
    std::vector<double> b_Q, b_K, QKT_anti;
    std::array<std::size_t, 4> anti_dims{};
    try {
        b_Q = load_bias_1d(ref_dir(ds) + "/weights/b_Q.npy");
        b_K = load_bias_1d(ref_dir(ds) + "/weights/b_K.npy");
        QKT_anti = load_4d(ref_dir(ds) + "/results/QKT_antidiag.npy", anti_dims);
    } catch (const std::exception& e) {
        std::cerr << "[qkt/" << ds << "] FAIL — ref load: " << e.what() << "\n";
        return res;
    }
    if (anti_dims[0] != kHeads || anti_dims[1] != kSeq ||
        anti_dims[2] != kBatch || anti_dims[3] != kSeq) {
        std::cerr << "[qkt/" << ds << "] FAIL — QKT_antidiag shape "
                  << "[" << anti_dims[0] << "," << anti_dims[1] << ","
                  << anti_dims[2] << "," << anti_dims[3] << "] != ["
                  << kHeads << "," << kSeq << "," << kBatch << "," << kSeq << "]\n";
        return res;
    }

    // ── 2. Load encrypted Y_Q, Y_K from server/data/<ds>/1_qkv/ ──────────
    //   Load Y_Q → bias_add → free b_Q; then same for Y_K. Sequential keeps
    //   peak HBM lower (~20 GB instead of ~40 GB).
    std::cout << "[qkt/" << ds << "] loading encrypted Y_Q from "
              << qkv_ct_dir(ds) << "/Y_Q.ctbin ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_Q;
    try {
        ct_Q = io::load_tensor(qkv_ct_dir(ds) + "/Y_Q.ctbin", ctx);
    } catch (const std::exception& e) {
        std::cerr << "[qkt/" << ds << "] FAIL — load Y_Q: " << e.what() << "\n"
                  << "  (did you run `./run.sh --qkv-projection` first?)\n";
        return res;
    }
    auto dt_lq = std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count();
    if (ct_Q[0].coeff_modulus_size() != kExpectedInputL) {
        std::cerr << "[qkt/" << ds << "] FAIL — Y_Q.ctbin level "
                  << ct_Q[0].coeff_modulus_size() << " != expected "
                  << kExpectedInputL << "\n";
        return res;
    }
    std::cout << "[qkt/" << ds << "] Y_Q loaded: " << dt_lq << " s (L="
              << ct_Q[0].coeff_modulus_size() << ", 768 ct)\n";

    // bias_add_inplace(Y_Q, b_Q) → post-bias Q (qkt's required input shape).
    blocks::bias_add_inplace(ctx, ct_Q, b_Q);
    b_Q.clear(); b_Q.shrink_to_fit();
    print_gpu_mem("after-Q-bias");

    std::cout << "[qkt/" << ds << "] loading encrypted Y_K from "
              << qkv_ct_dir(ds) << "/Y_K.ctbin ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor ct_K;
    try {
        ct_K = io::load_tensor(qkv_ct_dir(ds) + "/Y_K.ctbin", ctx);
    } catch (const std::exception& e) {
        std::cerr << "[qkt/" << ds << "] FAIL — load Y_K: " << e.what() << "\n";
        return res;
    }
    auto dt_lk = std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count();
    std::cout << "[qkt/" << ds << "] Y_K loaded: " << dt_lk << " s (L="
              << ct_K[0].coeff_modulus_size() << ", 768 ct)\n";
    blocks::bias_add_inplace(ctx, ct_K, b_K);
    b_K.clear(); b_K.shrink_to_fit();
    res.loaded = true;

    // ── 3. Run qkt ───────────────────────────────────────────────────────
    std::cout << "[qkt/" << ds << "] running pipeline::qkt ...\n";
    t0 = std::chrono::system_clock::now();
    std::vector<Tensor> out;
    try {
        out = pipeline::qkt(ctx, std::move(ct_Q), std::move(ct_K), cfg, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[qkt/" << ds << "] FAIL — qkt threw: " << e.what() << "\n";
        return res;
    }
    res.elapsed_qkt = std::chrono::duration<double>(
                          std::chrono::system_clock::now() - t0).count();
    std::cout << "[qkt/" << ds << "] qkt: " << res.elapsed_qkt
              << " s  (output L=" << out[0][0].coeff_modulus_size() << ")\n";

    // Free ct_Q now that out is materialized.
    ct_Q.clear(); ct_Q.shrink_to_fit();

    if (out.size() != kHeads || out[0].size() != kSeq) {
        std::cerr << "[qkt/" << ds << "] FAIL — output shape "
                  << out.size() << "x" << (out.empty() ? 0 : out[0].size())
                  << " != " << kHeads << "x" << kSeq << "\n";
        return res;
    }

    // ── 4. Per-head decrypt + compare against QKT_antidiag ──────────────
    const double he_scale = qkt_he_scale();   // 0.5 iff complex path, else 1.0
    bool all_pass = true;
    for (std::size_t h = 0; h < kHeads; ++h) {
        for (std::size_t i = 0; i < kSeq; ++i) {
            const auto slots = decrypt_single_ct(ctx, out[h][i]);
            // QKT_antidiag layout: [NH, S, B, S] row-major
            //   QKT_anti[(((h*kSeq + i)*kBatch) + b)*kSeq + sq]
            // slot s = sq*kBatch + b  →  sq = s/kBatch, b = s%kBatch
            const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t b = 0; b < kBatch; ++b) {
                    const std::size_t slot = sq * kBatch + b;
                    const std::size_t ref_idx = base_hi + b * kSeq + sq;
                    const double he  = slots[slot] * he_scale;
                    const double ref = QKT_anti[ref_idx];
                    res.per_head[h].update(he, ref);
                    res.aggregate.update(he, ref);
                }
            }
        }
        const bool head_pass =
            (res.per_head[h].cosine()    >= kCosineThreshold) &&
            (res.per_head[h].mean_abs()  <= kMeanAbsErrThreshold) &&
            (res.per_head[h].max_abs     <= kMaxAbsErrThreshold);
        if (!head_pass) all_pass = false;
    }
    res.all_passed = all_pass;

    // ── 5. Save per-head ct on full PASS (12 .ctbin / dataset) ──────────
    if (res.all_passed) {
        const std::string odir = qkt_out_dir(ds);
        try {
            auto t_save = std::chrono::system_clock::now();
            for (std::size_t h = 0; h < kHeads; ++h) {
                std::ostringstream name;
                name << odir << "/Logits_h" << std::setw(2) << std::setfill('0') << h
                     << ".ctbin";
                io::save_tensor(name.str(), out[h]);
            }
            auto dt_save = std::chrono::duration<double>(
                               std::chrono::system_clock::now() - t_save).count();
            std::cout << "[qkt/" << ds << "] saved 12 × Logits_h{00..11}.ctbin → "
                      << odir << "/  (" << dt_save << " s)\n";
        } catch (const std::exception& e) {
            std::cerr << "[qkt/" << ds << "] WARN — save_tensor failed: "
                      << e.what() << " (gate still PASS)\n";
        }
    } else {
        std::cout << "[qkt/" << ds << "] gate FAIL — "
                  << "skipping save (existing files in " << qkt_out_dir(ds)
                  << "/ untouched)\n";
    }
    return res;
}

}  // namespace

bool run_qkt_check() {
    std::cout << "[qkt] datasets:";
    for (const char* d : kDatasets) std::cout << " " << d;
    std::cout << "\n[qkt] expected input level L = " << kExpectedInputL
              << "  (Y_Q/K.ctbin from qkv stage)\n";
    std::cout << "[qkt] note: pipeline::qkt produces raw logits — 1/√d_k is "
                 "absorbed by softmax downstream.\n";

    std::cout << "[qkt] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    const auto cfg = bert_base_attention();
    print_gpu_mem("after-ctx");

    // Generate keys ONCE up front. Galois key gen requests scratch at L=30
    // (~6 GB), so do it before any large ct tensors live on the GPU.
    std::cout << "[qkt] generating relin + galois keys (step=batch) ...\n";
    auto t_k = std::chrono::system_clock::now();
    (void)ctx.relin_key();
    (void)ctx.galois_key(pipeline::qkt_rotation_steps(kBatch, kSeq));
    auto dt_keys = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t_k).count();
    std::cout << "[qkt] key generation: " << dt_keys << " s\n";
    print_gpu_mem("after-keys");

    std::vector<DatasetResult> results;
    results.reserve(kDatasets.size());
    for (const char* ds : kDatasets) {
        results.push_back(run_one_dataset(ctx, ds, cfg));
    }

    // ── Summary table (per dataset × per head) ──────────────────────────
    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[qkt] summary (aggregate per dataset across heads)\n"
              << "  ┌─────────┬────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │ qkt(s) │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    bool all_pass = true;
    for (const auto& r : results) {
        if (!r.loaded) {
            std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                      << " │   -    │      -       │      -       │      -       │ FAIL │\n";
            all_pass = false;
            continue;
        }
        const double c = r.aggregate.cosine();
        const double m = r.aggregate.mean_abs();
        const double x = r.aggregate.max_abs;
        std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                  << " │ " << std::setw(6) << std::fixed << std::setprecision(2)
                  << r.elapsed_qkt << std::defaultfloat
                  << " │ " << sci(c)
                  << " │ " << sci(m)
                  << " │ " << sci(x)
                  << " │ " << (r.all_passed ? "PASS" : "FAIL") << " │\n";
        if (!r.all_passed) all_pass = false;
    }
    std::cout << "  └─────────┴────────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[qkt] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

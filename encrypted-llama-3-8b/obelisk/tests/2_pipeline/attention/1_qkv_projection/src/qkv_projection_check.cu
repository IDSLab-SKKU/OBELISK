#include "qkv_projection_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "npy.cuh"
#include "qkv_projection.cuh"

#include <array>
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

// Thresholds as in the matmul_ptct check — qkv_projection is just
// three matmul_ptct calls, so the same gate applies.
constexpr double kCosineThreshold     = 0.99999;
constexpr double kMeanAbsErrThreshold = 1e-3;
constexpr double kMaxAbsErrThreshold  = 5e-2;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

// Pipeline entry level for Q/K/V (modswitch from fresh L=30 → L=15).
constexpr std::size_t kTargetL = 15;

// Five datasets (4 GLUE + 1 random benign). Order = report row order.
constexpr const std::array<const char*, 5> kDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

// Per-dataset fixture directory: reference/data/<ds>/...  (plaintext
// references for the gate — Y_{Q,K,V}.npy).
std::string fixture_dir(const std::string& ds) {
    return "reference/data/" + ds + "/layer0";
}

// Per-dataset encrypted-input file written by `--encrypt-inputs`. We load
// it instead of running encrypt_tensor at test time.
std::string client_x_path(const std::string& ds) {
    return "obelisk/client/data/" + ds + "/X.ctbin";
}

// Per-dataset server-side output dir for encrypted HE results. These .ctbin
// chain into the next pipeline stage (qkt loads Y_Q.ctbin + Y_K.ctbin,
// sm_v loads Y_V.ctbin) so no re-encryption is needed downstream.
std::string server_out_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/1_qkv";
}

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

struct ProjResult {
    std::string         proj;     // "Q" | "K" | "V"
    std::vector<double> Y;        // HE-decrypted output (retained for save)
    double              cos      = 0;
    double              mean_err = 0;
    double              max_err  = 0;
    bool                passed   = false;
};

ProjResult check_projection(const char* name,
                            CkksContext& ctx,
                            const Tensor& ct_Y,
                            const std::vector<double>& Y_ref) {
    ProjResult r;
    r.proj = name;
    r.Y    = decrypt_tensor(ctx, ct_Y, kBatch, kSeq);
    if (r.Y.size() != Y_ref.size()) {
        throw std::runtime_error(std::string("decrypt size mismatch for ") + name);
    }
    r.cos      = cosine(Y_ref, r.Y);
    r.mean_err = mean_abs_err(Y_ref, r.Y);
    r.max_err  = max_abs_err(Y_ref, r.Y);
    r.passed   = (r.cos      >= kCosineThreshold)
              && (r.mean_err <= kMeanAbsErrThreshold)
              && (r.max_err  <= kMaxAbsErrThreshold);
    return r;
}

struct DatasetResult {
    std::string ds;
    std::array<ProjResult, 3> per_proj;  // Q, K, V
    double      elapsed_qkv = 0;
    bool        loaded      = false;     // false = fixture load failed; skip
    bool        all_passed  = false;
};

// Flow per dataset (client/server data hand-off — no encrypt at test time):
//   1. load_tensor   obelisk/client/data/<ds>/X.ctbin   (pre-encrypted, L=14)
//   2. qkv_projection                                  (HE matmul ×3, L=13)
//   3. decrypt + compare each of Q/K/V against reference Y_*.npy
//   4. on full PASS: save_tensor Y_{Q,K,V} → obelisk/server/data/<ds>/1_qkv/
//      (encrypted; next stage QKT/4_sm_v consumes ct directly)
//   5. on FAIL: skip save (don't leak stale data into the next stage)
DatasetResult run_one_dataset(CkksContext& ctx,
                              const std::string& ds,
                              const AttentionConfig& cfg) {
    DatasetResult res;
    res.ds = ds;

    const std::string fdir = fixture_dir(ds);
    std::cout << "\n[qkv_projection/" << ds << "] loading plaintext refs from "
              << fdir << " ...\n";

    std::vector<double> W_Q, W_K, W_V;
    std::vector<double> Y_Q_ref, Y_K_ref, Y_V_ref;
    try {
        W_Q = load_weight_2d(fdir + "/weights/W_Q.npy", kHidden, kHidden);
        W_K = load_weight_2d(fdir + "/weights/W_K.npy", kHidden, kHidden);
        W_V = load_weight_2d(fdir + "/weights/W_V.npy", kHidden, kHidden);
        std::size_t d0 = 0, d1 = 0, d2 = 0;
        Y_Q_ref = io::load_npy_f64_3d(fdir + "/results/Y_Q.npy", d0, d1, d2);
        Y_K_ref = io::load_npy_f64_3d(fdir + "/results/Y_K.npy", d0, d1, d2);
        Y_V_ref = io::load_npy_f64_3d(fdir + "/results/Y_V.npy", d0, d1, d2);
        if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
            throw std::runtime_error("Y_* unexpected shape");
        }
    } catch (const std::exception& e) {
        std::cerr << "[qkv_projection/" << ds << "] FAIL — fixture load: "
                  << e.what() << "\n";
        return res;
    }

    const std::string x_path = client_x_path(ds);
    std::cout << "[qkv_projection/" << ds << "] loading encrypted X from "
              << x_path << " ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X;
    try {
        ct_X = io::load_tensor(x_path, ctx);
    } catch (const std::exception& e) {
        std::cerr << "[qkv_projection/" << ds << "] FAIL — load_tensor: "
                  << e.what() << "\n  (did you run `./run.sh --encrypt-inputs`?)\n";
        return res;
    }
    auto dt_load = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    if (ct_X.size() != kHidden) {
        std::cerr << "[qkv_projection/" << ds << "] FAIL — loaded X has "
                  << ct_X.size() << " ct, expected " << kHidden << "\n";
        return res;
    }
    std::cout << "[qkv_projection/" << ds << "] X loaded: " << dt_load
              << " s (L=" << ct_X[0].coeff_modulus_size() << ", 768 ct)\n";
    if (ct_X[0].coeff_modulus_size() != kTargetL) {
        std::cerr << "[qkv_projection/" << ds << "] FAIL — X.ctbin level "
                  << ct_X[0].coeff_modulus_size() << " != expected "
                  << kTargetL << "\n";
        return res;
    }
    res.loaded = true;

    std::cout << "[qkv_projection/" << ds << "] running qkv_projection ...\n";
    t0 = std::chrono::system_clock::now();
    pipeline::QKV qkv;
    try {
        qkv = pipeline::qkv_projection(ctx, ct_X, W_Q, W_K, W_V, cfg);
    } catch (const std::exception& e) {
        std::cerr << "[qkv_projection/" << ds << "] FAIL — qkv_projection threw: "
                  << e.what() << "\n";
        return res;
    }
    res.elapsed_qkv = std::chrono::duration<double>(
                          std::chrono::system_clock::now() - t0).count();
    std::cout << "[qkv_projection/" << ds << "] qkv_projection: "
              << res.elapsed_qkv << " s (Q+K+V combined, output L="
              << qkv.q[0].coeff_modulus_size() << ")\n";

    // Free encrypted X + plaintext weights — Q/K/V cts now carry the state.
    ct_X.clear(); ct_X.shrink_to_fit();
    W_Q.clear(); W_Q.shrink_to_fit();
    W_K.clear(); W_K.shrink_to_fit();
    W_V.clear(); W_V.shrink_to_fit();

    try {
        res.per_proj[0] = check_projection("Q", ctx, qkv.q, Y_Q_ref);
        res.per_proj[1] = check_projection("K", ctx, qkv.k, Y_K_ref);
        res.per_proj[2] = check_projection("V", ctx, qkv.v, Y_V_ref);
    } catch (const std::exception& e) {
        std::cerr << "[qkv_projection/" << ds << "] FAIL — compare threw: "
                  << e.what() << "\n";
        return res;
    }

    res.all_passed = res.per_proj[0].passed
                  && res.per_proj[1].passed
                  && res.per_proj[2].passed;

    for (const auto& r : res.per_proj) {
        std::cout << "[qkv_projection/" << ds << "/" << r.proj << "] "
                  << "cosine=" << r.cos
                  << "  mean|e|=" << r.mean_err
                  << "  max|e|=" << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";
    }

    if (res.all_passed) {
        const std::string odir = server_out_dir(ds);
        try {
            auto t_save = std::chrono::system_clock::now();
            io::save_tensor(odir + "/Y_Q.ctbin", qkv.q);
            io::save_tensor(odir + "/Y_K.ctbin", qkv.k);
            io::save_tensor(odir + "/Y_V.ctbin", qkv.v);
            auto dt_save = std::chrono::duration<double>(
                               std::chrono::system_clock::now() - t_save).count();
            std::cout << "[qkv_projection/" << ds << "] saved HE Y_{Q,K,V}.ctbin → "
                      << odir << "/  (" << dt_save << " s)\n";
        } catch (const std::exception& e) {
            std::cerr << "[qkv_projection/" << ds << "] WARN — save_tensor failed: "
                      << e.what() << " (gate still PASS)\n";
        }
    } else {
        std::cout << "[qkv_projection/" << ds << "] gate FAIL — "
                  << "skipping save (existing files in " << server_out_dir(ds)
                  << "/ untouched)\n";
    }
    return res;
}

}  // namespace

bool run_qkv_projection_check() {
    const auto cfg = bert_base_attention();
    if (cfg.hidden() != kHidden) {
        std::cerr << "[qkv_projection] FAIL — cfg.hidden()=" << cfg.hidden()
                  << " != " << kHidden << "\n";
        return false;
    }
    std::cout << "[qkv_projection] cfg: num_heads=" << cfg.num_heads
              << ", head_dim=" << cfg.head_dim
              << ", hidden=" << cfg.hidden() << "\n";
    std::cout << "[qkv_projection] target level L = " << kTargetL << "\n";
    std::cout << "[qkv_projection] datasets:";
    for (const char* d : kDatasets) std::cout << " " << d;
    std::cout << "\n";

    std::cout << "[qkv_projection] constructing CkksContext (default_preset, "
              << "shared across datasets) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    std::vector<DatasetResult> results;
    results.reserve(kDatasets.size());
    for (const char* ds : kDatasets) {
        results.push_back(run_one_dataset(ctx, ds, cfg));
    }

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(11) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[qkv_projection] summary (L=" << kTargetL << ")\n"
              << "  ┌─────────┬──────┬─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │ dataset │ proj │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────┼──────┼─────────────┼─────────────┼─────────────┼──────┤\n";
    bool all_passed = true;
    for (const auto& dres : results) {
        if (!dres.loaded) {
            std::cout << "  │ " << std::setw(7) << std::left << dres.ds << std::right
                      << " │  -   │     -       │     -       │     -       │ FAIL │\n";
            all_passed = false;
            continue;
        }
        for (const auto& r : dres.per_proj) {
            std::cout << "  │ " << std::setw(7) << std::left << dres.ds << std::right
                      << " │  " << r.proj << "   │ "
                      << sci(r.cos)      << " │ "
                      << sci(r.mean_err) << " │ "
                      << sci(r.max_err)  << " │ "
                      << (r.passed ? "PASS" : "FAIL") << " │\n";
            if (!r.passed) all_passed = false;
        }
    }
    std::cout << "  └─────────┴──────┴─────────────┴─────────────┴─────────────┴──────┘\n";
    std::cout << "[qkv_projection] " << (all_passed ? "PASS" : "FAIL") << "\n";
    return all_passed;
}

}  // namespace obelisk

#include "matmul_ptct_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "matmul_ptct.cuh"
#include "npy.cuh"

#include <array>
#include <atomic>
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
#include <string_view>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk {

namespace {

// Same thresholds as the matmul_ptct check.
constexpr double kCosineThreshold     = 0.99999;
constexpr double kMeanAbsErrThreshold = 1e-3;
constexpr double kMaxAbsErrThreshold  = 5e-2;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

// Pipeline entry level for Q/K/V projection. Test mod-switches input ct
// from fresh (L=30) down to this before invoking the block so the run reflects
// the actual deployment condition.
constexpr std::size_t kTargetL = 14;

// Fixture directory: OBELISK_BLOCK_FIXTURE if set (e.g. server/data/mrpc/layer0 after
// provision.py --task mrpc), else server/data/bert_base/layer0. A weight missing from
// <dir>/weights/ is read from the task's folded layer-0 bundle (<dir>/../folded_12L/layer_0/),
// where provision.py puts the FFN weights.
std::string fixture_dir() {
    const char* e = std::getenv("OBELISK_BLOCK_FIXTURE");
    return (e && *e) ? std::string(e) : std::string("server/data/bert_base/layer0");
}
std::string fixture_embed() { return fixture_dir() + "/inputs/bert_embed.npy"; }
std::string weight_path(const char* file) {
    const std::string p = fixture_dir() + "/weights/" + file;
    if (std::filesystem::exists(p)) return p;
    const std::string q = fixture_dir() + "/../folded_12L/layer_0/" + file;
    return std::filesystem::exists(q) ? q : p;
}

struct Projection {
    const char* name;       // "Q", "K", "V"
    const char* w_file;     // "W_Q.npy"
    const char* y_file;     // "Y_Q.npy"  (NO bias — matmul_ptct contract)
};
constexpr std::array<Projection, 3> kProjections = {{
    {"Q", "W_Q.npy", "Y_Q.npy"},
    {"K", "W_K.npy", "Y_K.npy"},
    {"V", "W_V.npy", "Y_V.npy"},
}};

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

struct ProjectionResult {
    std::string name;
    double      dt_seconds = 0;
    double      cos        = 0;
    double      mean_err   = 0;
    double      max_err    = 0;
    bool        passed     = false;
};

ProjectionResult run_one_projection(CkksContext& ctx,
                                    const Tensor& ct_X,
                                    const Projection& p) {
    ProjectionResult r;
    r.name = p.name;

    const std::string w_path = weight_path(p.w_file);
    const std::string y_path = fixture_dir() + "/results/" + p.y_file;

    std::cout << "[matmul_ptct/" << p.name << "] loading " << p.w_file
              << " and " << p.y_file << " ...\n";
    auto W   = load_weight_2d(w_path, kHidden, kHidden);
    std::size_t d0 = 0, d1 = 0, d2 = 0;
    auto Y_ref = io::load_npy_f64_3d(y_path, d0, d1, d2);
    if (d0 != kBatch || d1 != kSeq || d2 != kHidden) {
        throw std::runtime_error(y_path + ": unexpected shape");
    }

    std::cout << "[matmul_ptct/" << p.name << "] running matmul_ptct ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_Y = blocks::matmul_ptct(ctx, ct_X, W, kHidden);
    r.dt_seconds = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();
    std::cout << "[matmul_ptct/" << p.name << "] elapsed: "
              << r.dt_seconds << " s\n";

    auto Y = decrypt_tensor(ctx, ct_Y, kBatch, kSeq);
    if (Y.size() != Y_ref.size()) {
        throw std::runtime_error("decrypt size mismatch");
    }

    // Dev-weight (VRAM-resident, GPU W_rns build) equivalence: must match the
    // host path within floating noise (W_rns is bit-identical; only the launch
    // ordering differs). Cheap, catches build_W_rns_kernel regressions early.
    {
        blocks::DevWeight Wdev(W, kHidden, kHidden);
        Tensor ct_Y_dev = blocks::matmul_ptct(ctx, ct_X, Wdev, kHidden);
        auto Y_dev = decrypt_tensor(ctx, ct_Y_dev, kBatch, kSeq);
        const double cos_dev = cosine(Y, Y_dev);
        const double mxe_dev = max_abs_err(Y, Y_dev);
        std::cout << "[matmul_ptct/" << p.name << "] dev-vs-host: cos="
                  << cos_dev << " max|e|=" << mxe_dev << "\n";
        if (cos_dev < 0.999999999 || mxe_dev > 1e-6) {
            throw std::runtime_error("matmul_ptct dev path diverges from host");
        }
    }

    r.cos      = cosine(Y_ref, Y);
    r.mean_err = mean_abs_err(Y_ref, Y);
    r.max_err  = max_abs_err(Y_ref, Y);
    r.passed   = (r.cos      >= kCosineThreshold)
              && (r.mean_err <= kMeanAbsErrThreshold)
              && (r.max_err  <= kMaxAbsErrThreshold);

    std::cout << "[matmul_ptct/" << p.name << "] cosine=" << r.cos
              << "  mean|e|=" << r.mean_err
              << "  max|e|="  << r.max_err
              << "  " << (r.passed ? "PASS" : "FAIL") << "\n";
    return r;
}

}  // namespace

bool run_matmul_ptct_check() {
    std::cout << "[matmul_ptct] loading fixture " << fixture_embed() << " ...\n";
    std::size_t b = 0, s = 0, h = 0;
    std::vector<double> X;
    try {
        X = io::load_npy_f64_3d(fixture_embed(), b, s, h);
    } catch (const std::exception& e) {
        std::cerr << "[matmul_ptct] FAIL — fixture load error: " << e.what() << "\n";
        return false;
    }
    if (b != kBatch || s != kSeq || h != kHidden) {
        std::cerr << "[matmul_ptct] FAIL — bert_embed.npy unexpected shape\n";
        return false;
    }

    // Optional projection filter — OBELISK_MATMUL_PTCT_PROJ=Q (or "Q,K", etc.)
    // scopes the run for quick iteration.
    const std::string proj_filter = []() {
        const char* env = std::getenv("OBELISK_MATMUL_PTCT_PROJ");
        return env ? std::string(env) : std::string();
    }();
    auto projection_enabled = [&](const char* name) {
        if (proj_filter.empty()) return true;
        return proj_filter.find(name) != std::string::npos;
    };

    std::cout << "[matmul_ptct] target level L = " << kTargetL << "\n";
    if (!proj_filter.empty()) {
        std::cout << "[matmul_ptct] projection filter: " << proj_filter << "\n";
    }

    std::cout << "[matmul_ptct] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    std::cout << "[matmul_ptct] encrypting X (" << kHidden << " ciphertexts) ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
    auto dt_enc = std::chrono::duration<double>(
                      std::chrono::system_clock::now() - t0).count();
    std::cout << "[matmul_ptct] encrypt elapsed: " << dt_enc
              << " s (fresh L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::cout << "[matmul_ptct] mod-switching to L=" << kTargetL << " ...\n";
    t0 = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, ct_X, kTargetL);
    auto dt_ms = std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count();
    std::cout << "[matmul_ptct] mod-switch elapsed: " << dt_ms
              << " s (now L=" << ct_X[0].coeff_modulus_size() << ")\n";

    std::vector<ProjectionResult> results;
    bool all_passed = true;
    for (const auto& p : kProjections) {
        if (!projection_enabled(p.name)) {
            std::cout << "[matmul_ptct/" << p.name << "] SKIPPED (filter)\n";
            continue;
        }
        try {
            auto r = run_one_projection(ctx, ct_X, p);
            if (!r.passed) all_passed = false;
            results.push_back(std::move(r));
        } catch (const std::exception& e) {
            std::cerr << "[matmul_ptct/" << p.name << "] FAIL — exception: "
                      << e.what() << "\n";
            return false;
        }
    }

    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(11) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[matmul_ptct] summary (L=" << kTargetL << ")\n"
              << "  ┌──────┬───────────┬─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │ proj │  time (s) │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├──────┼───────────┼─────────────┼─────────────┼─────────────┼──────┤\n";
    for (const auto& r : results) {
        std::cout << "  │  " << r.name << "   │ "
                  << std::setw(9) << r.dt_seconds << " │ "
                  << sci(r.cos)       << " │ "
                  << sci(r.mean_err)  << " │ "
                  << sci(r.max_err)   << " │ "
                  << (r.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └──────┴───────────┴─────────────┴─────────────┴─────────────┴──────┘\n";

    std::cout << "[matmul_ptct] " << (all_passed ? "PASS" : "FAIL") << "\n";
    return all_passed;
}

// ─── FULL vs VANILLA ablation ───────────────────────────────────────────────
namespace {

// Plain reference Y = X · W. X is [B,S,Hin] flattened row-major (b,s,h_in),
// W is [Hin,Hout] row-major. Returns [B,S,Hout] flattened the same way.
std::vector<double> plain_matmul(const std::vector<double>& X,
                                 const std::vector<double>& W,
                                 std::size_t BS, std::size_t Hin, std::size_t Hout) {
    std::vector<double> Y(BS * Hout, 0.0);
    for (std::size_t r = 0; r < BS; ++r) {
        const double* xr = &X[r * Hin];
        double*       yr = &Y[r * Hout];
        for (std::size_t k = 0; k < Hin; ++k) {
            const double xv = xr[k];
            const double* wk = &W[k * Hout];
            for (std::size_t j = 0; j < Hout; ++j) yr[j] += xv * wk[j];
        }
    }
    return Y;
}

// Disable mempool retention so freed blocks return to the OS.
void disable_mempool_retention() {
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    uint64_t threshold = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
}

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

struct AblationCell {
    double dt_seconds = 0;
    double pool_peak_gib = 0;   // CUDA mempool UsedMemHigh during the call (precise)
    double devinfo_peak_gib = 0;// max nvidia-smi-equivalent used during the call
    double cos = 0;
    double max_err = 0;
};

// Per-call working-set peak. The phantom async pool retains/reuses memory, so a
// cudaMemGetInfo delta is confounded by allocation ordering. Instead we read the
// CUDA default mempool's UsedMemHigh high-water counter (bytes actually in use),
// reset to 0 right before each call — that IS the per-call working-set peak,
// independent of pool retention. We also sample cudaMemGetInfo "used" from a
// monitor thread as a cross-check (this is what nvidia-smi shows: reserved, not
// freed by the pool, so it only ever grows — a loose upper bound).
template <typename Fn>
AblationCell timed_with_peak(Fn&& fn,
                             const std::vector<double>& Y_ref,
                             CkksContext& ctx, std::size_t batch, std::size_t seq) {
    AblationCell c;
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    cudaDeviceSynchronize();
    // Trim the pool and reset the high-water counter so this call starts clean.
    cudaMemPoolTrimTo(pool, 0);
    uint64_t zero = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);

    std::atomic<bool> running{true};
    std::atomic<double> devinfo_peak{0.0};
    std::thread mon([&]() {
        while (running.load(std::memory_order_relaxed)) {
            std::size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const double u = (total_b - free_b) / kGiB;
            double prev = devinfo_peak.load(std::memory_order_relaxed);
            while (u > prev &&
                   !devinfo_peak.compare_exchange_weak(prev, u, std::memory_order_relaxed)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });

    auto t0 = std::chrono::system_clock::now();
    Tensor ct_Y = fn();
    cudaDeviceSynchronize();
    c.dt_seconds = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t0).count();

    running.store(false, std::memory_order_relaxed);
    mon.join();

    uint64_t used_high = 0;
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_high);
    c.pool_peak_gib = used_high / kGiB;
    c.devinfo_peak_gib = devinfo_peak.load();

    auto Y = decrypt_tensor(ctx, ct_Y, batch, seq);
    c.cos     = cosine(Y_ref, Y);
    c.max_err = max_abs_err(Y_ref, Y);
    return c;
}

struct AblationShape {
    const char* name;
    const char* w_file;
    std::size_t h_out;
};

}  // namespace

bool run_matmul_ablation() {
    using clk = std::chrono::system_clock;
    disable_mempool_retention();

    std::cout << "[ablation] loading fixture " << fixture_embed() << " ...\n";
    std::size_t b = 0, s = 0, h = 0;
    std::vector<double> X;
    try {
        X = io::load_npy_f64_3d(fixture_embed(), b, s, h);
    } catch (const std::exception& e) {
        std::cerr << "[ablation] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    if (b != kBatch || s != kSeq || h != kHidden) {
        std::cerr << "[ablation] FAIL — bert_embed.npy unexpected shape\n";
        return false;
    }
    const std::size_t BS = kBatch * kSeq;

    const std::array<AblationShape, 2> shapes = {{
        {"QKV  768->768",  "W_Q.npy",     768},
        {"FC1  768->3072", "W_inter.npy", 3072},
    }};

    std::cout << "[ablation] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    std::cout << "[ablation] encrypting X (" << kHidden << " ciphertexts) ...\n";
    Tensor ct_X = encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
    std::cout << "[ablation] mod-switching to L=" << kTargetL << " ...\n";
    modswitch_tensor_to_L(ctx, ct_X, kTargetL);
    std::cout << "[ablation] input ready at L=" << ct_X[0].coeff_modulus_size() << "\n";

    struct Row { std::string name; AblationCell full, vanilla; };
    std::vector<Row> rows;
    bool all_ok = true;

    for (const auto& sh : shapes) {
        Row row; row.name = sh.name;
        const std::string w_path = weight_path(sh.w_file);
        std::cout << "\n[ablation] === " << sh.name << " (W=" << sh.w_file << ") ===\n";
        auto W = load_weight_2d(w_path, kHidden, sh.h_out);
        std::cout << "[ablation] computing plain reference X·W ...\n";
        auto Y_ref = plain_matmul(X, W, BS, kHidden, sh.h_out);

        // FULL (default kernel) — ensure env unset.
        unsetenv("OBELISK_MATMUL_VANILLA");
        std::cout << "[ablation] FULL ...\n";
        row.full = timed_with_peak([&]() {
            return blocks::matmul_ptct(ctx, ct_X, W, sh.h_out);
        }, Y_ref, ctx, kBatch, kSeq);
        std::cout << "  FULL    : " << row.full.dt_seconds << " s  pool_peak="
                  << row.full.pool_peak_gib << " GiB  devinfo_peak="
                  << row.full.devinfo_peak_gib << " GiB  cos=" << row.full.cos
                  << "  max|e|=" << row.full.max_err << "\n";

        // VANILLA (textbook).
        setenv("OBELISK_MATMUL_VANILLA", "1", 1);
        std::cout << "[ablation] VANILLA (textbook encode+mult+add) ...\n";
        bool vanilla_ok = true;
        try {
            row.vanilla = timed_with_peak([&]() {
                return blocks::matmul_ptct(ctx, ct_X, W, sh.h_out);
            }, Y_ref, ctx, kBatch, kSeq);
        } catch (const std::exception& e) {
            vanilla_ok = false;
            std::cerr << "  VANILLA : EXCEPTION (likely OOM): " << e.what() << "\n";
        }
        unsetenv("OBELISK_MATMUL_VANILLA");
        if (vanilla_ok) {
            std::cout << "  VANILLA : " << row.vanilla.dt_seconds << " s  pool_peak="
                      << row.vanilla.pool_peak_gib << " GiB  devinfo_peak="
                      << row.vanilla.devinfo_peak_gib << " GiB  cos=" << row.vanilla.cos
                      << "  max|e|=" << row.vanilla.max_err << "\n";
        }

        // Both must hit the spec cosine gate (vanilla is a faithful baseline).
        if (row.full.cos < kCosineThreshold) all_ok = false;
        if (vanilla_ok && row.vanilla.cos < kCosineThreshold) all_ok = false;
        if (!vanilla_ok) all_ok = false;
        rows.push_back(std::move(row));
    }

    // Summary table.
    std::cout << "\n[ablation] FULL vs VANILLA  (L=" << kTargetL
              << ", BERT shape [256,128,*])\n";
    std::cout << std::left
              << "  ┌─────────────────┬─────────┬───────────┬────────────┬────────────┬──────────┬───────────┐\n"
              << "  │ shape           │  path   │  time (s) │ pool_peak  │ devinfo_pk │  cosine  │  speedup  │\n"
              << "  ├─────────────────┼─────────┼───────────┼────────────┼────────────┼──────────┼───────────┤\n";
    for (const auto& r : rows) {
        const double spd = (r.full.dt_seconds > 0)
            ? r.vanilla.dt_seconds / r.full.dt_seconds : 0.0;
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "  │ " << std::setw(15) << r.name << " │  FULL   │ "
                  << std::setw(9) << std::setprecision(3) << r.full.dt_seconds << " │ "
                  << std::setw(10) << r.full.pool_peak_gib << " │ "
                  << std::setw(10) << r.full.devinfo_peak_gib << " │ "
                  << std::setw(8) << std::setprecision(6) << r.full.cos << " │ "
                  << std::setw(9) << "  —" << " │\n";
        std::cout << "  │ " << std::setw(15) << "" << " │ VANILLA │ "
                  << std::setw(9) << std::setprecision(3) << r.vanilla.dt_seconds << " │ "
                  << std::setw(10) << r.vanilla.pool_peak_gib << " │ "
                  << std::setw(10) << r.vanilla.devinfo_peak_gib << " │ "
                  << std::setw(8) << std::setprecision(6) << r.vanilla.cos << " │ "
                  << std::setw(7) << std::setprecision(2) << spd << "x" << " │\n";
        std::cout << "  ├─────────────────┼─────────┼───────────┼────────────┼────────────┼──────────┼───────────┤\n";
    }
    std::cout << std::defaultfloat;
    std::cout << "  └─────────────────┴─────────┴───────────┴────────────┴────────────┴──────────┴───────────┘\n"
              << "  (pool_peak = CUDA mempool UsedMemHigh during the call = true working-set peak;\n"
              << "   devinfo_pk = max nvidia-smi 'used' = reserved high-water, only grows across calls)\n";
    std::cout << "[ablation] " << (all_ok ? "PASS" : "FAIL") << "\n";
    (void)clk{};
    return all_ok;
}

}  // namespace obelisk

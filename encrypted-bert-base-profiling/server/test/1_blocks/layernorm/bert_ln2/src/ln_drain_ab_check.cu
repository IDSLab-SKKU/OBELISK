// A/B: bert_ln_l16 (baseline) vs bert_ln_l16_drain (drain-before-square design).
//
//   load fixture → encrypt → modswitch L=16
//   for each variant: run, time, poll peak GPU mem, decrypt, score vs ref
//   print side-by-side table (LN1 and LN2).

#include "ln_drain_ab_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "bert_ln_l16.cuh"
#include "bert_ln_l16_drain.cuh"
#include "npy.cuh"
#include "phantom.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace obelisk {

namespace {

constexpr std::size_t kBatch   = 256;
constexpr std::size_t kSeq     = 128;
constexpr std::size_t kHidden  = 768;
constexpr std::size_t kTargetL = 16;
constexpr double      kEps     = 1e-12;
constexpr const char* kBertDir = "server/data/bert_base/layer0";
constexpr double      kGiB     = 1024.0 * 1024.0 * 1024.0;

struct AccStats {
    double dot = 0.0, nx = 0.0, ny = 0.0, sum_abs = 0.0, max_abs = 0.0;
    std::size_t n = 0;
    void update(double x, double y) {
        dot += x*y; nx += x*x; ny += y*y;
        const double e = std::abs(x-y);
        sum_abs += e; if (e > max_abs) max_abs = e; ++n;
    }
    double cosine()   const { return dot / (std::sqrt(nx) * std::sqrt(ny)); }
    double mean_abs() const { return n ? sum_abs / static_cast<double>(n) : 0.0; }
};

struct RunResult {
    double cosine = 0, mae = 0, mxe = 0, latency = 0;
    double peak_used = 0, after_used = 0;
    std::size_t out_L = 0;
    bool threw = false;
};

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
    const std::size_t tgt = cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) mod_switch_to_inplace(ctx.context(), ct, tgt);
}

// Background poller: samples cudaMemGetInfo and tracks minimum free bytes seen
// (→ peak used) regardless of phantom's allocation path (pool or raw malloc).
struct MemPoller {
    std::atomic<bool>        stop{false};
    std::atomic<std::size_t> min_free{SIZE_MAX};
    std::thread              th;
    void start() {
        stop.store(false);
        min_free.store(SIZE_MAX);
        th = std::thread([this]{
            while (!stop.load()) {
                std::size_t f = 0, t = 0;
                if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
                    std::size_t cur = min_free.load();
                    while (f < cur && !min_free.compare_exchange_weak(cur, f)) {}
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }
    std::size_t stop_and_get() { stop.store(true); th.join(); return min_free.load(); }
};

using LnFn = std::function<Tensor(CkksContext&, Bts&, const Tensor&,
                                  const std::vector<double>&,
                                  const std::vector<double>&, double)>;

RunResult run_one(CkksContext& ctx, Bts& bts, const Tensor& ct_X,
                  const std::vector<double>& gamma,
                  const std::vector<double>& beta,
                  const std::vector<double>& ref,
                  const LnFn& fn, const char* label) {
    RunResult R;
    std::cout << "  [" << label << "] running ...\n";
    cudaDeviceSynchronize();
    std::size_t total = 0, free_pre = 0;
    cudaMemGetInfo(&free_pre, &total);

    MemPoller poller; poller.start();
    auto t0 = std::chrono::system_clock::now();
    Tensor out;
    try {
        out = fn(ctx, bts, ct_X, gamma, beta, kEps);
    } catch (const std::exception& e) {
        poller.stop_and_get();
        std::cerr << "  [" << label << "] THREW: " << e.what() << "\n";
        R.threw = true;
        return R;
    }
    cudaDeviceSynchronize();
    R.latency = std::chrono::duration<double>(
                    std::chrono::system_clock::now() - t0).count();
    const std::size_t min_free = poller.stop_and_get();

    std::size_t free_post = 0;
    cudaMemGetInfo(&free_post, &total);
    R.peak_used  = (total - min_free)  / kGiB;
    R.after_used = (total - free_post) / kGiB;
    R.out_L = out.empty() ? 0 : out[0].coeff_modulus_size();

    auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
    AccStats agg;
    const std::size_t n = std::min(decoded.size(), ref.size());
    for (std::size_t i = 0; i < n; ++i) agg.update(decoded[i], ref[i]);
    R.cosine = agg.cosine();
    R.mae    = agg.mean_abs();
    R.mxe    = agg.max_abs;
    return R;
}

struct Dataset {
    const char* name;
    const char* x_npy;
    const char* gamma_npy;
    const char* beta_npy;
    const char* ref_npy;
    double cos_thr, mae_thr, mxe_thr;
};

bool load_vec3d(const std::string& path, std::vector<double>& out) {
    std::size_t b=0, s=0, h=0;
    out = io::load_npy_f64_3d(path, b, s, h);
    return (b == kBatch && s == kSeq && h == kHidden);
}

bool run_dataset(CkksContext& ctx, Bts& bts, const Dataset& ds,
                 RunResult& base, RunResult& drain) {
    std::cout << "\n==================== " << ds.name
              << " ====================\n";
    std::vector<double> X, ref, gamma, beta;
    try {
        if (!load_vec3d(std::string(kBertDir) + "/results/" + ds.x_npy, X)) {
            std::cerr << "  FAIL — input shape\n"; return false;
        }
        if (!load_vec3d(std::string(kBertDir) + "/results/" + ds.ref_npy, ref)) {
            std::cerr << "  FAIL — ref shape\n"; return false;
        }
        gamma = io::load_npy_f64(std::string(kBertDir) + "/weights/" + ds.gamma_npy).data;
        beta  = io::load_npy_f64(std::string(kBertDir) + "/weights/" + ds.beta_npy).data;
        if (gamma.size() != kHidden || beta.size() != kHidden) {
            std::cerr << "  FAIL — gamma/beta shape\n"; return false;
        }
    } catch (const std::exception& e) {
        std::cerr << "  FAIL — fixture load: " << e.what() << "\n"; return false;
    }

    Tensor ct_X = encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
    X.clear(); X.shrink_to_fit();
    modswitch_tensor_to_L(ctx, ct_X, kTargetL);
    std::cout << "  input encrypted at L=" << ct_X[0].coeff_modulus_size() << "\n";

    base  = run_one(ctx, bts, ct_X, gamma, beta, ref,
                    blocks::bert_ln_l16::bert_ln, "baseline bert_ln_l16");
    drain = run_one(ctx, bts, ct_X, gamma, beta, ref,
                    blocks::bert_ln_l16_drain::bert_ln, "drain  bert_ln_l16_drain");
    return true;
}

}  // namespace

bool run_ln_drain_ab_check() {
    disable_mempool_retention();

    std::cout << "[ln-drain-ab] constructing CkksContext + Bts ...\n";
    CkksContext ctx(CkksParams::default_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "  Bts setup = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();

    const std::vector<Dataset> datasets = {
        {"LN1 (ResAttn→LN1_out)", "ResAttn.npy", "LN1_gamma.npy",
         "LN1_beta.npy", "LN1_out.npy", 0.9999, 5e-3, 0.5},
        {"LN2 (ResFFN→LN2_out)", "ResFFN.npy", "LN2_gamma.npy",
         "LN2_beta.npy", "LN2_out.npy", 0.999, 5e-2, 0.5},
    };

    bool all_drain_pass = true;
    std::cout << std::fixed;
    for (const auto& ds : datasets) {
        RunResult base, drain;
        if (!run_dataset(ctx, bts, ds, base, drain)) {
            all_drain_pass = false;
            continue;
        }

        auto gate = [&](const RunResult& r) {
            return !r.threw && r.cosine >= ds.cos_thr
                && r.mae <= ds.mae_thr && r.mxe <= ds.mxe_thr;
        };
        const bool base_pass  = gate(base);
        const bool drain_pass = gate(drain);
        all_drain_pass = all_drain_pass && drain_pass;

        std::cout << "\n  ---- " << ds.name << " : results ----\n";
        std::cout << "  gate: cosine ≥ " << std::setprecision(4) << ds.cos_thr
                  << "  mean|err| ≤ " << ds.mae_thr
                  << "  max|err| ≤ " << ds.mxe_thr << "\n\n";
        std::cout << std::setprecision(6);
        std::cout << "  metric            baseline        drain(yours)\n";
        std::cout << "  out level         L=" << base.out_L
                  << "             L=" << drain.out_L << "\n";
        std::cout << "  cosine            " << std::setw(12) << base.cosine
                  << "    " << std::setw(12) << drain.cosine << "\n";
        std::cout << "  mean|err|         " << std::setw(12) << base.mae
                  << "    " << std::setw(12) << drain.mae << "\n";
        std::cout << "  max|err|          " << std::setw(12) << base.mxe
                  << "    " << std::setw(12) << drain.mxe << "\n";
        std::cout << std::setprecision(3);
        std::cout << "  latency (s)       " << std::setw(12) << base.latency
                  << "    " << std::setw(12) << drain.latency;
        if (base.latency > 0)
            std::cout << "   (" << std::setprecision(1)
                      << (100.0 * (base.latency - drain.latency) / base.latency)
                      << "% faster)" << std::setprecision(3);
        std::cout << "\n";
        std::cout << "  peak mem (GiB)    " << std::setw(12) << base.peak_used
                  << "    " << std::setw(12) << drain.peak_used;
        std::cout << "   (Δ " << std::setprecision(2)
                  << (drain.peak_used - base.peak_used) << " GiB)"
                  << std::setprecision(3) << "\n";
        std::cout << "  after mem (GiB)   " << std::setw(12) << base.after_used
                  << "    " << std::setw(12) << drain.after_used << "\n";
        std::cout << "  gate              "
                  << std::setw(12) << (base_pass ? "PASS" : "FAIL")
                  << "    " << std::setw(12) << (drain_pass ? "PASS" : "FAIL")
                  << "\n";
    }

    std::cout << "\n[ln-drain-ab] drain variant overall: "
              << (all_drain_pass ? "PASS (matches baseline gate on all datasets)"
                                 : "FAIL (drain misses gate on ≥1 dataset)")
              << "\n";
    return all_drain_pass;
}

}  // namespace obelisk

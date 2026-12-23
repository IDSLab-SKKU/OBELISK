#include "bts_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "phantom.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>

// Latency-census accessors (phantom-fhe-patch/src/evaluate.cu, env OBELISK_KS_CENSUS).
extern "C" int obelisk_ks_enabled();
extern "C" void obelisk_ks_reset();
extern "C" int obelisk_cat_n();
extern "C" double obelisk_cat_ms(int cat);
extern "C" unsigned long long obelisk_cat_count(int cat);
extern "C" int obelisk_ntt_enabled();
extern "C" double obelisk_ntt_ms();
extern "C" unsigned long long obelisk_ntt_count();

namespace obelisk {

namespace {

constexpr double kCosineThreshold     = 0.9999;
constexpr double kMeanAbsErrThreshold = 1e-2;

double cosine(const std::vector<double>& x, const std::vector<double>& y, std::size_t n) {
    double dot = 0, nx = 0, ny = 0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += x[i] * y[i];
        nx  += x[i] * x[i];
        ny  += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}

double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y, std::size_t n) {
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) s += std::abs(x[i] - y[i]);
    return s / static_cast<double>(n);
}

}  // namespace

bool run_bts_check() {
    // --- Setup ---
    CkksContext ctx(CkksParams::default_preset());
    const std::size_t slot_count   = ctx.slot_count();
    const std::size_t sparse_slots = ctx.params().sparse_slots;
    const double      scale        = ctx.params().scale;

    const double G = 1024.0 * 1024.0 * 1024.0;
    const std::size_t chain_primes  = ctx.params().coeff_modulus_bits.size();
    const std::size_t alpha         = ctx.params().special_modulus_size;
    const long        bts_total_lvl = BtsParams::default_preset().total_level;
    // Q primes (ciphertext modulus during boot) = chain - special = base + compute + boot.
    const std::size_t Q_primes = chain_primes - alpha;
    std::cout << "[bts_check] CKKS setup: slot_count=" << slot_count
              << " sparse_slots=" << sparse_slots
              << " scale=2^" << static_cast<int>(std::log2(scale)) << "\n";
    std::cout << "[bts_sweep] alpha=" << alpha
              << " chain_primes=" << chain_primes
              << " Q_primes=" << Q_primes
              << " total_level=" << bts_total_lvl
              << " remaining(L-1)=" << (bts_total_lvl - 14) << "\n";

    // Free/used before any heavy allocation (context already built).
    cudaDeviceSynchronize();
    { std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
      std::cout << "[bts_sweep] mem before keygen: used=" << (t - f) / G << " GiB\n"; }

    std::cout << "[bts_check] constructing Bts (heavy setup)...\n";
    Bts bts(ctx, BtsParams::default_preset());

    // Key memory: device used after all keygen (galois + relin + boot LT). This
    // is the α-dependent key footprint — the headline "BTS memory" metric.
    cudaDeviceSynchronize();
    double mem_after_keygen = 0.0;
    { std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
      mem_after_keygen = (t - f) / G;
      std::cout << "[bts_sweep] mem after keygen (keys+ctx): used=" << mem_after_keygen << " GiB\n"; }

    // --- Build a fresh ciphertext at the lowest level ---
    std::vector<double> sparse(sparse_slots, 0.0);
    {
        std::random_device rd;
        std::mt19937_64    rng(rd());
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (std::size_t i = 0; i < sparse_slots; ++i) sparse[i] = dist(rng);
    }

    std::vector<double> input(slot_count, 0.0);
    for (std::size_t i = 0; i < slot_count; ++i) input[i] = sparse[i % sparse_slots];

    PhantomPlaintext  pt;
    PhantomCiphertext ct;
    ctx.encoder().encode(ctx.context(), input, scale, pt);
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);

    const long total_level = BtsParams::default_preset().total_level;
    for (long i = 0; i < total_level; ++i) {
        mod_switch_to_next_inplace(ctx.context(), ct);
    }

    std::vector<double> before(slot_count, 0.0);
    ctx.secret_key().decrypt(ctx.context(), ct, pt);
    ctx.encoder().decode(ctx.context(), pt, before);

    // --- Run BTS (with apply-peak instrumentation) ---
    // Reset the mempool high-water so pool_res_high measures the transient boot
    // working set on top of the resident keys+ct (detpeak semantics).
    cudaMemPool_t pool = nullptr;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    { unsigned long long zero = 0;
      cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero);
      cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh,     &zero); }

    std::cout << "[bts_check] running BTS (warmup 3 + timed 12, median)...\n";
    for (int w = 0; w < 3; ++w) { PhantomCiphertext ci = ct; PhantomCiphertext rw = bts.apply(ci); cudaDeviceSynchronize(); }
    if (obelisk_ks_enabled()) obelisk_ks_reset();  // census covers timed reps only
    const int kRep = 12;
    std::vector<double> reps; reps.reserve(kRep);
    PhantomCiphertext rtn;
    for (int rep = 0; rep < kRep; ++rep) {
        PhantomCiphertext ci = ct;
        cudaDeviceSynchronize();
        auto t0 = std::chrono::system_clock::now();
        rtn = bts.apply(ci);
        cudaDeviceSynchronize();
        reps.push_back(std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count());
    }
    std::sort(reps.begin(), reps.end());
    const double per_bts_min = reps.front();
    std::chrono::duration<double> dt(reps[reps.size() / 2]);

    { unsigned long long rh = 0, uh = 0;
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &rh);
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,     &uh);
      std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
      std::cout << "[bts_sweep] apply peak: dev_used=" << (t - f) / G
                << " pool_res_high=" << rh / G
                << " pool_used_high=" << uh / G << " GiB\n"; }

    std::vector<double> after(slot_count, 0.0);
    ctx.secret_key().decrypt(ctx.context(), rtn, pt);
    ctx.encoder().decode(ctx.context(), pt, after);

    // --- Metrics ---
    const double cos = cosine(before, after, sparse_slots);
    const double mae = mean_abs_err(before, after, sparse_slots);

    std::cout << "[bts_check] elapsed:    " << dt.count() << " s\n"
              << "[bts_check] out level:  " << rtn.coeff_modulus_size() << "\n"
              << "[bts_check] cosine:     " << cos
              << "   (threshold >= " << kCosineThreshold << ")\n"
              << "[bts_check] mean |err|: " << mae
              << "   (threshold <= " << kMeanAbsErrThreshold << ")\n";

    const bool ok = (cos >= kCosineThreshold) && (mae <= kMeanAbsErrThreshold);
    std::cout << "[bts_check] " << (ok ? "PASS" : "FAIL") << "\n";

    // Per-category latency anatomy of the 12 timed boots (OBELISK_KS_CENSUS).
    if (obelisk_ks_enabled()) {
        static const char *cat_names[] = {"ks_bts", "ks_exbts", "mul_ct", "mul_pt",
                                          "rescale", "modswitch", "add"};
        const int ncat = obelisk_cat_n();
        double sum_ms = 0.0;
        for (int c = 0; c < ncat; ++c) sum_ms += obelisk_cat_ms(c);
        std::cout << "[bts_census] boots=" << kRep << " additive_total_ms=" << sum_ms
                  << " (" << sum_ms / kRep << " ms/boot)\n";
        for (int c = 0; c < ncat; ++c) {
            const double ms = obelisk_cat_ms(c);
            std::cout << "[bts_census] " << (c < 7 ? cat_names[c] : "?")
                      << " ms=" << ms << " count=" << obelisk_cat_count(c)
                      << " share=" << (sum_ms > 0 ? 100.0 * ms / sum_ms : 0.0) << "%\n";
        }
        if (obelisk_ntt_enabled())
            std::cout << "[bts_census] ntt_overlap ms=" << obelisk_ntt_ms()
                      << " count=" << obelisk_ntt_count() << " (nested, non-additive)\n";
    }

    // Machine-parseable one-liner for the α-L sweep driver.
    std::cout << "[bts_sweep] SUMMARY"
              << " alpha=" << alpha
              << " total_level=" << bts_total_lvl
              << " remaining=" << (bts_total_lvl - 14)
              << " Q_primes=" << Q_primes
              << " per_bts_s=" << dt.count()
              << " per_bts_min=" << per_bts_min
              << " keymem_gib=" << mem_after_keygen
              << " out_level=" << rtn.coeff_modulus_size()
              << " cos=" << cos
              << " " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace obelisk

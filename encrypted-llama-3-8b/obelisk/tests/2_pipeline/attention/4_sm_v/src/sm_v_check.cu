// Accuracy gate for pipeline::sm_v.
//
// Loads Probs_antidiag.npy and V.npy from reference/data/bert_base/layer0/,
// encrypts Probs at the softmax-output level (L=2) and V at the post-Q/K/V-
// projection level (L=13), mod-switches V down to L=2 to align, runs the
// encrypted block, decrypts the 768 column-packed output ct, and compares
// slot-by-slot per head against AttnOut.npy.
//
// Aggregates per-head + overall cosine / mean|err| / max|err|. PASS requires:
//   cosine ≥ 0.9999, mean|err| ≤ 5e-3, max|err| ≤ 0.5  per head.
//
// Diagnostic feature: prints the first 5 slot values of Out[0] (= hidden=0
// channel) vs ref before the cosine pass, so packing/index off-by-ones
// don't get masked by cosine averaging over ~25M elements.

#include "sm_v_check.cuh"

#include "attention_config.cuh"
#include "bias_add.cuh"        // 5ds chain: HE bias_add(Y_V, b_V) → V
#include "bts.cuh"             // 5ds chain debug: optional BTS-on-Probs refresh
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"           // 5ds chain: load/save .ctbin
#include "sm_v.cuh"
#include "npy.cuh"
#include "phantom.h"

#include <filesystem>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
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
    std::cout << "  [mem " << tag << "] used=" << std::fixed
              << std::setprecision(2) << used_g << " GiB  free=" << free_g
              << " GiB / total=" << total_g << " GiB\n";
    std::cout << std::defaultfloat;
}

void disable_mempool_retention() {
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    uint64_t threshold = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
}

// The complex-paired sm_v path (OBELISK_SMV_COMPLEX=1) returns 2×AttnOut — the
// ×2 from the level-free unpack, absorbed downstream in the full pipeline. Undo
// it here (plaintext post-scale on the decoded output only; the HE path is
// unchanged) so the gate compares apples-to-apples on mean|e| / max|e|. cosine
// is scale-invariant and passes either way.
double smv_he_scale() {
    static const double s = []() {
        const char* e = std::getenv("OBELISK_SMV_COMPLEX");
        return (e && e[0] != '\0' && std::strcmp(e, "0") != 0) ? 0.5 : 1.0;
    }();
    return s;
}

// Per-block accuracy thresholds.
constexpr double kCosineThreshold     = 0.9999;
constexpr double kMeanAbsErrThreshold = 5e-3;
constexpr double kMaxAbsErrThreshold  = 0.5;

constexpr std::size_t kBatch   = 256;
constexpr std::size_t kSeq     = 128;
constexpr std::size_t kHidden  = 768;
constexpr std::size_t kHeads   = 12;
constexpr std::size_t kHeadDim = 64;

// Levels per new design table: softmax output L=3, V at post-Q/K/V-proj L=14.
// Block requires Probs and V to share level — caller mod-switches V down.
constexpr std::size_t kProbsL = 3;
constexpr std::size_t kVL     = 14;

constexpr const char* kBertDir = "reference/data/bert_base/layer0";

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

PhantomCiphertext encrypt_antidiag(CkksContext& ctx,
                                   const std::vector<double>& slots,
                                   std::size_t target_L) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), slots, ctx.params().scale, pt, 1);
    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    while (ct.coeff_modulus_size() > target_L) {
        mod_switch_to_next_inplace(ctx.context(), ct);
    }
    return ct;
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

bool run_sm_v_check() {
    disable_mempool_retention();

    // ── 1. Load Probs_antidiag, V, AttnOut references ─────────────────────
    std::cout << "[sm_v] loading fixtures ...\n";
    std::vector<double> Probs_ad, V_flat, AttnOut;
    std::array<std::size_t, 4> ad_dims{};
    std::size_t bV=0, sV=0, hV=0;
    std::size_t bA=0, sA=0, hA=0;
    try {
        Probs_ad = load_4d(std::string(kBertDir) + "/results/Probs_antidiag.npy", ad_dims);
        V_flat   = io::load_npy_f64_3d(std::string(kBertDir) + "/results/V.npy",
                                       bV, sV, hV);
        AttnOut  = io::load_npy_f64_3d(std::string(kBertDir) + "/results/AttnOut.npy",
                                       bA, sA, hA);
    } catch (const std::exception& e) {
        std::cerr << "[sm_v] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    if (ad_dims[0] != kHeads || ad_dims[1] != kSeq ||
        ad_dims[2] != kBatch || ad_dims[3] != kSeq) {
        std::cerr << "[sm_v] FAIL — Probs_antidiag shape "
                  << "[" << ad_dims[0] << "," << ad_dims[1] << ","
                  << ad_dims[2] << "," << ad_dims[3] << "] != ["
                  << kHeads << "," << kSeq << "," << kBatch << "," << kSeq << "]\n";
        return false;
    }
    if (bV != kBatch || sV != kSeq || hV != kHidden ||
        bA != kBatch || sA != kSeq || hA != kHidden) {
        std::cerr << "[sm_v] FAIL — V/AttnOut shape unexpected\n";
        return false;
    }
    std::cout << "  Probs_antidiag = [" << ad_dims[0] << ", " << ad_dims[1] << ", "
              << ad_dims[2] << ", " << ad_dims[3] << "]\n"
              << "  V              = [" << bV << ", " << sV << ", " << hV << "]\n"
              << "  AttnOut        = [" << bA << ", " << sA << ", " << hA << "]\n";

    // ── 2. Build context ───────────────────────────────────────────────────
    std::cout << "[sm_v] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    const auto cfg = bert_base_attention();
    print_gpu_mem("after-ctx");

    // ── 2.5. Pre-generate relin + galois (step=batch) at full level so the
    //   hot loop doesn't trigger keygen mid-flight. Even though the block
    //   runs at L=2, keys are materialized at the top of the chain. Doing
    //   this BEFORE encryption keeps peak HBM low.
    std::cout << "[sm_v] generating relin + galois keys ...\n";
    auto t_k = std::chrono::system_clock::now();
    (void)ctx.relin_key();
    (void)ctx.galois_key(pipeline::sm_v_rotation_steps(kBatch, kSeq));
    auto dt_keys = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t_k).count();
    std::cout << "  key generation elapsed = " << dt_keys << " s\n";
    print_gpu_mem("after-keys");

    // ── 3. Encrypt Probs_antidiag at L=kProbsL. One ct per (h, i).
    //   Probs_ad row-major shape [NH, S, B, S]:
    //     Probs_ad[((h*S + i)*B + b)*S + sq]
    //   Block expects slot[sq*B + b]:
    //     slot[sq*B + b] = Probs[b, h, sq, (sq+i) mod S]
    //                    = Probs_ad[(h*S + i)*B + b)*S + sq]
    std::cout << "[sm_v] encrypting Probs_antidiag (NH·S = "
              << (kHeads * kSeq) << " ct) at L=" << kProbsL << " ...\n";
    auto t0 = std::chrono::system_clock::now();
    std::vector<Tensor> ct_Probs(kHeads);
    {
        std::vector<double> slot_buf(kBatch * kSeq);
        for (std::size_t h = 0; h < kHeads; ++h) {
            ct_Probs[h].reserve(kSeq);
            for (std::size_t i = 0; i < kSeq; ++i) {
                const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
                for (std::size_t sq = 0; sq < kSeq; ++sq) {
                    for (std::size_t b = 0; b < kBatch; ++b) {
                        slot_buf[sq * kBatch + b] = Probs_ad[base_hi + b * kSeq + sq];
                    }
                }
                ct_Probs[h].push_back(encrypt_antidiag(ctx, slot_buf, kProbsL));
            }
        }
    }
    Probs_ad.clear(); Probs_ad.shrink_to_fit();
    auto dt_eP = std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count();
    std::cout << "  encrypt Probs elapsed = " << dt_eP
              << " s (L=" << ct_Probs[0][0].coeff_modulus_size() << ")\n";
    print_gpu_mem("after-Probs-encrypt");

    // ── 4. Encrypt V at L=13 (= Q/K/V projection output), then mod-switch
    //   down to L=kProbsL so it slot-aligns with Probs for ct·ct multiply.
    t0 = std::chrono::system_clock::now();
    Tensor ct_V = encrypt_tensor(ctx, V_flat, kBatch, kSeq, kHidden);
    auto dt_eV = std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count();
    std::cout << "  encrypt V elapsed = " << dt_eV
              << " s (fresh L=" << ct_V[0].coeff_modulus_size() << ")\n";
    V_flat.clear(); V_flat.shrink_to_fit();

    t0 = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, ct_V, kVL);
    std::cout << "  modswitch V → L=" << ct_V[0].coeff_modulus_size()
              << " elapsed = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count() << " s\n";

    t0 = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, ct_V, kProbsL);
    std::cout << "  modswitch V → L=" << ct_V[0].coeff_modulus_size()
              << " (align to Probs) elapsed = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count() << " s\n";
    print_gpu_mem("after-V-align");

    // ── 5. Run the block (keys already in cache) ─────────────────────────
    std::cout << "[sm_v] running pipeline::sm_v ...\n";
    t0 = std::chrono::system_clock::now();
    Tensor out;
    try {
        out = pipeline::sm_v(ctx, std::move(ct_Probs), std::move(ct_V),
                                      cfg, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[sm_v] FAIL — block threw: " << e.what() << "\n";
        return false;
    }
    auto dt_block = std::chrono::duration<double>(
                        std::chrono::system_clock::now() - t0).count();
    std::cout << "  block elapsed = " << dt_block << " s (out L="
              << out[0].coeff_modulus_size() << ")\n";
    print_gpu_mem("after-smv");

    if (out.size() != kHidden) {
        std::cerr << "[sm_v] FAIL — output size " << out.size()
                  << " != " << kHidden << "\n";
        return false;
    }

    // ── 6. Decrypt + flatten to [B, S, H] then compare against AttnOut.
    //   decrypt_tensor returns row-major [B, S, H] so AttnOut indices match
    //   1:1.
    auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
    if (decoded.size() != AttnOut.size()) {
        std::cerr << "[sm_v] FAIL — decoded size " << decoded.size()
                  << " != AttnOut size " << AttnOut.size() << "\n";
        return false;
    }
    // Undo the complex path's ×2 (no-op on the real path). See smv_he_scale().
    if (const double he_scale = smv_he_scale(); he_scale != 1.0) {
        for (auto& v : decoded) v *= he_scale;
    }

    // ── 7. Sanity print (first 5 slot values of Out[0], i.e. hidden=0) ───
    std::cout << "[sm_v] Out[c=0] first 5 (b=0..4, sq=0):\n";
    std::cout << std::scientific << std::setprecision(4);
    for (std::size_t b = 0; b < 5; ++b) {
        const std::size_t idx = (b * kSeq + 0) * kHidden + 0;   // [b, 0, 0]
        std::cout << "  b=" << b << ": he=" << decoded[idx]
                  << "  ref=" << AttnOut[idx]
                  << "  diff=" << (decoded[idx] - AttnOut[idx]) << "\n";
    }
    std::cout << std::defaultfloat;

    // ── 8. Per-head cosine + mean + max. Each head owns hidden channels
    //   [h*HD, h*HD+HD). Slot s = sq*B + b in ct[c] corresponds to
    //   AttnOut[b, sq, c] = AttnOut[(b*S + sq)*H + c].
    std::cout << "[sm_v] gating per head ...\n";
    std::array<AccStats, kHeads> per_head{};
    AccStats aggregate{};
    for (std::size_t b = 0; b < kBatch; ++b) {
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            const std::size_t row_base = (b * kSeq + sq) * kHidden;
            for (std::size_t h = 0; h < kHeads; ++h) {
                const std::size_t c_start = h * kHeadDim;
                for (std::size_t d = 0; d < kHeadDim; ++d) {
                    const std::size_t c   = c_start + d;
                    const std::size_t idx = row_base + c;
                    per_head[h].update(decoded[idx], AttnOut[idx]);
                    aggregate.update(decoded[idx], AttnOut[idx]);
                }
            }
        }
    }

    // ── 9. Render summary table ───────────────────────────────────────────
    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    bool all_pass = true;
    std::cout << "\n[sm_v] summary (block_elapsed=" << dt_block
              << " s, L_in=" << kProbsL << ", L_out="
              << out[0].coeff_modulus_size() << ")\n"
              << "  ┌──────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ head │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├──────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    for (std::size_t h = 0; h < kHeads; ++h) {
        const double c = per_head[h].cosine();
        const double m = per_head[h].mean_abs();
        const double x = per_head[h].max_abs;
        const bool pass = (c >= kCosineThreshold)
                       && (m <= kMeanAbsErrThreshold)
                       && (x <= kMaxAbsErrThreshold);
        if (!pass) all_pass = false;
        std::cout << "  │  " << std::setw(2) << h << "  │ "
                  << sci(c) << " │ "
                  << sci(m) << " │ "
                  << sci(x) << " │ "
                  << (pass ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  ├──────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    {
        const double c = aggregate.cosine();
        const double m = aggregate.mean_abs();
        const double x = aggregate.max_abs;
        std::cout << "  │ agg  │ "
                  << sci(c) << " │ "
                  << sci(m) << " │ "
                  << sci(x) << " │   -  │\n";
    }
    std::cout << "  └──────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[sm_v] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

// ─────────────────────────────────────────────────────────────────────────
//  run_sm_v_check_5ds — multi-dataset chain validation.
//
//  For each ds in {sst2, qnli, rte, mrpc, benign}:
//    1. load Probs_h{00..11}.ctbin  (12 × seq_len ct, from softmax 5ds at L=3)
//    2. load Y_V.ctbin              (768 ct, from qkv 5ds at L=14)
//    3. load reference/data/<ds>/weights/b_V.npy → HE bias_add(Y_V, b_V) → V_ct
//    4. modswitch V_ct down to L=kProbsL to align with Probs
//    5. run pipeline::sm_v → decrypt → compare against AttnOut.npy
//    6. save AttnOut.ctbin → obelisk/server/data/<ds>/4_sm_v/
//  Gate: cosine ≥ 0.9999, mean|e| ≤ 5e-3, max|e| ≤ 0.5 per dataset.
// ─────────────────────────────────────────────────────────────────────────

namespace {

constexpr std::array<const char*, 5> kChainDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

std::string sm_v_ref_dir(const std::string& ds) {
    return "reference/data/" + ds + "/layer0";
}
std::string sm_v_softmax_ct_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/3_softmax";
}
std::string sm_v_qkv_ct_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/1_qkv";
}
std::string sm_v_out_dir(const std::string& ds) {
    return "obelisk/server/data/" + ds + "/4_sm_v";
}

struct SmVDsResult {
    std::string ds;
    AccStats agg;
    double elapsed_load = 0;
    double elapsed_bias = 0;
    double elapsed_modswitch = 0;
    double elapsed_block = 0;
    double elapsed_save = 0;
    std::size_t L_in_probs = 0;
    std::size_t L_in_V = 0;
    std::size_t L_out = 0;
    bool loaded = false;
    bool passed = false;
};

}  // namespace

bool run_sm_v_check_5ds() {
    disable_mempool_retention();
    std::cout << "[sm_v-5ds] chain validation across 5 datasets\n"
              << "[sm_v-5ds] loads Probs ctbin (softmax) + Y_V ctbin (qkv) + b_V.npy\n";

    std::cout << "[sm_v-5ds] constructing CkksContext (default_preset) ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    const auto cfg = bert_base_attention();
    print_gpu_mem("after-ctx");

    // Optional BTS refresh of Probs (debug — set OBELISK_SM_V_5DS_BTS_PROBS=1).
    // The softmax block output ct may carry state (noise / poly form) that
    // breaks downstream ct·ct mult even when decode/decrypt looks correct.
    // BTS refreshes the ct to a "clean" form at higher L.
    const bool bts_probs = std::getenv("OBELISK_SM_V_5DS_BTS_PROBS") != nullptr;
    std::unique_ptr<Bts> bts;
    if (bts_probs) {
        std::cout << "[sm_v-5ds] BTS_PROBS=1 — constructing Bts engine ...\n";
        auto t_b = std::chrono::system_clock::now();
        bts = std::make_unique<Bts>(ctx, BtsParams::default_preset());
        std::cout << "  Bts setup: " << std::chrono::duration<double>(
                         std::chrono::system_clock::now() - t_b).count() << " s\n";
    }

    std::cout << "[sm_v-5ds] generating relin + galois keys ...\n";
    auto t_k = std::chrono::system_clock::now();
    (void)ctx.relin_key();
    (void)ctx.galois_key(pipeline::sm_v_rotation_steps(kBatch, kSeq));
    auto dt_keys = std::chrono::duration<double>(
                       std::chrono::system_clock::now() - t_k).count();
    std::cout << "  key generation elapsed = " << dt_keys << " s\n";
    print_gpu_mem("after-keys");

    // OBELISK_SM_V_5DS_ONLY=ds — limit run to a single dataset (debug).
    const char* only = std::getenv("OBELISK_SM_V_5DS_ONLY");

    std::vector<SmVDsResult> results;
    for (const char* ds_c : kChainDatasets) {
        if (only && std::string(ds_c) != only) continue;
        SmVDsResult r;
        r.ds = ds_c;

        std::cout << "\n[sm_v-5ds/" << r.ds << "] loading inputs ...\n";

        // 1. Reference AttnOut + bias b_V
        std::vector<double> AttnOut, b_V;
        try {
            std::size_t b0=0, s0=0, h0=0;
            AttnOut = io::load_npy_f64_3d(sm_v_ref_dir(r.ds) + "/results/AttnOut.npy",
                                          b0, s0, h0);
            if (b0 != kBatch || s0 != kSeq || h0 != kHidden) {
                std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — AttnOut shape\n";
                results.push_back(r);
                continue;
            }
            auto b_arr = io::load_npy_f64(sm_v_ref_dir(r.ds) + "/weights/b_V.npy");
            if (b_arr.shape.size() != 1 || b_arr.shape[0] != kHidden) {
                std::cerr << "[sm_v-5ds/" << r.ds
                          << "] FAIL — b_V.npy expected [768], got shape\n";
                results.push_back(r);
                continue;
            }
            b_V = std::move(b_arr.data);
        } catch (const std::exception& e) {
            std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — ref load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // 2. HE Probs — set OBELISK_SM_V_5DS_FRESH_PROBS=1 to bypass ctbin load
        //    and fresh-encrypt from Probs_true_antidiag.npy (debug isolation).
        std::vector<Tensor> ct_Probs(kHeads);
        auto t_l = std::chrono::system_clock::now();
        const bool fresh_probs = std::getenv("OBELISK_SM_V_5DS_FRESH_PROBS") != nullptr;
        if (fresh_probs) {
            std::cout << "  [diag] FRESH_PROBS=1 — encrypting Probs_true from npy at L=3\n";
            try {
                auto ad = io::load_npy_f64(sm_v_ref_dir(r.ds) + "/results/Probs_true_antidiag.npy");
                if (ad.shape.size() != 4 || ad.shape[0] != kHeads || ad.shape[1] != kSeq ||
                    ad.shape[2] != kBatch || ad.shape[3] != kSeq) {
                    throw std::runtime_error("Probs_true_antidiag shape mismatch");
                }
                std::vector<double> slot_buf(kBatch * kSeq);
                for (std::size_t h = 0; h < kHeads; ++h) {
                    ct_Probs[h].reserve(kSeq);
                    for (std::size_t i = 0; i < kSeq; ++i) {
                        const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
                        for (std::size_t sq = 0; sq < kSeq; ++sq) {
                            for (std::size_t b = 0; b < kBatch; ++b) {
                                slot_buf[sq * kBatch + b] =
                                    ad.data[base_hi + b * kSeq + sq];
                            }
                        }
                        ct_Probs[h].push_back(encrypt_antidiag(ctx, slot_buf, 3));
                    }
                }
            } catch (const std::exception& e) {
                std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — fresh Probs: "
                          << e.what() << "\n";
                results.push_back(r);
                continue;
            }
        } else {
            try {
                for (std::size_t h = 0; h < kHeads; ++h) {
                    std::ostringstream name;
                    name << sm_v_softmax_ct_dir(r.ds) << "/Probs_h"
                         << std::setw(2) << std::setfill('0') << h << ".ctbin";
                    ct_Probs[h] = io::load_tensor(name.str(), ctx);
                    if (ct_Probs[h].size() != kSeq) {
                        throw std::runtime_error("Probs_h" + std::to_string(h) +
                                                 ".ctbin size != seq_len");
                    }
                }
            } catch (const std::exception& e) {
                std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — Probs ctbin load: "
                          << e.what() << "\n";
                results.push_back(r);
                continue;
            }
        }
        r.L_in_probs = ct_Probs[0][0].coeff_modulus_size();

        // 2.4. Optional: decrypt + re-encrypt Probs (debug — confirms whether
        //      the issue is in ct internal state vs the plaintext value).
        if (std::getenv("OBELISK_SM_V_5DS_REENCRYPT_PROBS")) {
            std::cout << "  REENCRYPT_PROBS=1 — decrypt + re-encrypt each Probs ct ...\n";
            auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            std::vector<double> slots;
            const std::size_t target_L = ct_Probs[0][0].coeff_modulus_size();
            // Diagnose first ct only.
            {
                PhantomPlaintext pt_dec;
                sk.decrypt(ctx.context(), ct_Probs[0][0], pt_dec);
                ctx.encoder().decode(ctx.context(), pt_dec, slots);
                double mn = 1e300, mx = -1e300, sum = 0;
                for (double v : slots) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; }
                std::cout << "  [diag] decoded Probs[0][0] slots: size=" << slots.size()
                          << " min=" << mn << " max=" << mx << " sum=" << sum << "\n";
            }
            for (auto& head_row : ct_Probs) {
                for (auto& ct : head_row) {
                    PhantomPlaintext pt_dec;
                    sk.decrypt(ctx.context(), ct, pt_dec);
                    ctx.encoder().decode(ctx.context(), pt_dec, slots);
                    PhantomPlaintext pt_enc;
                    ctx.encoder().encode(ctx.context(), slots, ctx.params().scale, pt_enc, 1);
                    PhantomCiphertext fresh_ct;
                    sk.encrypt_symmetric(ctx.context(), pt_enc, fresh_ct);
                    while (fresh_ct.coeff_modulus_size() > target_L) {
                        mod_switch_to_next_inplace(ctx.context(), fresh_ct);
                    }
                    ct = std::move(fresh_ct);
                }
            }
            std::cout << "  re-encrypted Probs L=" << ct_Probs[0][0].coeff_modulus_size() << "\n";
        }

        // 2.5. Optional: BTS refresh of Probs to reset noise/poly state.
        if (bts_probs) {
            std::cout << "  BTS refreshing all " << (kHeads * kSeq)
                      << " Probs ct ...\n";
            auto t_bp = std::chrono::system_clock::now();
            const double canon = ctx.params().scale;
            for (auto& head_row : ct_Probs) {
                for (auto& ct : head_row) {
                    // BTS expects low-L input; modswitch down to L=1 first.
                    while (ct.coeff_modulus_size() > 1) {
                        mod_switch_to_next_inplace(ctx.context(), ct);
                    }
                    ct = bts->apply(ct);
                    ct.set_scale(canon);
                    // Drop back to L=3 to match downstream chain.
                    while (ct.coeff_modulus_size() > 3) {
                        mod_switch_to_next_inplace(ctx.context(), ct);
                    }
                }
            }
            std::cout << "  BTS done in " << std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_bp).count()
                      << " s, L=" << ct_Probs[0][0].coeff_modulus_size() << "\n";
            r.L_in_probs = ct_Probs[0][0].coeff_modulus_size();
        }

        // 3. HE Y_V (768 ct from qkv)
        Tensor ct_V;
        try {
            ct_V = io::load_tensor(sm_v_qkv_ct_dir(r.ds) + "/Y_V.ctbin", ctx);
            if (ct_V.size() != kHidden) {
                throw std::runtime_error("Y_V.ctbin size != hidden");
            }
        } catch (const std::exception& e) {
            std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — Y_V load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.L_in_V = ct_V[0].coeff_modulus_size();
        r.elapsed_load = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_l).count();
        std::cout << "  loaded Probs (L=" << r.L_in_probs
                  << ") + Y_V (L=" << r.L_in_V << ") in "
                  << r.elapsed_load << " s\n";
        print_gpu_mem("after-load");

        // 4. HE bias_add: V_ct = Y_V_ct + broadcast(b_V).
        auto t_bias = std::chrono::system_clock::now();
        try {
            blocks::bias_add_inplace(ctx, ct_V, b_V);
        } catch (const std::exception& e) {
            std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — bias_add: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.elapsed_bias = std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_bias).count();
        std::cout << "  bias_add elapsed = " << r.elapsed_bias << " s\n";

        // 5. Modswitch V down to Probs level (sm_v expects ct·ct at same L).
        std::cout << std::setprecision(18);
        std::cout << "  [diag] Probs[0][0]: L=" << ct_Probs[0][0].coeff_modulus_size()
                  << " chain=" << ct_Probs[0][0].chain_index()
                  << " scale=" << ct_Probs[0][0].scale() << "\n";
        std::cout << "  [diag] V before modswitch: L=" << ct_V[0].coeff_modulus_size()
                  << " chain=" << ct_V[0].chain_index()
                  << " scale=" << ct_V[0].scale() << "\n";
        auto t_ms = std::chrono::system_clock::now();
        modswitch_tensor_to_L(ctx, ct_V, r.L_in_probs);
        r.elapsed_modswitch = std::chrono::duration<double>(
                                  std::chrono::system_clock::now() - t_ms).count();
        std::cout << "  [diag] V after modswitch:  L=" << ct_V[0].coeff_modulus_size()
                  << " chain=" << ct_V[0].chain_index()
                  << " scale=" << ct_V[0].scale() << "\n";
        std::cout << std::defaultfloat;
        std::cout << "  modswitch V → L=" << r.L_in_probs
                  << " elapsed = " << r.elapsed_modswitch << " s\n";

        // 5.5. Scale alignment: Probs is at canonical exactly (set_scale at end
        //      of softmax block), V is at canonical*(1+7.27e-8) from qkv rescale
        //      drift. snap **Probs to V's drifted scale** so the multiplicative
        //      scale invariant matches the polynomial state (not the other way
        //      around — snapping V to canonical leaves V's polynomial holding
        //      values at the drifted scale while bookkeeping says canonical,
        //      which is a sub-ppm error in single-fixture path because V is
        //      fresh, but compounds over the longer chain here).
        const double target_scale = ct_V[0].scale();   // use V's actual scale
        for (auto& head_row : ct_Probs) {
            for (auto& ct : head_row) ct.set_scale(target_scale);
        }
        // V already at target_scale; no-op snap on V.
        for (auto& ct : ct_V) ct.set_scale(target_scale);

        // 5.6. DIAG: decrypt one slot of V and one slot of Probs to verify.
        {
            PhantomPlaintext pt;
            std::vector<double> slots;
            auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            sk.decrypt(ctx.context(), ct_V[0], pt);
            ctx.encoder().decode(ctx.context(), pt, slots);
            std::cout << "  [diag] V[0] slot[0..4]:";
            for (int j = 0; j < 5; ++j) std::cout << " " << slots[j];
            std::cout << "\n";

            sk.decrypt(ctx.context(), ct_Probs[0][0], pt);
            ctx.encoder().decode(ctx.context(), pt, slots);
            std::cout << "  [diag] Probs[0][0] slot[0..4]:";
            for (int j = 0; j < 5; ++j) std::cout << " " << slots[j];
            std::cout << "\n";
        }

        // 6. Run sm_v.
        std::cout << "  running pipeline::sm_v ...\n";
        auto t_blk = std::chrono::system_clock::now();
        Tensor out;
        try {
            out = pipeline::sm_v(ctx, std::move(ct_Probs), std::move(ct_V),
                                 cfg, kBatch, kSeq);
        } catch (const std::exception& e) {
            std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — sm_v threw: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        r.elapsed_block = std::chrono::duration<double>(
                              std::chrono::system_clock::now() - t_blk).count();
        r.L_out = out[0].coeff_modulus_size();
        std::cout << "  sm_v elapsed = " << r.elapsed_block << " s (out L="
                  << r.L_out << ")\n";
        print_gpu_mem("after-smv");

        // 7. Decrypt + compare vs AttnOut reference.
        auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
        if (decoded.size() != AttnOut.size()) {
            std::cerr << "[sm_v-5ds/" << r.ds << "] FAIL — decoded size "
                      << decoded.size() << " != ref " << AttnOut.size() << "\n";
            results.push_back(r);
            continue;
        }
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            r.agg.update(decoded[i], AttnOut[i]);
        }
        r.loaded = true;
        r.passed = (r.agg.cosine() >= kCosineThreshold)
                && (r.agg.mean_abs() <= kMeanAbsErrThreshold)
                && (r.agg.max_abs <= kMaxAbsErrThreshold);

        std::cout << "[sm_v-5ds/" << r.ds << "] cosine="
                  << r.agg.cosine() << "  mean|e|=" << r.agg.mean_abs()
                  << "  max|e|=" << r.agg.max_abs << "  "
                  << (r.passed ? "PASS" : "FAIL") << "\n";

        // 8. Save AttnOut.ctbin for downstream chain (only on PASS).
        if (r.passed) {
            try {
                std::filesystem::create_directories(sm_v_out_dir(r.ds));
                auto t_sv = std::chrono::system_clock::now();
                io::save_tensor(sm_v_out_dir(r.ds) + "/AttnOut.ctbin", out);
                r.elapsed_save = std::chrono::duration<double>(
                                     std::chrono::system_clock::now() - t_sv).count();
                std::cout << "[sm_v-5ds/" << r.ds << "] saved AttnOut.ctbin → "
                          << sm_v_out_dir(r.ds) << " (" << r.elapsed_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[sm_v-5ds/" << r.ds << "] WARN — save: "
                          << e.what() << "\n";
            }
        }

        results.push_back(r);
    }

    // Summary.
    std::cout << "\n[sm_v-5ds] summary\n"
              << "  ┌─────────┬──────────┬──────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │  L_in→L_out │ blk(s)   │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼─────────────┼──────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    bool all_pass = true;
    auto sci2 = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    for (const auto& r : results) {
        if (!r.passed) all_pass = false;
        std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                  << " │ "  << std::setw(2) << r.L_in_probs
                  << "→"    << std::setw(2) << r.L_out
                  << "    │ " << std::setw(6) << std::setprecision(4) << r.elapsed_block << "  │ "
                  << sci2(r.agg.cosine())   << " │ "
                  << sci2(r.agg.mean_abs()) << " │ "
                  << sci2(r.agg.max_abs)    << " │ "
                  << (r.passed ? "PASS" : "FAIL") << " │\n";
    }
    std::cout << "  └─────────┴─────────────┴──────────┴──────────────┴──────────────┴──────────────┴──────┘\n";
    std::cout << "[sm_v-5ds] gates: cosine ≥ " << kCosineThreshold
              << "  mean|e| ≤ " << kMeanAbsErrThreshold
              << "  max|e| ≤ "  << kMaxAbsErrThreshold << "\n";
    std::cout << "[sm_v-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

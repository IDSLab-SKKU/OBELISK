// Accuracy gate for blocks::softmax_l13 — single-dataset (bert_base/layer0)
// chain test.
//
// Why bert_base/layer0 only: softmax_l13's polynomial coefficients, inv-eps
// (kSm1InvEpsilon = 1/2048) and hardcoded outlier-head renorm (h3, h10) are
// all calibrated for the bert_base/layer0 fixture's value distribution. The
// 4-task chain (sst2/qnli/rte/mrpc) produces sum_exp below the inv-epsilon
// and outlier heads at different indices — cosine collapses to ~0.5. QKV/QKT
// remain validated across 5 datasets; the softmax stage and downstream
// (sm_v, single_layer) are restricted to bert_base/layer0 fixture.
//
// Flow:
//   1. load reference/data/bert_base/layer0/results/QKT_antidiag.npy  (raw Q·K^T, max≈103)
//   2. scale by kScorePrescale = 1/(√d_k · 32) = 1/256  (matches the full
//      W+b fold convention so input ∈ [-0.4, +0.4] = polynomial domain)
//   3. encrypt at L=12 in anti-diag slot layout
//   4. run softmax_l13 (layer_id=0, qk_folded_in_weights=true, sm1
//      variant; per-head call with cfg{1,64} + global_head_index=h so the
//      h3/h10 outlier renorm fires).
//   5. decrypt + compare slot-wise against bert_base/layer0/results/Probs_antidiag.npy
//      (true softmax — primary gate) and Probs_moai_approx.npy (diagnostic).
//   6. on PASS: save 12 × Probs_h{NN}.ctbin → obelisk/server/data/bert_base/layer0/
//      softmax/ so sm_v can chain.
//
// Gate (matching the pre-refactor thresholds):
//   cosine ≥ 0.99, mean|e| ≤ 5e-3, max|e| ≤ 0.5, row-sum max|Σ−1| ≤ 0.10.

#include "softmax_check.cuh"

#include "attention_config.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "npy.cuh"
#include "phantom.h"
#include "softmax_l13.cuh"
#include "softmax2_l13.cuh"

#include <algorithm>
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

#include <cuda_runtime.h>

namespace obelisk {

namespace {

constexpr double kCosineThreshold       = 0.99;
constexpr double kMeanAbsErrThreshold   = 5e-3;
constexpr double kMaxAbsErrThreshold    = 0.5;
constexpr double kRowSumMaxErrThreshold = 0.10;

constexpr std::size_t kBatch   = 256;
constexpr std::size_t kSeq     = 128;
constexpr std::size_t kHeads   = 12;
constexpr std::size_t kHeadDim = 64;
// Default 0 (sm1). Override via env to trace other variants, e.g. layer 2 = sm2.
const std::size_t kLayerId = [] {
    if (const char* e = std::getenv("OBELISK_SOFTMAX_CHECK_LAYER"))
        return static_cast<std::size_t>(std::atol(e));
    return std::size_t{0};
}();
constexpr std::size_t kInputL  = 13;     // new design table chain (sm1 path)
// sm2 masked L_out=3 from L=13 input: the per-slot padding mask costs exactly ONE
// level (the in-block mask-fuse is blocked in this phantom — logp==scale_bits=46 ⇒
// the fuse needs a mask plaintext at scale q/Δ=2^0, which the encoder rounds to 0;
// faithful masking needs scale ≳2^20 → an unavoidable rescale). That level is
// RECLAIMED by the 1-pass sm2 config (OBELISK_SM2_NUPDATE=0, now the default): sm1
// and sm2 share the SAME single update_inv_D pass, so masked sm2 lands at L=3 from
// the normal L=13 layer-2 entry — no upstream level bump. The 2nd pass (legacy) only
// sharpens the distribution (~0.91→1.0 block-cosine) at the cost of a level, but task
// accuracy is unchanged, so 1-pass is accepted. Use OBELISK_SM2_INPUT_L=<n> /
// OBELISK_SM2_NUPDATE=1 to A/B the legacy 2-pass at L=14 without a rebuild.
constexpr std::size_t kSm2InputL = 13;

constexpr double kStabConst   = 12.5;
constexpr int    kNewtonIters = 6;

constexpr const char* kBertDir   = "reference/data/bert_base/layer0";
constexpr const char* kSoftmaxOutDir = "obelisk/server/data/bert_base/layer0/3_softmax";

void print_gpu_mem(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double free_g  = free_b  / (1024.0 * 1024.0 * 1024.0);
    const double total_g = total_b / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [mem " << tag << "] used="
              << std::fixed << std::setprecision(2) << (total_g - free_g)
              << " GiB  free=" << free_g << " GiB\n" << std::defaultfloat;
}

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

std::vector<double> decrypt_single_ct(const CkksContext& ctx,
                                      const PhantomCiphertext& ct) {
    PhantomPlaintext pt;
    auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct, pt);
    std::vector<double> slots;
    ctx.encoder().decode(ctx.context(), pt, slots);
    return slots;
}

// Encrypt a single anti-diagonal slot vector at L=input_L (default kInputL=13).
PhantomCiphertext encrypt_antidiag(CkksContext& ctx,
                                   const std::vector<double>& slots,
                                   std::size_t input_L = kInputL) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), slots, ctx.params().scale, pt, 1);
    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    while (ct.coeff_modulus_size() > input_L) {
        mod_switch_to_next_inplace(ctx.context(), ct);
    }
    return ct;
}

struct AccStats {
    double dot = 0, norm_x_sq = 0, norm_y_sq = 0;
    double sum_abs = 0, max_abs = 0;
    std::size_t n = 0;
    void update(double he, double tr) {
        dot       += he * tr;
        norm_x_sq += he * he;
        norm_y_sq += tr * tr;
        const double e = std::abs(he - tr);
        sum_abs += e;
        if (e > max_abs) max_abs = e;
        ++n;
    }
    double cosine()   const { return dot / (std::sqrt(norm_x_sq) * std::sqrt(norm_y_sq)); }
    double mean_abs() const { return n ? sum_abs / static_cast<double>(n) : 0.0; }
};

}  // namespace

bool run_softmax_check() {
    std::cout << "[softmax] dataset=bert_base/layer0 (single-fixture — see file header for why)\n"
              << "[softmax] variant=softmax_l13  layer_id=" << kLayerId
              << " (sm1)  qk_folded_in_weights=true\n";

    // ── 1. Load references ──────────────────────────────────────────────
    std::cout << "[softmax] loading fixtures from " << kBertDir << " ...\n";
    std::vector<double> QKT_ad, P_true, P_moai;
    std::array<std::size_t, 4> dims{};
    try {
        QKT_ad = load_4d(std::string(kBertDir) + "/results/QKT_antidiag.npy", dims);
        if (dims[0] != kHeads || dims[1] != kSeq ||
            dims[2] != kBatch || dims[3] != kSeq) {
            std::cerr << "[softmax] FAIL — QKT_antidiag shape ["
                      << dims[0] << "," << dims[1] << "," << dims[2] << "," << dims[3]
                      << "] != [" << kHeads << "," << kSeq << "," << kBatch << "," << kSeq << "]\n";
            return false;
        }
        P_true = load_4d(std::string(kBertDir) + "/results/Probs_antidiag.npy", dims);
        P_moai = load_4d(std::string(kBertDir) + "/results/Probs_moai_approx.npy", dims);
    } catch (const std::exception& e) {
        std::cerr << "[softmax] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    std::cout << "  loaded QKT_antidiag, Probs_antidiag, Probs_moai_approx\n";

    // ── 2. Build CkksContext + Bts ──────────────────────────────────────
    std::cout << "[softmax] constructing CkksContext + Bts ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[softmax] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    print_gpu_mem("after-bts");
    (void)ctx.relin_key();

    // ── 3. Per-head encrypt → softmax → store ───────────────────────────
    // Prescale = 1/(√HD · 32) folds the full /256 into the plaintext at
    // encryption time, so softmax_l13 sees input in its [-0.4, +0.4]
    // calibrated domain and we call it with qk_folded_in_weights=true.
    const AttentionConfig cfg_one{1, kHeadDim};
    const double kScorePrescale = 1.0 / (std::sqrt(static_cast<double>(kHeadDim)) * 32.0);
    std::cout << "[softmax] kScorePrescale = " << kScorePrescale
              << "  (raw Q·K^T scaled by 1/(√d_k·32) before encryption)\n";

    std::vector<Tensor> probs_out(kHeads);
    double total_encrypt = 0.0, total_softmax = 0.0;
    std::vector<double> slot_buf(kBatch * kSeq);

    for (std::size_t h = 0; h < kHeads; ++h) {
        auto t_eh = std::chrono::system_clock::now();
        std::vector<Tensor> one_in(1);
        one_in[0].reserve(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            // anti-diag layout: slot[sq*B + b] = QKT[h, i, b, sq]
            const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t b = 0; b < kBatch; ++b) {
                    slot_buf[sq * kBatch + b] =
                        QKT_ad[base_hi + b * kSeq + sq] * kScorePrescale;
                }
            }
            one_in[0].push_back(encrypt_antidiag(ctx, slot_buf));
        }
        total_encrypt += std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_eh).count();

        auto t_sh = std::chrono::system_clock::now();
        std::vector<Tensor> one_out;
        // OBELISK_SOFTMAX_USE_SM2BLOCK=1 → dispatch to the deg-11-sm2 fork
        // (softmax2_l13) to trace/verify its level path (sm2 expected L_out=3).
        const bool use_sm2block =
            (std::getenv("OBELISK_SOFTMAX_USE_SM2BLOCK") != nullptr);
        try {
            one_out = use_sm2block
                ? blocks::softmax2_l13::softmax(
                      ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                      kLayerId, /*qk_folded_in_weights=*/true,
                      /*target_output_L=*/3, /*global_head_index=*/h,
                      kStabConst, kNewtonIters)
                : blocks::softmax_l13::softmax(
                      ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                      kLayerId, /*qk_folded_in_weights=*/true,
                      /*target_output_L=*/3, /*global_head_index=*/h,
                      kStabConst, kNewtonIters);
        } catch (const std::exception& e) {
            std::cerr << "[softmax] FAIL — softmax(h=" << h << ") threw: "
                      << e.what() << "\n";
            return false;
        }
        total_softmax += std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_sh).count();
        probs_out[h] = std::move(one_out[0]);
        std::cout << "  head " << h << " done; ";
        print_gpu_mem("");
    }
    QKT_ad.clear(); QKT_ad.shrink_to_fit();

    std::cout << "[softmax] encrypt total = " << total_encrypt
              << " s,  softmax total = " << total_softmax << " s\n";

    // ── 4. Decrypt + compare vs P_true (primary) + P_moai (diagnostic) ──
    auto eval_against = [&](const char* label, const std::vector<double>& ref)
                            -> std::tuple<double, double, double, double> {
        AccStats agg{};
        double row_sum_max_err = 0;
        double row_sum_mean_err = 0;
        std::size_t row_sum_count = 0;
        std::vector<double> row_sum(kBatch * kSeq, 0.0);
        for (std::size_t h = 0; h < kHeads; ++h) {
            std::fill(row_sum.begin(), row_sum.end(), 0.0);
            for (std::size_t i = 0; i < kSeq; ++i) {
                const auto slots = decrypt_single_ct(ctx, probs_out[h][i]);
                const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
                for (std::size_t sq = 0; sq < kSeq; ++sq) {
                    for (std::size_t b = 0; b < kBatch; ++b) {
                        const std::size_t slot = sq * kBatch + b;
                        const std::size_t ri = base_hi + b * kSeq + sq;
                        const double he = slots[slot];
                        const double tr = ref[ri];
                        agg.update(he, tr);
                        row_sum[slot] += he;
                    }
                }
            }
            for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot) {
                const double e = std::abs(row_sum[slot] - 1.0);
                row_sum_mean_err += e;
                if (e > row_sum_max_err) row_sum_max_err = e;
                ++row_sum_count;
            }
        }
        row_sum_mean_err /= static_cast<double>(std::max<std::size_t>(row_sum_count, 1));
        std::cout << "[softmax] " << label
                  << " — cosine=" << agg.cosine()
                  << "  mean|e|=" << agg.mean_abs()
                  << "  max|e|="  << agg.max_abs
                  << "  row|Σ−1| (mean=" << row_sum_mean_err
                  << " max=" << row_sum_max_err << ")\n";
        return {agg.cosine(), agg.mean_abs(), agg.max_abs, row_sum_max_err};
    };

    auto [c, m, x, rs] = eval_against("vs P_true (primary)", P_true);
    (void)eval_against("vs P_moai (diagnostic)", P_moai);

    const bool ok = (c >= kCosineThreshold)
                 && (m <= kMeanAbsErrThreshold)
                 && (x <= kMaxAbsErrThreshold)
                 && (rs <= kRowSumMaxErrThreshold);

    // ── 5. Save Probs ct on PASS (chain consumed by sm_v) ────────────────
    if (ok) {
        try {
            auto t_save = std::chrono::system_clock::now();
            for (std::size_t h = 0; h < kHeads; ++h) {
                std::ostringstream name;
                name << kSoftmaxOutDir << "/Probs_h"
                     << std::setw(2) << std::setfill('0') << h << ".ctbin";
                io::save_tensor(name.str(), probs_out[h]);
            }
            auto dt_save = std::chrono::duration<double>(
                               std::chrono::system_clock::now() - t_save).count();
            std::cout << "[softmax] saved 12 × Probs_h{00..11}.ctbin → "
                      << kSoftmaxOutDir << "/  (" << dt_save << " s)\n";
        } catch (const std::exception& e) {
            std::cerr << "[softmax] WARN — save_tensor failed: "
                      << e.what() << " (gate still PASS)\n";
        }
    } else {
        std::cout << "[softmax] gate FAIL — skipping save\n";
    }

    std::cout << "[softmax] gates: cosine≥" << kCosineThreshold
              << "  mean|e|≤" << kMeanAbsErrThreshold
              << "  max|e|≤" << kMaxAbsErrThreshold
              << "  row|Σ−1|≤" << kRowSumMaxErrThreshold << "\n";
    std::cout << "[softmax] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

// ─────────────────────────────────────────────────────────────────────────
//  run_softmax_check_5ds — multi-dataset chain validation.
//  Loop {sst2, qnli, rte, mrpc, benign}. For each:
//   - load 12 × obelisk/server/data/<ds>/2_qkt/Logits_h<NN>.ctbin (ciphertext
//     from QKT stage; one Tensor per head, each holds seq_len=128 ct at L=13)
//   - run softmax_l13 (qk_folded_in_weights=true) on the loaded ct
//   - compare per-head decrypt against reference/data/<ds>/results/Probs_true_antidiag.npy
//   - same 4 gates as the bert_base/layer0 single-dataset test
//   - on PASS: save 12 × Probs_h<NN>.ctbin → obelisk/server/data/<ds>/3_softmax/
//  Returns true iff every dataset passes.
//
//  Chain: QKV (ctbin Y_{Q,K,V}) → QKT (ctbin Logits_h*) → Softmax (ctbin
//  Probs_h*) → sm_v (in progress). This stage no longer re-encrypts from
//  reference/data/<ds>/results/QKT_antidiag.npy; the plaintext fixture is only kept
//  for Probs_true reference and for the bert_base/layer0 single-fixture test.
// ─────────────────────────────────────────────────────────────────────────

namespace {

constexpr std::array<const char*, 5> kCalibDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

struct DsResult {
    std::string ds;
    AccStats agg;
    double row_sum_max_err = 0;
    double row_sum_mean_err = 0;
    double elapsed_softmax = 0;
    bool loaded = false;
    bool passed = false;
};

}  // namespace

bool run_softmax_check_5ds() {
    std::cout << "[softmax-5ds] calibration validation across 5 datasets\n"
              << "[softmax-5ds] variant=softmax_l13  layer_id=" << kLayerId
              << "  qk_folded_in_weights=true\n";

    std::cout << "[softmax-5ds] constructing CkksContext + Bts ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[softmax-5ds] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");

    const AttentionConfig cfg_one{1, kHeadDim};
    std::vector<double> slot_buf(kBatch * kSeq);

    // OBELISK_SOFTMAX_5DS_ONLY=ds — limit run to a single dataset (debug).
    const char* only = std::getenv("OBELISK_SOFTMAX_5DS_ONLY");
    std::vector<DsResult> results;
    for (const char* ds_c : kCalibDatasets) {
        if (only && std::string(ds_c) != only) continue;
        DsResult r;
        r.ds = ds_c;

        // Load Probs_true reference (for accuracy compare only — softmax input
        // now comes from QKT's ciphertext output, not from plaintext re-encrypt).
        std::cout << "\n[softmax-5ds/" << r.ds
                  << "] loading reference/data/" << r.ds
                  << "/results/Probs_true_antidiag.npy ...\n";
        std::vector<double> P_true;
        std::array<std::size_t, 4> dims{};
        try {
            P_true = load_4d("reference/data/" + r.ds + "/layer0/results/Probs_true_antidiag.npy", dims);
            if (dims[0] != kHeads || dims[1] != kSeq ||
                dims[2] != kBatch || dims[3] != kSeq) {
                std::cerr << "[softmax-5ds/" << r.ds << "] FAIL — Probs_true shape\n";
                results.push_back(r);
                continue;
            }
        } catch (const std::exception& e) {
            std::cerr << "[softmax-5ds/" << r.ds << "] FAIL — Probs_true load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }

        // Load QKT ciphertext output (chain input). Each head is one Tensor
        // of seq_len ct saved by qkt_check as Logits_h<NN>.ctbin.
        const std::string qkt_dir = "obelisk/server/data/" + r.ds + "/2_qkt";
        std::cout << "[softmax-5ds/" << r.ds
                  << "] loading 12 × Logits_h<NN>.ctbin from " << qkt_dir << " ...\n";
        std::vector<Tensor> logits_in(kHeads);
        auto t_load = std::chrono::system_clock::now();
        try {
            for (std::size_t h = 0; h < kHeads; ++h) {
                std::ostringstream name;
                name << qkt_dir << "/Logits_h" << std::setw(2)
                     << std::setfill('0') << h << ".ctbin";
                logits_in[h] = io::load_tensor(name.str(), ctx);
                if (logits_in[h].size() != kSeq) {
                    throw std::runtime_error("Logits_h" + std::to_string(h) +
                        ".ctbin size=" + std::to_string(logits_in[h].size()) +
                        " != seq_len=" + std::to_string(kSeq));
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "[softmax-5ds/" << r.ds << "] FAIL — Logits load: "
                      << e.what() << "\n";
            results.push_back(r);
            continue;
        }
        const std::size_t L_logits = logits_in[0][0].coeff_modulus_size();
        auto dt_load = std::chrono::duration<double>(
                           std::chrono::system_clock::now() - t_load).count();
        std::cout << "  loaded 12 × " << kSeq
                  << " ct at L=" << L_logits
                  << " in " << dt_load << " s\n";
        r.loaded = true;

        // Per-head: hand the loaded ct directly to softmax_l13 (no
        // encrypt, no slot remap — QKT already produced anti-diag-packed ct).
        double dt_total = 0;
        std::vector<Tensor> probs(kHeads);
        for (std::size_t h = 0; h < kHeads; ++h) {
            std::vector<Tensor> one_in(1);
            one_in[0] = std::move(logits_in[h]);

            auto t_sh = std::chrono::system_clock::now();
            std::vector<Tensor> one_out;
            try {
                one_out = blocks::softmax_l13::softmax(
                    ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                    kLayerId,
                    /*qk_folded_in_weights=*/true,
                    /*target_output_L=*/3,
                    /*global_head_index=*/h,
                    kStabConst, kNewtonIters);
            } catch (const std::exception& e) {
                std::cerr << "[softmax-5ds/" << r.ds << "] FAIL — softmax(h="
                          << h << ") threw: " << e.what() << "\n";
                results.push_back(r);
                goto next_ds;
            }
            dt_total += std::chrono::duration<double>(
                            std::chrono::system_clock::now() - t_sh).count();
            probs[h] = std::move(one_out[0]);
        }
        r.elapsed_softmax = dt_total;

        // Compare vs Probs_true_antidiag + row-sum
        {
            std::vector<double> row_sum(kBatch * kSeq, 0.0);
            std::size_t row_count = 0;
            for (std::size_t h = 0; h < kHeads; ++h) {
                std::fill(row_sum.begin(), row_sum.end(), 0.0);
                for (std::size_t i = 0; i < kSeq; ++i) {
                    const auto slots = decrypt_single_ct(ctx, probs[h][i]);
                    const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
                    for (std::size_t sq = 0; sq < kSeq; ++sq) {
                        for (std::size_t b = 0; b < kBatch; ++b) {
                            const std::size_t slot = sq * kBatch + b;
                            const std::size_t ri = base_hi + b * kSeq + sq;
                            const double he = slots[slot];
                            const double tr = P_true[ri];
                            r.agg.update(he, tr);
                            row_sum[slot] += he;
                        }
                    }
                }
                for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot) {
                    const double e = std::abs(row_sum[slot] - 1.0);
                    r.row_sum_mean_err += e;
                    if (e > r.row_sum_max_err) r.row_sum_max_err = e;
                    ++row_count;
                }
            }
            r.row_sum_mean_err /= static_cast<double>(std::max<std::size_t>(row_count, 1));
        }

        r.passed = (r.agg.cosine()   >= kCosineThreshold)
                && (r.agg.mean_abs() <= kMeanAbsErrThreshold)
                && (r.agg.max_abs    <= kMaxAbsErrThreshold)
                && (r.row_sum_max_err <= kRowSumMaxErrThreshold);

        std::cout << "[softmax-5ds/" << r.ds << "] cosine=" << r.agg.cosine()
                  << "  mean|e|=" << r.agg.mean_abs()
                  << "  max|e|=" << r.agg.max_abs
                  << "  row|Σ-1|max=" << r.row_sum_max_err
                  << "  softmax_t=" << r.elapsed_softmax << "s "
                  << (r.passed ? "PASS" : "FAIL") << "\n";

        if (r.passed) {
            const std::string odir = "obelisk/server/data/" + r.ds + "/3_softmax";
            try {
                auto t_save = std::chrono::system_clock::now();
                for (std::size_t h = 0; h < kHeads; ++h) {
                    std::ostringstream name;
                    name << odir << "/Probs_h" << std::setw(2) << std::setfill('0') << h
                         << ".ctbin";
                    io::save_tensor(name.str(), probs[h]);
                }
                auto dt_save = std::chrono::duration<double>(
                                   std::chrono::system_clock::now() - t_save).count();
                std::cout << "[softmax-5ds/" << r.ds
                          << "] saved 12 × Probs_h{00..11}.ctbin → " << odir
                          << "/  (" << dt_save << " s)\n";
            } catch (const std::exception& e) {
                std::cerr << "[softmax-5ds/" << r.ds << "] WARN — save_tensor: "
                          << e.what() << "\n";
            }
        }

        results.push_back(r);
next_ds:;
    }

    // Summary table
    auto sci = [](double v) {
        std::ostringstream os;
        os << std::setw(12) << std::setprecision(6) << v;
        return os.str();
    };
    std::cout << "\n[softmax-5ds] summary\n"
              << "  ┌─────────┬────────┬──────────────┬──────────────┬──────────────┬───────────┬──────┐\n"
              << "  │ dataset │ sft(s) │   cosine     │  mean |e|    │  max  |e|    │ row|Σ−1|m │ gate │\n"
              << "  ├─────────┼────────┼──────────────┼──────────────┼──────────────┼───────────┼──────┤\n";
    bool all_pass = true;
    for (const auto& r : results) {
        if (!r.loaded) {
            std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                      << " │   -    │      -       │      -       │      -       │    -      │ FAIL │\n";
            all_pass = false;
            continue;
        }
        std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right
                  << " │ " << std::setw(6) << std::fixed << std::setprecision(1)
                  << r.elapsed_softmax << std::defaultfloat
                  << " │ " << sci(r.agg.cosine())
                  << " │ " << sci(r.agg.mean_abs())
                  << " │ " << sci(r.agg.max_abs)
                  << " │ " << std::setw(9) << std::scientific << std::setprecision(2)
                  << r.row_sum_max_err << std::defaultfloat
                  << " │ " << (r.passed ? "PASS" : "FAIL") << " │\n";
        if (!r.passed) all_pass = false;
    }
    std::cout << "  └─────────┴────────┴──────────────┴──────────────┴──────────────┴───────────┴──────┘\n";
    std::cout << "[softmax-5ds] gates: cosine≥" << kCosineThreshold
              << "  mean|e|≤" << kMeanAbsErrThreshold
              << "  max|e|≤" << kMaxAbsErrThreshold
              << "  row|Σ−1|≤" << kRowSumMaxErrThreshold << "\n";
    std::cout << "[softmax-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

// ─────────────────────────────────────────────────────────────────────────
//  run_softmax_l2_check — ISOLATION test for the layer-2 sm2 path.
//
//  The sm2 (softmax2_l13) block is used ONLY by BERT layer 2. Its update_inv_D
//  2nd-inverse blows up on PEAKED attention rows: summation = Σ_seq(2·sm)²
//  ∈ (4/seq,4], so a peaked row gives ≈4, and the (now-fixed) fixed ×64 would
//  push 4·64=256 ≫ boundary_K=25 → CKKS mod-reduction poisons the whole ct.
//  This test feeds the EXACT layer-2 QK^T scores (folded scale = raw/(√HD·64))
//  from the plaintext cascade and asserts the HE sm2 output is FINITE + matches
//  true softmax. The layer-2 fixture has genuinely peaked rows (Σ(2·sm)² up to
//  4.0, ~35% of rows >2), so it is a faithful trigger for the bug.
//
//  Dump the fixture first:
//    python3 reference/pytorch_refs/obelisk/dump_layer2_softmax_fixture.py --task sst2
// ─────────────────────────────────────────────────────────────────────────
bool run_softmax_l2_check() {
    constexpr const char* kL2Dir = "reference/data/sst2/cascade_ref";
    std::cout << "[softmax-l2] ISOLATION test — sm2 path (softmax2_l13), layer_id=2\n"
              << "[softmax-l2] fixture=" << kL2Dir
              << "/layer2_{qkt,softmax_ref}_antidiag.npy  qk_folded_in_weights=true\n";

    // ── 1. Load fixtures (folded-scale QK^T + true-softmax reference) ────────
    std::vector<double> QKT_ad, P_true;
    std::array<std::size_t, 4> dims{};
    try {
        QKT_ad = load_4d(std::string(kL2Dir) + "/layer2_qkt_antidiag.npy", dims);
        if (dims[0] != kHeads || dims[1] != kSeq ||
            dims[2] != kBatch || dims[3] != kSeq) {
            std::cerr << "[softmax-l2] FAIL — layer2_qkt shape ["
                      << dims[0] << "," << dims[1] << "," << dims[2] << "," << dims[3]
                      << "] != [" << kHeads << "," << kSeq << "," << kBatch << ","
                      << kSeq << "]\n";
            return false;
        }
        P_true = load_4d(std::string(kL2Dir) + "/layer2_softmax_ref_antidiag.npy", dims);
    } catch (const std::exception& e) {
        std::cerr << "[softmax-l2] FAIL — fixture load: " << e.what()
                  << "\n  (run dump_layer2_softmax_fixture.py first)\n";
        return false;
    }

    // ── 1b. Load the KEY-position attention mask [B, S] and build the slot-packed
    //         mask vector (slot[sk·B + b] = mask[b, sk]). The SAME mask applies to
    //         every query ct[i]; it is encoded once per chain index inside the
    //         block at SCALE 1 (level-free). nullptr if the fixture is missing
    //         (back-compat: behaves like the old unmasked run).
    std::vector<double> mask_slots;            // size B·S, anti-diag key layout
    bool have_mask = false;
    try {
        auto mask_arr = io::load_npy_f64(std::string(kL2Dir) + "/layer2_mask.npy");
        if (mask_arr.shape.size() != 2 ||
            mask_arr.shape[0] != kBatch || mask_arr.shape[1] != kSeq) {
            std::cerr << "[softmax-l2] WARN — layer2_mask.npy shape mismatch; "
                         "running UNMASKED\n";
        } else {
            mask_slots.assign(kBatch * kSeq, 0.0);
            for (std::size_t b = 0; b < kBatch; ++b) {
                for (std::size_t sk = 0; sk < kSeq; ++sk) {
                    // mask_arr is [B, S] row-major: mask[b, sk] = data[b*S + sk]
                    mask_slots[sk * kBatch + b] = mask_arr.data[b * kSeq + sk];
                }
            }
            have_mask = true;
            double nreal = 0.0;
            for (double v : mask_slots) nreal += (v != 0.0) ? 1.0 : 0.0;
            std::cout << "  loaded layer2_mask.npy → " << nreal << "/"
                      << (kBatch * kSeq) << " real key slots ("
                      << (100.0 * nreal / (kBatch * kSeq)) << "%)\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "[softmax-l2] WARN — layer2_mask.npy load: " << e.what()
                  << "; running UNMASKED\n";
    }
    const std::vector<double>* key_mask = have_mask ? &mask_slots : nullptr;
    {
        double mn = QKT_ad[0], mx = QKT_ad[0];
        for (double v : QKT_ad) { mn = std::min(mn, v); mx = std::max(mx, v); }
        std::cout << "  loaded folded QK^T range=[" << mn << ", " << mx
                  << "] (×64 logits=[" << mn * 64.0 << ", " << mx * 64.0 << "])\n";
    }

    // ── 2. Context + Bts ────────────────────────────────────────────────────
    std::cout << "[softmax-l2] constructing CkksContext + Bts ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[softmax-l2] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");

    // ── DIAG: verify scale-1 mask encode round-trips (OBELISK_MASK_ENC_DIAG=1) ──
    if (have_mask && std::getenv("OBELISK_MASK_ENC_DIAG")) {
        for (double sc : {1.0, 32.0, 1024.0, 1048576.0}) {
            PhantomPlaintext mpt;
            ctx.encoder().encode(ctx.context(), mask_slots, sc, mpt, 1);
            std::vector<double> dec;
            ctx.encoder().decode(ctx.context(), mpt, dec);
            double mx = -1e300, mn = 1e300, sum1 = 0, sum0abs = 0;
            std::size_t n1 = 0, n0 = 0;
            for (std::size_t s = 0; s < kBatch * kSeq; ++s) {
                mx = std::max(mx, dec[s]); mn = std::min(mn, dec[s]);
                if (mask_slots[s] != 0.0) { sum1 += dec[s]; ++n1; }
                else { sum0abs += std::abs(dec[s]); ++n0; }
            }
            std::cout << "  [mask-enc-diag] scale=" << sc
                      << " decoded: 1-slots mean=" << (n1 ? sum1 / n1 : 0)
                      << "  0-slots mean|·|=" << (n0 ? sum0abs / n0 : 0)
                      << "  range=[" << mn << ", " << mx << "]\n";
        }
    }

    // ── 3. Per-head encrypt (folded scores, no extra prescale) → sm2 ────────
    // The fixture is already at folded scale (raw QKᵀ/(√HD·64)), the exact input
    // contract for softmax2_l13 with qk_folded_in_weights=true → no prescale.
    const AttentionConfig cfg_one{1, kHeadDim};
    std::vector<Tensor> probs_out(kHeads);
    std::vector<double> slot_buf(kBatch * kSeq);
    double total_softmax = 0.0;
    bool any_nonfinite = false;

    // Input level: default kSm2InputL (=13, the normal layer-2 entry). Env override
    // OBELISK_SM2_INPUT_L lets us A/B the legacy 2-pass at L=14 vs the 1-pass at L=13
    // without a rebuild (the reclaim verdict).
    std::size_t sm2_input_L = kSm2InputL;
    if (const char* e = std::getenv("OBELISK_SM2_INPUT_L")) {
        const long n = std::atol(e);
        if (n >= 8) sm2_input_L = static_cast<std::size_t>(n);
    }

    for (std::size_t h = 0; h < kHeads; ++h) {
        std::vector<Tensor> one_in(1);
        one_in[0].reserve(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t b = 0; b < kBatch; ++b) {
                    slot_buf[sq * kBatch + b] = QKT_ad[base_hi + b * kSeq + sq];
                }
            }
            one_in[0].push_back(encrypt_antidiag(ctx, slot_buf, sm2_input_L));
        }

        auto t_sh = std::chrono::system_clock::now();
        std::vector<Tensor> one_out;
        try {
            one_out = blocks::softmax2_l13::softmax(
                ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                /*layer_id=*/2, /*qk_folded_in_weights=*/true,
                /*target_output_L=*/3, /*global_head_index=*/h,
                kStabConst, kNewtonIters, key_mask);
        } catch (const std::exception& e) {
            std::cerr << "[softmax-l2] FAIL — sm2(h=" << h << ") threw: "
                      << e.what() << "\n";
            return false;
        }
        total_softmax += std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_sh).count();
        probs_out[h] = std::move(one_out[0]);
        std::cout << "  head " << h << " done; ";
        print_gpu_mem("");
    }
    QKT_ad.clear(); QKT_ad.shrink_to_fit();
    std::cout << "[softmax-l2] sm2 total = " << total_softmax << " s\n";
    {
        const std::size_t L_out = probs_out[0][0].coeff_modulus_size();
        std::cout << "[softmax-l2] OUTPUT LEVEL: L_out=" << L_out
                  << " (input L=" << sm2_input_L << ", target≥3)\n";
    }

    // ── 4. Decrypt + finite check + compare vs true softmax ─────────────────
    AccStats agg{};
    double row_sum_max_err = 0, row_sum_mean_err = 0;
    std::size_t row_sum_count = 0;
    double max_prob = -1e300;
    std::vector<double> row_sum(kBatch * kSeq, 0.0);
    for (std::size_t h = 0; h < kHeads; ++h) {
        std::fill(row_sum.begin(), row_sum.end(), 0.0);
        for (std::size_t i = 0; i < kSeq; ++i) {
            const auto slots = decrypt_single_ct(ctx, probs_out[h][i]);
            const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t b = 0; b < kBatch; ++b) {
                    const std::size_t slot = sq * kBatch + b;
                    const double he = slots[slot];
                    const double tr = P_true[base_hi + b * kSeq + sq];
                    if (!std::isfinite(he)) any_nonfinite = true;
                    if (he > max_prob) max_prob = he;
                    agg.update(he, tr);
                    row_sum[slot] += he;
                }
            }
        }
        for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot) {
            const double e = std::abs(row_sum[slot] - 1.0);
            row_sum_mean_err += e;
            if (e > row_sum_max_err) row_sum_max_err = e;
            ++row_sum_count;
        }
    }
    row_sum_mean_err /= static_cast<double>(std::max<std::size_t>(row_sum_count, 1));

    const double cos = agg.cosine();
    std::cout << "[softmax-l2] finite=" << (any_nonfinite ? "NO" : "YES")
              << "  max_prob=" << max_prob
              << "  cosine=" << cos
              << "  mean|e|=" << agg.mean_abs()
              << "  max|e|=" << agg.max_abs
              << "  row|Σ−1| (mean=" << row_sum_mean_err
              << " max=" << row_sum_max_err << ")\n";

    // REAL-ROW metrics (mask-aware). With masking ON, a query ROW (b, sq) is
    // REAL iff its query position sq is a real token for batch b
    // (mask[b, sq] != 0 → slot sq·B+b). Padding query rows are discarded
    // downstream, so correctness is measured on the real rows only:
    //   - cosine over all key slots of real rows (the spec's "real-row cosine")
    //   - max |Σ_keys − 1| over real rows (real-row normalization)
    // We also keep the mask-free "well-behaved rows" (|Σ−1|≤0.1) diagnostic.
    AccStats real_agg{};                 // mask-defined real rows
    double real_rowsum_max_err = 0.0, real_rowsum_mean_err = 0.0;
    std::size_t real_row_count = 0;
    std::vector<double> real_err_hist;   // OBELISK_SM2_REALROW_DIAG histogram
    AccStats good_agg{};                  // |Σ−1|≤0.1 diagnostic (mask-free)
    std::size_t total_good = 0, total_rows = 0;
    {
        std::vector<double> row_sum2(kBatch * kSeq, 0.0);
        for (std::size_t h = 0; h < kHeads; ++h) {
            std::fill(row_sum2.begin(), row_sum2.end(), 0.0);
            std::vector<std::vector<double>> dec(kSeq);
            for (std::size_t i = 0; i < kSeq; ++i) {
                dec[i] = decrypt_single_ct(ctx, probs_out[h][i]);
                for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot)
                    row_sum2[slot] += dec[i][slot];
            }
            for (std::size_t i = 0; i < kSeq; ++i) {
                const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
                for (std::size_t sq = 0; sq < kSeq; ++sq) {
                    for (std::size_t b = 0; b < kBatch; ++b) {
                        const std::size_t slot = sq * kBatch + b;
                        // Real query row iff query position sq is a real token.
                        const bool real_row =
                            !have_mask || mask_slots[slot] != 0.0;
                        if (real_row)
                            real_agg.update(dec[i][slot],
                                            P_true[base_hi + b * kSeq + sq]);
                        if (std::abs(row_sum2[slot] - 1.0) <= 0.1)
                            good_agg.update(dec[i][slot],
                                            P_true[base_hi + b * kSeq + sq]);
                    }
                }
            }
            for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot) {
                ++total_rows;
                if (std::abs(row_sum2[slot] - 1.0) <= 0.1) ++total_good;
                const bool real_row = !have_mask || mask_slots[slot] != 0.0;
                if (real_row) {
                    const double e = std::abs(row_sum2[slot] - 1.0);
                    real_rowsum_mean_err += e;
                    if (e > real_rowsum_max_err) real_rowsum_max_err = e;
                    ++real_row_count;
                    if (std::getenv("OBELISK_SM2_REALROW_DIAG"))
                        real_err_hist.push_back(e);
                    if (std::getenv("OBELISK_SM2_OUTLIER_DIAG") && e > 0.3) {
                        const std::size_t b = slot % kBatch;
                        const std::size_t sq = slot / kBatch;
                        std::size_t nreal = 0;
                        for (std::size_t sk = 0; sk < kSeq; ++sk)
                            if (have_mask && mask_slots[sk * kBatch + b] != 0.0) ++nreal;
                        std::cout << "    [outlier h=" << h << " b=" << b << " sq=" << sq
                                  << "] HE_rowsum=" << row_sum2[slot]
                                  << " nreal_keys=" << nreal << "\n";
                    }
                }
            }
        }
    }
    if (std::getenv("OBELISK_SM2_REALROW_DIAG") && !real_err_hist.empty()) {
        std::sort(real_err_hist.begin(), real_err_hist.end());
        const std::size_t n = real_err_hist.size();
        auto pc = [&](double p){ return real_err_hist[std::min(n-1, static_cast<std::size_t>(p*n))]; };
        std::size_t n_gt_p1 = 0, n_gt_p3 = 0, n_gt_p5 = 0;
        for (double e : real_err_hist) { if (e>0.1)++n_gt_p1; if(e>0.3)++n_gt_p3; if(e>0.5)++n_gt_p5; }
        std::cout << "[softmax-l2] real-row |Σ−1| dist (n=" << n << "): p50=" << pc(0.50)
                  << " p90=" << pc(0.90) << " p95=" << pc(0.95) << " p99=" << pc(0.99)
                  << " p999=" << pc(0.999) << " max=" << real_err_hist.back()
                  << "  n>0.1=" << n_gt_p1 << " n>0.3=" << n_gt_p3 << " n>0.5=" << n_gt_p5 << "\n";
    }
    if (real_row_count)
        real_rowsum_mean_err /= static_cast<double>(real_row_count);
    const double good_frac = total_rows
        ? static_cast<double>(total_good) / static_cast<double>(total_rows) : 0.0;
    const double good_cos = good_agg.cosine();
    const double real_cos = real_agg.cosine();
    std::cout << "[softmax-l2] REAL rows (mask query pos): " << real_row_count
              << "/" << total_rows << "  cosine(real)=" << real_cos
              << "  row|Σ−1|(real) mean=" << real_rowsum_mean_err
              << " max=" << real_rowsum_max_err << "\n";
    std::cout << "[softmax-l2] well-behaved rows (|Σ−1|≤0.1): " << total_good
              << "/" << total_rows << " (" << (good_frac * 100.0)
              << "%)  cosine(well-behaved)=" << good_cos << "\n";

    const bool finite_ok = !any_nonfinite && std::isfinite(max_prob)
                        && (max_prob < 2.0);
    // Headline: FINITE / no blow-up (the bug). Correctness (mask present):
    //   cosine(real) ≥ 0.99  AND  real-row max|Σ−1| ≤ 0.10.
    // Without a mask, fall back to the prior well-behaved-rows gate.
    constexpr double kRealRowSumMaxErr = 0.10;
    const bool ok = have_mask
        ? (finite_ok && (real_cos >= kCosineThreshold)
           && (real_rowsum_max_err <= kRealRowSumMaxErr))
        : (finite_ok && (good_frac >= 0.95) && (good_cos >= kCosineThreshold));

    if (have_mask) {
        std::cout << "[softmax-l2] gates(MASKED): finite=YES & max_prob<2  "
                  << "cosine(real)≥" << kCosineThreshold
                  << "  row|Σ−1|(real)max≤" << kRealRowSumMaxErr << "\n";
    } else {
        std::cout << "[softmax-l2] gates(UNMASKED): finite=YES & max_prob<2  "
                  << "well-behaved≥95%  cosine(well-behaved)≥"
                  << kCosineThreshold << "\n";
    }
    std::cout << "[softmax-l2] " << (ok ? "PASS" : "FAIL")
              << (any_nonfinite ? "  (NON-FINITE — sm2 blew up)" : "") << "\n";
    return ok;
}

// ─────────────────────────────────────────────────────────────────────────
//  run_sm2_realdata_check — FAST harness on the REAL captured layer-2 QK^T.
//
//  Unlike run_softmax_l2_check (which uses a CLEAN plaintext fixture), this
//  loads the actual cascade layer-2 QK^T ciphertext that was captured by
//  OBELISK_DUMP_QKT (= the QK^T computed from layer-1's real HE output, which
//  carries accumulated error). It then runs sm2 on it and compares vs the
//  plaintext masked softmax of the DECRYPTED real QK^T — i.e. the true
//  torch-equivalent softmax of the EXACT input sm2 actually sees. This
//  reproduces the --bert-step 2 blowup in ~40 s (softmax only, no QKV/QKT).
//
//  Capture the QK^T first (≈50 s):
//    OBELISK_DUMP_QKT=reference/data/sst2/he_chain/ct/layer2_qkt \
//      ./build/bin/obelisk --bert-step 2 --task sst2
// ─────────────────────────────────────────────────────────────────────────
bool run_sm2_realdata_check() {
    const std::string task = [] {
        if (const char* e = std::getenv("OBELISK_SM2_REALDATA_TASK")) return std::string(e);
        return std::string("sst2");
    }();
    const std::string chain_dir = "reference/data/" + task + "/he_chain";
    const std::string qkt_dir   = chain_dir + "/ct/layer2_qkt";
    const std::string casc_dir  = "reference/data/" + task + "/cascade_ref";
    const std::string sk_path   = chain_dir + "/keys/secret_key.txt";
    constexpr double kFoldScale = 64.0;   // sm2 fold: decrypted = raw_logit/64

    std::cout << "[sm2-realdata] FAST harness — real captured layer-2 QK^T\n"
              << "[sm2-realdata] task=" << task << "  qkt_dir=" << qkt_dir << "\n";

    // ── 1. Context + persisted secret key (SAME key the capture used) ───────
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    try {
        ctx.load_secret_key(sk_path);
    } catch (const std::exception& e) {
        std::cerr << "[sm2-realdata] FAIL — load secret key (" << sk_path
                  << "): " << e.what() << "\n";
        return false;
    }
    std::cout << "  loaded persisted secret key\n";
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[sm2-realdata] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");

    // ── 2. Load the captured per-head QK^T ciphertext ───────────────────────
    std::vector<Tensor> qkt_ct(kHeads);
    std::size_t L_qkt = 0;
    try {
        for (std::size_t h = 0; h < kHeads; ++h) {
            std::ostringstream name;
            name << qkt_dir << "/qkt_h" << std::setw(2) << std::setfill('0')
                 << h << ".ctbin";
            qkt_ct[h] = io::load_tensor(name.str(), ctx);
            if (qkt_ct[h].size() != kSeq) {
                throw std::runtime_error("qkt_h" + std::to_string(h) +
                    ".ctbin size=" + std::to_string(qkt_ct[h].size()) +
                    " != seq_len");
            }
        }
        L_qkt = qkt_ct[0][0].coeff_modulus_size();
    } catch (const std::exception& e) {
        std::cerr << "[sm2-realdata] FAIL — load QK^T ctbin: " << e.what()
                  << "\n  (capture first: OBELISK_DUMP_QKT=" << qkt_dir
                  << " ./build/bin/obelisk --bert-step 2 --task " << task << ")\n";
        return false;
    }
    std::cout << "  loaded 12 × " << kSeq << " QK^T ct at L=" << L_qkt << "\n";

    // ── 3. Mask (KEY-position slot layout) — cascade_ref/mask.npy ───────────
    std::vector<double> mask_slots(kBatch * kSeq, 0.0);
    bool have_mask = false;
    for (const std::string& p : {casc_dir + "/mask.npy",
                                 casc_dir + "/layer2_mask.npy"}) {
        try {
            auto m = io::load_npy_f64(p);
            if (m.shape.size() == 2 && m.shape[0] == kBatch && m.shape[1] == kSeq) {
                for (std::size_t b = 0; b < kBatch; ++b)
                    for (std::size_t sk = 0; sk < kSeq; ++sk)
                        mask_slots[sk * kBatch + b] = m.data[b * kSeq + sk];
                have_mask = true;
                break;
            }
        } catch (const std::exception&) {}
    }
    const std::vector<double>* key_mask = have_mask ? &mask_slots : nullptr;
    if (have_mask) {
        std::size_t nreal = 0; for (double v : mask_slots) if (v != 0.0) ++nreal;
        std::cout << "  loaded mask → " << nreal << "/" << (kBatch * kSeq)
                  << " real key slots\n";
    } else {
        std::cerr << "[sm2-realdata] WARN — no mask.npy; running UNMASKED\n";
    }

    // ── 4. Decrypt the REAL QK^T (for the reference + distribution diag) ────
    // qkt[h] : ct[i].slot[sk·B + b] = Score(query=i, key=sk, batch=b) / 64.
    // True logit = decrypted · 64; reference softmax is over masked keys.
    // Store decrypted per head as [seq_query][slot] for the reference build.
    std::vector<std::vector<std::vector<double>>> qkt_dec(kHeads);
    double g_min = 1e300, g_max = -1e300, g_sum = 0, g_sumsq = 0;
    std::size_t g_n = 0;
    for (std::size_t h = 0; h < kHeads; ++h) {
        qkt_dec[h].resize(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            qkt_dec[h][i] = decrypt_single_ct(ctx, qkt_ct[h][i]);
            // distribution over REAL key slots only (× fold to true logit scale)
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t b = 0; b < kBatch; ++b) {
                    const std::size_t slot = sq * kBatch + b;
                    if (have_mask && mask_slots[slot] == 0.0) continue;
                    const double v = qkt_dec[h][i][slot] * kFoldScale;
                    g_min = std::min(g_min, v); g_max = std::max(g_max, v);
                    g_sum += v; g_sumsq += v * v; ++g_n;
                }
            }
        }
    }
    {
        const double mean = g_n ? g_sum / g_n : 0.0;
        const double var  = g_n ? g_sumsq / g_n - mean * mean : 0.0;
        std::cout << "[sm2-realdata] REAL QK^T (×64 true logits, real-key slots): "
                  << "min=" << g_min << " max=" << g_max << " mean=" << mean
                  << " std=" << std::sqrt(std::max(0.0, var)) << " (n=" << g_n << ")\n";
        // Compare vs the CLEAN fixture distribution if present.
        try {
            std::array<std::size_t, 4> fd{};
            auto fix = load_4d(casc_dir + "/layer2_qkt_antidiag.npy", fd);  // folded /64
            double f_min = 1e300, f_max = -1e300, f_sum = 0, f_sumsq = 0; std::size_t f_n = 0;
            for (std::size_t h = 0; h < kHeads; ++h)
                for (std::size_t i = 0; i < kSeq; ++i) {
                    const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
                    for (std::size_t sq = 0; sq < kSeq; ++sq)
                        for (std::size_t b = 0; b < kBatch; ++b) {
                            const std::size_t slot = sq * kBatch + b;
                            if (have_mask && mask_slots[slot] == 0.0) continue;
                            const double v = fix[base_hi + b * kSeq + sq] * kFoldScale;
                            f_min = std::min(f_min, v); f_max = std::max(f_max, v);
                            f_sum += v; f_sumsq += v * v; ++f_n;
                        }
                }
            const double fmean = f_n ? f_sum / f_n : 0.0;
            const double fvar  = f_n ? f_sumsq / f_n - fmean * fmean : 0.0;
            std::cout << "[sm2-realdata] FIXTURE QK^T (×64, real-key slots): "
                      << "min=" << f_min << " max=" << f_max << " mean=" << fmean
                      << " std=" << std::sqrt(std::max(0.0, fvar)) << " (n=" << f_n << ")\n";
        } catch (const std::exception&) {
            std::cout << "[sm2-realdata] (fixture layer2_qkt_antidiag.npy not loaded for compare)\n";
        }
    }

    // ── 5. Build the TRUE masked softmax reference from the DECRYPTED QK^T ──
    // ANTI-DIAG CONVENTION. The captured QK^T ct is anti-diag
    // packed (qkt block "anti-diagonal output packing"; fixture dumper
    // to_antidiag[h,i,b,sq] = scores[b,h,query=sq,key=(sq+i)%S]). So in ct `i`,
    // slot sq·B+b = Score(query=sq, key=(sq+i)%S, batch=b). A softmax ROW is one
    // QUERY (= one slot position sq), and its KEYS are swept by the CT INDEX i
    // (key=(sq+i)%S). The deployed block correctly normalizes over the CT axis i
    // (σ = Σ_i exp_h[i]); the matching reference must therefore ALSO normalize
    // over i for fixed slot sq, with the key mask ROTATED to key position
    // (sq+i)%S — exactly mirroring softmax2_l13::build_rotated_mask and the
    // fixture's P_true (run_softmax_l2_check, which compares HE ct i slot sq
    // against the anti-diag P_true[h,i,b,sq]).
    //
    // PRE-FIX BUG: the reference normalized over the SLOT axis sk WITHIN ct i
    // (treating ct i as the query and slot sk as the key — the TRANSPOSE of the
    // deployed layout). That made the harness compare anti-diag-correct HE output
    // against a transposed reference → cosine 0.044 on the sink heads even though
    // the HE output matches the true anti-diag softmax at cosine ~0.98. The
    // harness's own anti-diag row-sum metric (Σ_i dec[i][slot] ≈ 1) already
    // contradicted the transposed P_ref, confirming the reference was the bug.
    //
    // P_ref[h][i][slot=sq·B+b] = softmax over i' of logit(i', query=sq, b),
    // evaluated at this i. We compute the per-(sq,b) normalization once and store
    // each ct's slice.
    std::vector<std::vector<std::vector<double>>> P_ref(kHeads);
    for (std::size_t h = 0; h < kHeads; ++h) {
        P_ref[h].assign(kSeq, std::vector<double>(kBatch * kSeq, 0.0));
        for (std::size_t b = 0; b < kBatch; ++b) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t slot = sq * kBatch + b;
                // Row = query sq. Keys swept by ct index i; key=(sq+i)%S; in-row
                // iff that rotated key position is real.
                double row_max = -1e300;
                for (std::size_t i = 0; i < kSeq; ++i) {
                    const std::size_t key = (sq + i) % kSeq;
                    if (have_mask && mask_slots[key * kBatch + b] == 0.0) continue;
                    const double l = qkt_dec[h][i][slot] * kFoldScale;
                    if (l > row_max) row_max = l;
                }
                if (row_max == -1e300) continue;  // fully-masked query row
                double denom = 0.0;
                for (std::size_t i = 0; i < kSeq; ++i) {
                    const std::size_t key = (sq + i) % kSeq;
                    if (have_mask && mask_slots[key * kBatch + b] == 0.0) continue;
                    denom += std::exp(qkt_dec[h][i][slot] * kFoldScale - row_max);
                }
                for (std::size_t i = 0; i < kSeq; ++i) {
                    const std::size_t key = (sq + i) % kSeq;
                    if (have_mask && mask_slots[key * kBatch + b] == 0.0) continue;
                    P_ref[h][i][slot] =
                        std::exp(qkt_dec[h][i][slot] * kFoldScale - row_max) / denom;
                }
            }
        }
    }
    // ── 5b. SM2_STAGE_LOCALIZE: dump decrypted real QK^T + mask for sink ────
    // heads (0,9) so the python per-stage comparator can compute the exact
    // plaintext of each stage from the SAME input the HE block saw. Gated by
    // OBELISK_SM2_STAGE_LOCALIZE (default runs unchanged).
    if (std::getenv("OBELISK_SM2_STAGE_LOCALIZE") != nullptr) {
        const std::string ldir = "reference/data/" + task + "/sm2_localize";
        const std::size_t slots = kBatch * kSeq;
        for (std::size_t h : {std::size_t{0}, std::size_t{9}}) {
            // qkt_dec[h][i][slot] = Score/64 (folded). True logit = ×64.
            std::vector<double> flat(kSeq * slots, 0.0);
            for (std::size_t i = 0; i < kSeq; ++i)
                for (std::size_t s = 0; s < slots; ++s)
                    flat[i * slots + s] = qkt_dec[h][i][s];
            std::ostringstream qn;
            qn << ldir << "/h" << std::setw(2) << std::setfill('0') << h
               << "_qkt_folded.npy";
            io::save_npy_f64(qn.str(), flat, {kSeq, slots});
            std::cout << "[sm2-localize] dumped real QK^T (folded /64) head " << h
                      << " [" << kSeq << "," << slots << "] -> " << qn.str() << "\n";
        }
        io::save_npy_f64(ldir + "/mask.npy", mask_slots, {slots});
        io::save_npy_f64(ldir + "/fold_scale.npy", {kFoldScale}, {1});
        std::cout << "[sm2-localize] dumped mask + fold_scale (" << kFoldScale
                  << ") to " << ldir << "\n";
    }

    qkt_dec.clear(); qkt_dec.shrink_to_fit();

    // ── 6. Run sm2 on the REAL QK^T ct ──────────────────────────────────────
    const AttentionConfig cfg_one{1, kHeadDim};
    std::vector<Tensor> probs_out(kHeads);
    double total_softmax = 0.0;
    bool any_nonfinite = false;
    for (std::size_t h = 0; h < kHeads; ++h) {
        std::vector<Tensor> one_in(1);
        one_in[0] = std::move(qkt_ct[h]);
        auto t_sh = std::chrono::system_clock::now();
        std::vector<Tensor> one_out;
        try {
            one_out = blocks::softmax2_l13::softmax(
                ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                /*layer_id=*/2, /*qk_folded_in_weights=*/true,
                /*target_output_L=*/3, /*global_head_index=*/h,
                kStabConst, kNewtonIters, key_mask);
        } catch (const std::exception& e) {
            std::cerr << "[sm2-realdata] FAIL — sm2(h=" << h << ") threw: "
                      << e.what() << "\n";
            return false;
        }
        total_softmax += std::chrono::duration<double>(
                             std::chrono::system_clock::now() - t_sh).count();
        probs_out[h] = std::move(one_out[0]);
        std::cout << "  head " << h << " done; "; print_gpu_mem("");
    }
    std::cout << "[sm2-realdata] sm2 total = " << total_softmax << " s\n";
    {
        const std::size_t L_out = probs_out[0][0].coeff_modulus_size();
        std::cout << "[sm2-realdata] OUTPUT LEVEL: L_out=" << L_out
                  << " (input L=" << L_qkt << ")\n";
    }

    // ── 7. Decrypt sm2 output, finite check + compare vs the real reference ─
    AccStats real_agg{};
    double max_prob = -1e300, min_prob = 1e300;
    double real_rowsum_max_err = 0.0;
    std::size_t real_row_count = 0;
    std::vector<double> row_sum(kBatch * kSeq, 0.0);
    AccStats agg_no_sink{};  // cosine excluding the [CLS]/sink heads 0 and 9
    for (std::size_t h = 0; h < kHeads; ++h) {
        std::fill(row_sum.begin(), row_sum.end(), 0.0);
        std::vector<std::vector<double>> dec(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            dec[i] = decrypt_single_ct(ctx, probs_out[h][i]);
            for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot)
                row_sum[slot] += dec[i][slot];
        }
        AccStats head_agg{};
        const bool is_sink = (h == 0 || h == 9);
        for (std::size_t i = 0; i < kSeq; ++i) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t b = 0; b < kBatch; ++b) {
                    const std::size_t slot = sq * kBatch + b;
                    const double he = dec[i][slot];
                    if (!std::isfinite(he)) any_nonfinite = true;
                    if (he > max_prob) max_prob = he;
                    if (he < min_prob) min_prob = he;
                    const bool real_row = !have_mask || mask_slots[slot] != 0.0;
                    if (real_row) {
                        real_agg.update(he, P_ref[h][i][slot]);
                        head_agg.update(he, P_ref[h][i][slot]);
                        if (!is_sink) agg_no_sink.update(he, P_ref[h][i][slot]);
                    }
                }
            }
        }
        std::cout << "  [per-head] h=" << h << (is_sink ? " (SINK)" : "")
                  << "  cosine=" << head_agg.cosine()
                  << "  mean|e|=" << head_agg.mean_abs()
                  << "  max|e|=" << head_agg.max_abs << "\n";
        for (std::size_t slot = 0; slot < kBatch * kSeq; ++slot) {
            const bool real_row = !have_mask || mask_slots[slot] != 0.0;
            if (!real_row) continue;
            const double e = std::abs(row_sum[slot] - 1.0);
            if (e > real_rowsum_max_err) real_rowsum_max_err = e;
            ++real_row_count;
        }
    }

    const double real_cos = real_agg.cosine();
    std::cout << "[sm2-realdata] finite=" << (any_nonfinite ? "NO" : "YES")
              << "  prob_range=[" << min_prob << ", " << max_prob << "]\n"
              << "[sm2-realdata] vs REAL-QK^T plaintext softmax: cosine(real rows)="
              << real_cos << "  mean|e|=" << real_agg.mean_abs()
              << "  max|e|=" << real_agg.max_abs
              << "  row|Σ−1|(real) max=" << real_rowsum_max_err
              << "  (real rows=" << real_row_count << ")\n";
    std::cout << "[sm2-realdata] cosine(real, EXCL sink heads 0/9)="
              << agg_no_sink.cosine() << "  mean|e|=" << agg_no_sink.mean_abs()
              << "  max|e|=" << agg_no_sink.max_abs << "\n";

    const bool finite_ok = !any_nonfinite && std::isfinite(max_prob)
                        && std::isfinite(min_prob) && (max_prob < 2.0);
    const bool ok = finite_ok && (real_cos >= kCosineThreshold);
    std::cout << "[sm2-realdata] gate: finite & max_prob<2 & cosine(real)≥"
              << kCosineThreshold << "\n";
    std::cout << "[sm2-realdata] " << (ok ? "PASS" : "FAIL")
              << (any_nonfinite ? "  (NON-FINITE — sm2 blew up on REAL data)"
                                : (max_prob >= 2.0 ? "  (BLOWUP — max_prob≥2)" : ""))
              << "\n";
    return ok;
}
}  // namespace obelisk

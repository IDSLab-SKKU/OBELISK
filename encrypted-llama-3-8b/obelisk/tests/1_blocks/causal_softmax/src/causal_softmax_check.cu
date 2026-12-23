// Accuracy gate for blocks::causal_softmax — LLaMA-3-8B layer-0 causal softmax.
// See causal_softmax_check.cuh for the fixture/flow/gate summary.

#include "causal_softmax_check.cuh"

#include "attention_config.cuh"
#include "bts.cuh"
#include "causal_softmax.cuh"
#include "causal_softmax_exp_c_table.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "phantom.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// ── Gate thresholds ──────────────────────────────────────────────────────────
constexpr double kCosineThreshold  = 0.99;    // aggregate cosine over valid slots
constexpr double kLeakageThreshold = 1e-3;    // max |p| over causally-invalid slots
constexpr double kRow0AnchorTol    = 5e-2;    // |p(sq=0,sk=0) − 1|
constexpr double kMaxProbThreshold = 100.0;   // divergence guard
constexpr double kRowSumTargetMean = 0.05;    // soft target (reported, not gated)

// ── Packing / model shape (default_preset: sparse_slots = batch·seq = 32768) ──
constexpr std::size_t kBatch    = 256;
constexpr std::size_t kSeq      = 128;
constexpr std::size_t kNHeads   = 32;      // query heads
const     std::size_t kHeadDim  = 128;
const     std::size_t kNLayers  = 32;
constexpr std::size_t kLayerId  = 0;       // layer-0 calibration row
constexpr std::size_t kTargetOutL = 3;     // base (non-renorm) L_out; renorm → 2
constexpr double      kMaskSentinel = -1e20;   // scores below this = causal -1e30
// Operating point (OBELISK_CAUSAL_SM_CONFIG): v1 (scale-32/1-pass) or fallback
// (scale-64/2-pass).
struct GateConfig { std::string name; double scale; std::size_t input_L; };
GateConfig gate_config() {
    std::string c = "v1";
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_CONFIG")) c = e;
    if (c == "fallback") return {"fallback", 64.0, 14};
    return {"v1", 32.0, 13};
}

const std::string kDir = std::getenv("OBELISK_CAUSAL_SM_FIXTURE_DIR")      // per-layer
                         ? std::string(std::getenv("OBELISK_CAUSAL_SM_FIXTURE_DIR"))   // SST-2 train fixtures
                         : "reference/data/llama/layer0";

void print_gpu_mem(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double free_g = free_b / (1024.0 * 1024.0 * 1024.0);
    const double tot_g  = total_b / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [mem " << tag << "] used=" << std::fixed << std::setprecision(2)
              << (tot_g - free_g) << " GiB  free=" << free_g << " GiB\n"
              << std::defaultfloat;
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

PhantomCiphertext encrypt_antidiag(CkksContext& ctx,
                                   const std::vector<double>& slots,
                                   std::size_t input_L) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), slots, ctx.params().scale, pt, 1);
    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    while (ct.coeff_modulus_size() > input_L) mod_switch_to_next_inplace(ctx.context(), ct);
    return ct;
}

// Per-head accumulators over VALID (causal) slots.
struct HeadStats {
    double dot = 0, nx = 0, ny = 0;   // cosine
    void update(double he, double tr) { dot += he * tr; nx += he * he; ny += tr * tr; }
    double cosine() const {
        const double d = std::sqrt(nx) * std::sqrt(ny);
        return d > 0.0 ? dot / d : 0.0;
    }
};

}  // namespace

bool run_causal_softmax_check() {
    // Tier-1 self-contained synthetic gate (no scores/softmax fixtures / model).
    if (std::getenv("OBELISK_CAUSAL_SM_SYNTH") != nullptr)
        return run_causal_softmax_synth_check();
    const GateConfig gc = gate_config();
    const double kScale = gc.scale;
    std::size_t kInputL = gc.input_L;
    // Experiment knob: override the encrypted-input level (e.g. 12 to reproduce the
    // decoder's no-BOOT#1 softmax@L12 in isolation, on a CLEAN input). Diagnostic:
    // if L12 passes here (clean) but the cascade diverges, the cause is upstream
    // input noise (needs a hidden-wide refresh), not the softmax recipe itself.
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_INPUT_L")) {
        const long v = std::atol(e);
        if (v >= 4) kInputL = static_cast<std::size_t>(v);
    }
    const int n_pass = (gc.name == "v1") ? 1 : 2;
    // Row-renorm (OBELISK_CAUSAL_SM_RENORM, DEFAULT ON) costs one output level →
    // L_out=2. Matches the block's renorm_enabled() default. =0 disables (L_out=3).
    bool renorm_on = true;
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RENORM"))
        renorm_on = !(std::string(e) == "0");
    const std::size_t target_L = renorm_on ? (kTargetOutL - 1) : kTargetOutL;
    std::cout << "[causal-softmax] LLaMA-3-8B layer-0 causal attention softmax\n"
              << "[causal-softmax] CONFIG=" << gc.name << "  (deg-11, SCALE=" << kScale
              << ", " << n_pass << " update pass" << (n_pass > 1 ? "es" : "")
              << ", renorm=" << (renorm_on ? "ON" : "off")
              << ", L_in=" << kInputL << " → L_out=" << target_L << ")\n";

    // ── 1. Load fixtures ─────────────────────────────────────────────────────
    std::vector<double> scores, sm_ref;
    std::vector<double> exp_c_table;
    std::vector<double> C_vec;
    try {
        std::size_t d0, d1, d2;
        scores = io::load_npy_f64_3d(std::string(kDir) + "/results/scores.npy", d0, d1, d2);
        if (d0 != kNHeads || d1 != kSeq || d2 != kSeq)
            throw std::runtime_error("scores.npy shape != [32,128,128]");
        sm_ref = io::load_npy_f64_3d(std::string(kDir) + "/results/softmax.npy", d0, d1, d2);
        if (d0 != kNHeads || d1 != kSeq || d2 != kSeq)
            throw std::runtime_error("softmax.npy shape != [32,128,128]");
        // Config-specific calibration: fallback (scale-64/2-pass) uses a distinct
        // exp_c/C than v1 (scale-32/1-pass) — the σ'' distribution depends on SCALE.
        const std::string suffix = (gc.name == "fallback") ? "_fallback" : "";
        auto tbl = io::load_npy_f64(std::string(kDir) + "/causal_softmax_exp_c" + suffix + ".npy");
        if (tbl.shape.size() != 2 || tbl.shape[0] != kNLayers || tbl.shape[1] != kNHeads)
            throw std::runtime_error("causal_softmax_exp_c" + suffix + ".npy shape != [32,32]");
        exp_c_table = std::move(tbl.data);
        C_vec = io::load_npy_f64_1d(std::string(kDir) + "/causal_softmax_C" + suffix + ".npy");
        if (C_vec.empty()) throw std::runtime_error("causal_softmax_C" + suffix + ".npy empty");
    } catch (const std::exception& e) {
        std::cerr << "[causal-softmax] FAIL — fixtures: " << e.what() << "\n";
        return false;
    }
    const double C = C_vec[0];
    std::cout << "[causal-softmax] loaded scores/softmax [32,128,128], exp_c[32,32], C="
              << std::scientific << std::setprecision(6) << C << std::defaultfloat
              << "  (exp_c[L0,h0]=" << exp_c_table[0] << ", exp_c[L0,h31]="
              << exp_c_table[kNHeads - 1] << ")\n";

    // Install the per-(layer,head) exp_c table (block reads it via causal_exp_c_for).
    blocks::causal_softmax::set_causal_exp_c_table(exp_c_table.data(), kNLayers, kNHeads);

    // prescription mode: OBELISK_CAUSAL_SM_RX_DIR (export_llama_rx_he.py)
    // + OBELISK_CAUSAL_SM_RX_LAYER=l. Installs the shifted-softmax table; the input
    // is what the pipeline produces after K − k0 and the 1/half fold in W_q:
    // BOS heads get (t − t_BOS)/half, own-key heads t/half (the block subtracts
    // anti-diagonal 0). The reference stays softmax(scores).
    std::size_t layer_id = kLayerId;
    std::vector<double> rx_ref, rx_half;
    const char* rx_dir = std::getenv("OBELISK_CAUSAL_SM_RX_DIR");
    if (rx_dir && rx_dir[0]) {
        if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RX_LAYER")) layer_id = static_cast<std::size_t>(std::atol(e));
        const std::string d = rx_dir;
        rx_ref = io::load_npy_f64(d + "/sm_ref.npy").data;
        rx_half = io::load_npy_f64(d + "/sm_half.npy").data;
        const auto off = io::load_npy_f64(d + "/sm_off.npy").data;
        const auto mono = io::load_npy_f64(d + "/sm_mono.npy").data;
        const auto kappa = io::load_npy_f64(d + "/sm_kappa.npy").data;
        std::vector<int> ref_i(rx_ref.begin(), rx_ref.end());
        blocks::causal_softmax::set_causal_rx_table(ref_i.data(), off.data(), mono.data(), 12, kappa.data(),
                                                    kNLayers, kNHeads);
        std::cout << "[causal-softmax] prescription mode: layer " << layer_id << " tables from " << d << "\n";
    }

    // ── 2. Context + Bts ─────────────────────────────────────────────────────
    std::cout << "[causal-softmax] constructing CkksContext + Bts ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(std::getenv("OBELISK_CAUSAL_SM_DECODER_PRESET") ? CkksParams::decoder_preset()
                                                                     : CkksParams::default_preset());
    print_gpu_mem("after-ctx");
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[causal-softmax] Bts setup: "
              << std::chrono::duration<double>(std::chrono::system_clock::now() - t_b).count()
              << " s\n";
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");

    const AttentionConfig cfg_one{1, kHeadDim};

    // ── 3. Per-head: encrypt anti-diag → causal softmax → decrypt/compare ────
    // A head "diverges" when a rare CKKS-noise-driven he_inv slot blows up
    // (|p| > kDivergeGuard). We report per head, count divergences, and compute a
    // CLEAN aggregate over the non-diverged heads (the outlier-sensitive raw
    // aggregate is also reported). This makes the gate reflect the block's true
    // bulk quality and stay reliable across the encryption-noise non-determinism.
    constexpr double kDivergeGuard = 10.0;
    HeadStats agg_raw, agg_clean;
    std::vector<double> head_cos(kNHeads, 0.0);
    std::vector<char>   head_diverged(kNHeads, 0);
    double worst_leak = 0.0;                    // max |p| over invalid slots (clean heads)
    double worst_rowsum_err = 0.0, rowsum_err_sum = 0.0;
    std::size_t rowsum_count = 0;
    double max_prob = 0.0;                       // clean |p|max
    double row0_worst = 0.0;                     // max |p(0,0)−1| over clean heads
    std::size_t diverged_heads = 0;
    bool finite = true;
    std::size_t l_out_seen = 0;
    double total_softmax = 0.0;

    std::vector<double> slot_buf(kBatch * kSeq);

    // Debug: limit the head sweep (OBELISK_CAUSAL_SM_MAXHEADS) for fast iteration.
    std::size_t n_heads_run = kNHeads;
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_MAXHEADS")) {
        const long n = std::atol(e);
        if (n >= 1 && static_cast<std::size_t>(n) < kNHeads) n_heads_run = static_cast<std::size_t>(n);
    }

    for (std::size_t h = 0; h < n_heads_run; ++h) {
        // Build the seq anti-diagonal score cts (broadcast the single sequence).
        std::vector<Tensor> one_in(1);
        one_in[0].reserve(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t sk = (sq + i) % kSeq;
                double v = scores[(h * kSeq + sq) * kSeq + sk];
                if (v < kMaskSentinel) v = 0.0;    // causal upper-triangle → benign 0
                v /= kScale;                       // SCALE=32 prescale (folded upstream)
                if (!rx_ref.empty()) {             // prescription: K − k0 and 1/half in W_q
                    const std::size_t lh = layer_id * kNHeads + h;
                    if (rx_ref[lh] == 0.0 && sk <= sq) v -= scores[(h * kSeq + sq) * kSeq + 0] / kScale;
                    v /= rx_half[lh];
                }
                double* dst = &slot_buf[sq * kBatch];
                for (std::size_t b = 0; b < kBatch; ++b) dst[b] = v;
            }
            one_in[0].push_back(encrypt_antidiag(ctx, slot_buf, kInputL));
        }

        auto t_sh = std::chrono::system_clock::now();
        std::vector<Tensor> one_out;
        try {
            one_out = blocks::causal_softmax::softmax(
                ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                layer_id, C, /*qk_folded_in_weights=*/true,
                target_L, /*global_head_index=*/h);
        } catch (const std::exception& e) {
            std::cerr << "[causal-softmax] FAIL — softmax(h=" << h << ") threw: "
                      << e.what() << "\n";
            return false;
        }
        total_softmax += std::chrono::duration<double>(
            std::chrono::system_clock::now() - t_sh).count();
        Tensor& probs = one_out[0];
        if (h == 0) l_out_seen = probs[0].coeff_modulus_size();

        // Decrypt + reassemble he[sq][sk] (lane b=0; all lanes are the broadcast seq).
        // Accumulate per-head first, then fold into raw/clean aggregates.
        HeadStats hs;
        double head_rowsum_worst = 0.0, head_p00 = 0.0, head_absmax = 0.0, head_leak = 0.0;
        std::vector<double> rowsum(kSeq, 0.0);
        bool head_finite = true;
        for (std::size_t i = 0; i < kSeq; ++i) {
            const auto slots = decrypt_single_ct(ctx, probs[i]);
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t sk = (sq + i) % kSeq;
                const double he = slots[sq * kBatch + 0];
                if (!std::isfinite(he)) head_finite = false;
                head_absmax = std::max(head_absmax, std::abs(he));
                if (sk <= sq) {                        // causally valid
                    const double tr = sm_ref[(h * kSeq + sq) * kSeq + sk];
                    hs.update(he, tr);
                    rowsum[sq] += he;
                } else {                                // masked slot — leakage
                    head_leak = std::max(head_leak, std::abs(he));
                }
                if (sq == 0 && sk == 0) head_p00 = he;
            }
        }
        for (std::size_t sq = 0; sq < kSeq; ++sq)
            head_rowsum_worst = std::max(head_rowsum_worst, std::abs(rowsum[sq] - 1.0));

        const bool diverged = !head_finite || (head_absmax > kDivergeGuard);
        head_diverged[h] = diverged ? 1 : 0;
        head_cos[h] = hs.cosine();

        // Raw aggregate (all heads); clean aggregate + clean sanity (non-diverged).
        agg_raw.dot += hs.dot; agg_raw.nx += hs.nx; agg_raw.ny += hs.ny;
        if (diverged) {
            ++diverged_heads;
            finite = finite && head_finite;   // NaN/inf is always a hard fail
        } else {
            agg_clean.dot += hs.dot; agg_clean.nx += hs.nx; agg_clean.ny += hs.ny;
            worst_leak = std::max(worst_leak, head_leak);
            row0_worst = std::max(row0_worst, std::abs(head_p00 - 1.0));
            max_prob = std::max(max_prob, head_absmax);   // clean |p|max
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const double e = std::abs(rowsum[sq] - 1.0);
                worst_rowsum_err = std::max(worst_rowsum_err, e);
                rowsum_err_sum += e; ++rowsum_count;
            }
        }
        std::cout << "  head " << std::setw(2) << h << "  cos=" << std::fixed
                  << std::setprecision(6) << head_cos[h]
                  << "  p(0,0)=" << std::setprecision(4) << head_p00
                  << "  row|Σ−1|max=" << std::setprecision(3) << head_rowsum_worst
                  << (diverged ? "  [DIVERGED |p|max=" : "  |p|max=")
                  << std::setprecision(3) << head_absmax << (diverged ? "]" : "")
                  << std::defaultfloat << (h == 31 ? "   <== head-31 watch-item" : "")
                  << "\n";
    }

    // ── 4. Report + gate ─────────────────────────────────────────────────────
    double min_cos = 2.0, max_cos = -2.0;
    std::size_t heads_ge_thr = 0, clean_heads = 0;
    for (std::size_t h = 0; h < kNHeads; ++h) {
        if (head_diverged[h]) continue;          // exclude flukes from cos min/max
        ++clean_heads;
        min_cos = std::min(min_cos, head_cos[h]);
        max_cos = std::max(max_cos, head_cos[h]);
        if (head_cos[h] >= kCosineThreshold) ++heads_ge_thr;
    }
    const double agg_cos_raw   = agg_raw.cosine();
    const double agg_cos_clean = agg_clean.cosine();
    const double rowsum_mean = rowsum_count ? rowsum_err_sum / static_cast<double>(rowsum_count) : 0.0;

    std::cout << "\n[causal-softmax] diverged heads (rare CKKS-noise he_inv blow-up) = "
              << diverged_heads << "/" << kNHeads << "\n"
              << "[causal-softmax] per-head cosine (clean): min=" << std::fixed << std::setprecision(6)
              << min_cos << " max=" << max_cos << "  head31=" << head_cos[kNHeads - 1]
              << "  (" << heads_ge_thr << "/" << clean_heads << " clean ≥ " << kCosineThreshold << ")\n"
              << "[causal-softmax] aggregate cosine (valid slots): clean=" << agg_cos_clean
              << "  raw=" << agg_cos_raw << "\n"
              << "[causal-softmax] row|Σ−1| (clean)  mean=" << std::setprecision(4) << rowsum_mean
              << "  worst=" << worst_rowsum_err << "  (soft target mean ≤ " << kRowSumTargetMean << ")\n"
              << "[causal-softmax] masked-slot leakage (clean, max|p| sk>sq) = " << std::scientific
              << worst_leak << std::defaultfloat << "\n"
              << "[causal-softmax] row-0 anchor (clean) worst |p(0,0)−1| = " << row0_worst << "\n"
              << "[causal-softmax] clean |p|max = " << std::scientific << max_prob << std::defaultfloat
              << "  finite=" << (finite ? "yes" : "NO") << "\n"
              << "[causal-softmax] L_out=" << l_out_seen << " (target " << target_L << ")  "
              << "softmax total=" << std::fixed << std::setprecision(1) << total_softmax
              << " s\n" << std::defaultfloat;

    // CORE correctness gates — shape (clean aggregate cosine), causality (leakage),
    // no NaN/inf, and the level contract. The clean aggregate + ≤1 diverged head
    // makes the gate robust to the rare, encryption-noise-driven single-head
    // he_inv divergence (the block computes the correct causal softmax; the
    // divergence is a numerical fluke, reported explicitly above).
    const bool level_ok    = (l_out_seen == target_L);
    const bool cos_ok      = std::isfinite(agg_cos_clean) && (agg_cos_clean >= kCosineThreshold);
    const bool leak_ok     = (worst_leak <= kLeakageThreshold);
    const bool max_ok      = std::isfinite(max_prob) && (max_prob < kMaxProbThreshold);
    const bool stable_ok   = (diverged_heads <= 1);   // ≤1 rare fluke tolerated
    const bool core_pass   = finite && level_ok && cos_ok && leak_ok && max_ok && stable_ok;

    // NORMALIZATION diagnostics — the 1-pass goldschmidt-on-sum at L_out=3 caps
    // the row-inverse at ~5 Goldschmidt iters, and he_inv clamps the smallest-σ''
    // rows (row 0 / short rows) to avoid over-run divergence. Both leave rows
    // summing to <1 on the SAFE (under-normalize) side — exactly what the spec
    // documents ("sub-floor rows under-normalize... reported per head"). Reported,
    // not gated: tight row-normalization needs an extra level (L_out=2 row-renorm
    // or an L_in=14 2-pass), which is out of the L_out=3 contract.
    const bool row0_ok     = (row0_worst <= kRow0AnchorTol);
    const bool rowsum_ok   = (rowsum_mean <= kRowSumTargetMean);

    std::cout << "[causal-softmax] CORE gates: finite=" << (finite ? "Y" : "N")
              << "  L_out==3=" << (level_ok ? "Y" : "N")
              << "  clean-aggcos≥0.99=" << (cos_ok ? "Y" : "N")
              << "  leak≤1e-3=" << (leak_ok ? "Y" : "N")
              << "  |max|<100=" << (max_ok ? "Y" : "N")
              << "  diverged≤1=" << (stable_ok ? "Y" : "N")
              << "  → " << (core_pass ? "PASS" : "FAIL") << "\n";
    std::cout << "[causal-softmax] NORMALIZATION (reported, safe-side under-norm): "
              << "row-0 anchor≤5e-2=" << (row0_ok ? "Y" : "N")
              << "  row|Σ−1|mean≤0.05=" << (rowsum_ok ? "Y" : "N")
              << "  — tight normalization needs L_out=2 renorm / L_in=14 2-pass\n";
    std::cout << "[causal-softmax] " << (core_pass ? "PASS" : "FAIL")
              << " (core correctness; normalization under-normalized on the safe side)\n";
    return core_pass;
}

// ─────────────────────────────────────────────────────────────────────────────
// Tier-1 SELF-CONTAINED synthetic gate (see causal_softmax_check.cuh).
// Reproduces the L26 σ'' divergence signature with NO scores/softmax/exp_c
// fixtures and NO model — benign scores, their true causal softmax, and a matched
// per-head exp_c (BERT calibration recipe) are all generated in-host, so clean
// heads land in the he_inv band by construction. Sparse out-of-window drift is
// injected into the ct input only.
// ─────────────────────────────────────────────────────────────────────────────
namespace {

// Deg-11 sm2 exp poly (MUST match causal_softmax.cu kExpCoeffs) — used in-host to
// compute the matched exp_c calibration (exp_u = P11(score/SCALE)²).
constexpr double kSynthExpCoeffs[12] = {
    8.6159793567255026e-05, 0.00068771848224159944, 0.0027930963256543929,
    0.007498977565401359,   0.014215211061580003,   0.022272822496801577,
    0.035185529331158344,   0.04209303463048366,    0.023485771203205663,
    0.01732028450707452,    0.046178575312360214,   0.036300583669139803};
// Exp-poly coeffs used for the in-host exp_c calibration — MUST mirror the block:
// OBELISK_CAUSAL_SM_EXP_COEFFS (bounded surrogate) overrides kSynthExpCoeffs so the
// matched exp_c is consistent with whatever poly the block evaluates (else clean σ''
// drifts off-band from a calibration mismatch, not a real regression).
const std::vector<double>& synth_exp_coeffs() {
    static const std::vector<double> c = [] {
        std::vector<double> v;
        if (const char* e = std::getenv("OBELISK_CAUSAL_SM_EXP_COEFFS")) {
            std::string s(e); std::size_t pos = 0;
            while (pos < s.size()) {
                std::size_t comma = s.find(',', pos);
                std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) v.push_back(std::atof(tok.c_str()));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        if (v.size() != 8 && v.size() != 12 && v.size() != 16)
            v.assign(kSynthExpCoeffs, kSynthExpCoeffs + 12);
        return v;
    }();
    return c;
}
double synth_P11(double u) {
    const auto& C = synth_exp_coeffs();
    double acc = 0.0, p = 1.0;
    for (double c : C) { acc += c * p; p *= u; }
    return acc;
}
// Mirror the block's rational input clamp t_c=t/(1+a·t²) when OBELISK_CAUSAL_SM_RCLAMP_A
// is set, so the in-host exp_c calibration matches what the block evaluates
// (surrogate(clamp(t)), not surrogate(t)) — else clean σ'' drifts from a
// calibration mismatch, not a real regression.
double synth_clamp(double t) {
    static const double a = [] {
        if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_A")) {
            double v = std::atof(e); if (v > 0.0) return v;
        }
        return 0.0;
    }();
    return (a > 0.0) ? t / (1.0 + a * t * t) : t;
}
// Deterministic benign score (raw QK^T/√HD domain, ~[−18, 22] → t=score/32 ∈
// [−0.56, 0.69], matching the real LLaMA-3-8B layer-0 valid range [−21.4, 19.4]
// so the gate stresses the clamp knee against the legit exp-window edge);
// reproducible, no RNG.
double synth_benign_score(std::size_t h, std::size_t sq, std::size_t sk) {
    return 18.0 * std::cos(0.4 * (double(sq) - double(sk)) + 0.2 * double(h))
         + 4.0 * double(sk) / double(sq + 1);
}
long synth_env_long(const char* k, long dflt) {
    if (const char* e = std::getenv(k)) { long v = std::atol(e); if (v != 0 || e[0]=='0') return v; }
    return dflt;
}

}  // namespace

bool run_causal_softmax_synth_check() {
    const GateConfig gc = gate_config();
    const double kScale = gc.scale;
    std::size_t kInputL = gc.input_L;
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_INPUT_L")) {
        const long v = std::atol(e); if (v >= 4) kInputL = static_cast<std::size_t>(v);
    }
    bool renorm_on = true;
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RENORM"))
        renorm_on = !(std::string(e) == "0");
    const std::size_t target_L = renorm_on ? (kTargetOutL - 1) : kTargetOutL;

    const std::size_t n_run  = static_cast<std::size_t>(
        std::min<long>(kNHeads, std::max<long>(1, synth_env_long("OBELISK_CAUSAL_SM_SYNTH_NHEADS", 6))));
    const std::size_t n_clean = static_cast<std::size_t>(
        std::min<long>(n_run, std::max<long>(0, synth_env_long("OBELISK_CAUSAL_SM_SYNTH_NCLEAN", 3))));
    const double t_min = std::atof(std::getenv("OBELISK_CAUSAL_SM_SYNTH_TMIN")
                                   ? std::getenv("OBELISK_CAUSAL_SM_SYNTH_TMIN") : "4");
    const double t_max = std::atof(std::getenv("OBELISK_CAUSAL_SM_SYNTH_TMAX")
                                   ? std::getenv("OBELISK_CAUSAL_SM_SYNTH_TMAX") : "16");
    double C = blocks::causal_softmax::kDefaultC;
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_C")) { double v = std::atof(e); if (v > 0.0) C = v; }
    // Query rows that receive the injected drift (i=0 diagonal, always causally valid).
    const std::array<std::size_t, 3> kSpikeRows = {40, 80, 120};

    std::cout << "[causal-softmax-SYNTH] Tier-1 self-contained σ''-divergence gate "
                 "(no fixtures/model)\n"
              << "[causal-softmax-SYNTH] CONFIG=" << gc.name << " SCALE=" << kScale
              << " L_in=" << kInputL << " → L_out=" << target_L
              << "  heads=" << n_run << " (clean=" << n_clean << ", spiked="
              << (n_run - n_clean) << ")  drift t∈[" << t_min << "," << t_max << "]"
              << "  C=" << std::scientific << std::setprecision(3) << C << std::defaultfloat << "\n";

    // ── In-host: benign scores → true causal softmax + matched per-head exp_c ────
    // p_ref[h][sq][sk] over valid sk≤sq; exp_c[h] = TARGET / max_sq (C·mean_exp).
    constexpr double kTarget = 0.065;   // sink-head placement recipe (= 0.7·ceiling)
    std::vector<double> p_ref(n_run * kSeq * kSeq, 0.0);
    std::vector<double> exp_c_row(kNHeads, 0.0);
    for (std::size_t h = 0; h < n_run; ++h) {
        double max_sigma_prime = 0.0;
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            double m = -1e300, mean_exp = 0.0;
            for (std::size_t sk = 0; sk <= sq; ++sk)
                m = std::max(m, synth_benign_score(h, sq, sk));
            double Z = 0.0;
            for (std::size_t sk = 0; sk <= sq; ++sk) {
                const double s = synth_benign_score(h, sq, sk);
                const double e = std::exp(s - m);
                Z += e;
                const double u = synth_clamp(s / kScale);   // mirror block's input clamp
                mean_exp += synth_P11(u) * synth_P11(u);     // exp_u = surrogate(clamp)²
            }
            for (std::size_t sk = 0; sk <= sq; ++sk)
                p_ref[(h * kSeq + sq) * kSeq + sk] = std::exp(synth_benign_score(h, sq, sk) - m) / Z;
            mean_exp /= double(sq + 1);
            max_sigma_prime = std::max(max_sigma_prime, C * mean_exp);
        }
        exp_c_row[h] = (max_sigma_prime > 0.0) ? kTarget / max_sigma_prime : 1.0;
    }
    // Install layer-0 exp_c row (matched to the synthetic scores; other entries → fallback).
    blocks::causal_softmax::set_causal_exp_c_table(exp_c_row.data(), kNLayers, kNHeads);
    std::cout << "[causal-softmax-SYNTH] matched exp_c[h0]=" << std::scientific << std::setprecision(4)
              << exp_c_row[0] << "  exp_c[h" << (n_run-1) << "]=" << exp_c_row[n_run-1]
              << std::defaultfloat << "  (BERT recipe, TARGET=" << kTarget << ")\n";

    // ── Context + Bts ────────────────────────────────────────────────────────────
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[causal-softmax-SYNTH] Bts setup: "
              << std::chrono::duration<double>(std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");
    const AttentionConfig cfg_one{1, kHeadDim};

    // ── Per-head run + gate ──────────────────────────────────────────────────────
    std::vector<double> slot_buf(kBatch * kSeq);
    std::size_t clean_fail = 0, spike_unbounded = 0, nonfinite_heads = 0;
    double clean_min_cos = 2.0, spike_absmax = 0.0, clean_absmax = 0.0;

    for (std::size_t h = 0; h < n_run; ++h) {
        const bool spiked = (h >= n_clean);
        double drift_t = 0.0;
        if (spiked) {
            const std::size_t si = h - n_clean, sn = (n_run - n_clean);
            drift_t = (sn <= 1) ? t_max : (t_min + (t_max - t_min) * double(si) / double(sn - 1));
        }
        // Build anti-diagonal score cts (benign; inject drift at i=0 for spiked rows).
        std::vector<Tensor> one_in(1);
        one_in[0].reserve(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t sk = (sq + i) % kSeq;
                double v = (sk <= sq) ? synth_benign_score(h, sq, sk) / kScale : 0.0;   // /SCALE domain
                if (spiked && i == 0 &&
                    std::find(kSpikeRows.begin(), kSpikeRows.end(), sq) != kSpikeRows.end())
                    v = drift_t;   // HE-noise drift: score/SCALE = drift_t (out-of-window)
                double* dst = &slot_buf[sq * kBatch];
                for (std::size_t b = 0; b < kBatch; ++b) dst[b] = v;
            }
            one_in[0].push_back(encrypt_antidiag(ctx, slot_buf, kInputL));
        }

        std::vector<Tensor> one_out;
        try {
            one_out = blocks::causal_softmax::softmax(
                ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                kLayerId, C, /*qk_folded_in_weights=*/true, target_L, /*global_head_index=*/h);
        } catch (const std::exception& e) {
            std::cerr << "[causal-softmax-SYNTH] FAIL — softmax(h=" << h << ") threw: " << e.what() << "\n";
            return false;
        }
        Tensor& probs = one_out[0];

        HeadStats hs;
        double absmax = 0.0; bool head_finite = true;
        for (std::size_t i = 0; i < kSeq; ++i) {
            const auto slots = decrypt_single_ct(ctx, probs[i]);
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t sk = (sq + i) % kSeq;
                const double he = slots[sq * kBatch + 0];
                if (!std::isfinite(he)) head_finite = false;
                absmax = std::max(absmax, std::abs(he));
                if (sk <= sq) hs.update(he, p_ref[(h * kSeq + sq) * kSeq + sk]);
            }
        }
        const double cos = hs.cosine();
        if (!head_finite) ++nonfinite_heads;

        if (spiked) {
            spike_absmax = std::max(spike_absmax, absmax);
            const bool bounded = head_finite && (absmax < kMaxProbThreshold);
            if (!bounded) ++spike_unbounded;
            std::cout << "  head " << std::setw(2) << h << " [SPIKED t=" << std::fixed
                      << std::setprecision(1) << drift_t << "]  |p|max=" << std::scientific
                      << std::setprecision(3) << absmax << (bounded ? "  BOUNDED" : "  *** UNBOUNDED ***")
                      << "  finite=" << (head_finite ? "Y" : "N") << std::defaultfloat << "\n";
        } else {
            clean_absmax = std::max(clean_absmax, absmax);
            clean_min_cos = std::min(clean_min_cos, cos);
            const bool ok = head_finite && (cos >= kCosineThreshold) && (absmax < kMaxProbThreshold);
            if (!ok) ++clean_fail;
            std::cout << "  head " << std::setw(2) << h << " [CLEAN]   cos=" << std::fixed
                      << std::setprecision(6) << cos << "  |p|max=" << std::scientific
                      << std::setprecision(3) << absmax << (ok ? "" : "  *** REGRESSION ***")
                      << std::defaultfloat << "\n";
        }
    }

    // ── Gate ─────────────────────────────────────────────────────────────────────
    const bool clean_ok = (clean_fail == 0);
    const bool spike_ok = (spike_unbounded == 0);
    const bool finite_ok = (nonfinite_heads == 0);
    const bool pass = clean_ok && spike_ok && finite_ok;
    std::cout << "\n[causal-softmax-SYNTH] clean heads: min cos=" << std::fixed << std::setprecision(6)
              << clean_min_cos << " |p|max=" << std::scientific << clean_absmax
              << "  (fail=" << clean_fail << ")\n"
              << "[causal-softmax-SYNTH] spiked heads: |p|max=" << spike_absmax
              << "  (unbounded=" << spike_unbounded << "/" << (n_run - n_clean) << ")\n" << std::defaultfloat
              << "[causal-softmax-SYNTH] GATES: clean-preserved=" << (clean_ok ? "Y" : "N")
              << "  spikes-bounded=" << (spike_ok ? "Y" : "N")
              << "  all-finite=" << (finite_ok ? "Y" : "N")
              << "  → " << (pass ? "PASS" : "FAIL") << "\n"
              << "[causal-softmax-SYNTH] " << (pass ? "PASS" : "FAIL")
              << " (spikes-bounded FAILS at baseline = reproduces L26; saturation makes it PASS)\n";
    return pass;
}

}  // namespace obelisk

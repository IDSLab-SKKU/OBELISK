// softmax_l13 — OBELISK softmax (THOR-calibrated constants from
// reference/pytorch_refs/thor/eval_4task.py, HE path from THOR softmax.py).
//
// Per-layer variant (layer_id selects sm1 vs sm2):
//   sm1 (layer != 2): shifted = (Score − kSm1Mid)/32, P_EXP1, l=2 → 1× update_inv_D
//   sm2 (layer == 2): shifted = Score/64,            P_EXP2, l=4 → 2× update_inv_D
//
// Input contract: Score = Q·K^T / √HD (1/√HD folded into W_Q/W_K offline).

#include "softmax_l13.cuh"
#include "softmax_exp_c_table.cuh"  // per-(layer,head) exp_c calibration table
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (Phase 0 primitive)
#include "encode_scalar.cuh"        // primitives::encode_scalar
#include "modswitch.cuh"            // primitives::modswitch_align_inplace / to_match_inplace
#include "complex_pairing.cuh"      // primitives::pack_pair / unpack_pair (he_inv FLB)
#include "bts.cuh"                  // Bts / BtsParams (he_inv_ceiling_sweep)
#include "ckks_params.cuh"          // CkksParams::default_preset (he_inv_ceiling_sweep)

#include "phantom.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

// ── OBELISK he_inv boot timer (measurement-only; OBELISK_SMBOOT_TIME=1). ──
// Times every bts.apply in softmax, separating the he_inv Newton-iteration
// boots (an + bn — PAIRABLE within a head via pack_pair, currently done as 2
// real boots) from the other softmax boots (row-sum / summation). Dumps totals
// at process exit. Inert when unset (deploy byte-identical).
namespace obelisk_smboot {
struct T { double pair_s = 0, other_s = 0; long pair_n = 0, other_n = 0; bool on;
    T() { on = std::getenv("OBELISK_SMBOOT_TIME") != nullptr; }
    ~T() { if (on) std::cout << "[smboot-time] he_inv-pairable(an,bn) boots=" << pair_n
              << " total=" << pair_s << " s  |  other-sm boots=" << other_n
              << " total=" << other_s << " s\n" << std::flush; } };
inline T& timer() { static T t; return t; }
inline PhantomCiphertext timed(obelisk::Bts& bts, const PhantomCiphertext& ct, bool pairable) {
    T& tm = timer();
    if (!tm.on) return bts.apply(ct);
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    PhantomCiphertext r = bts.apply(ct);
    cudaDeviceSynchronize();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pairable) { tm.pair_s += dt; tm.pair_n++; } else { tm.other_s += dt; tm.other_n++; }
    return r;
}
}  // namespace obelisk_smboot

// ═══════════════════════════════════════════════════════════════════════
//  Private helpers (formerly softmax_common.{cuh,cu}). Inlined here once
//  softmax_l13 became the sole consumer — separate library/files were
//  pure indirection. Kept in the original  obelisk::blocks::softmax_common
//  namespace so all existing call sites resolve via the `common =` alias
//  declared below.
// ═══════════════════════════════════════════════════════════════════════
namespace obelisk::blocks::softmax_common {

// ─── Tracing (env: OBELISK_SOFTMAX_TRACE=1) ───────────────────────────
inline bool trace_enabled() {
    static const bool en = (std::getenv("OBELISK_SOFTMAX_TRACE") != nullptr);
    return en;
}
inline void trace(const char* step, std::size_t before, std::size_t after) {
    if (trace_enabled()) {
        std::cout << "  [level " << step << "] before=" << before
                  << "  after=" << after << "\n";
    }
}
inline bool diag_enabled() {
    static const bool en = (std::getenv("OBELISK_SOFTMAX_DIAG") != nullptr);
    return en;
}

// ─── CKKS helpers ─────────────────────────────────────────────────────
// Thin wrapper preserving the softmax_common:: interface; encode logic lives
// in 0_primitives/encode_scalar.
inline PhantomPlaintext encode_scalar(CkksContext& ctx,
                                      double value,
                                      std::size_t chain_index,
                                      double scale) {
    return obelisk::primitives::encode_scalar(ctx, value, chain_index, scale);
}

inline void modswitch_to_lowest(const PhantomContext& pctx,
                                PhantomCiphertext& ct) {
    while (ct.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, ct);
    }
}

inline void modswitch_down_to(const PhantomContext& pctx,
                              PhantomCiphertext& ct,
                              std::size_t target_coeff_size) {
    while (ct.coeff_modulus_size() > target_coeff_size) {
        mod_switch_to_next_inplace(pctx, ct);
    }
}

// ─── Input validation ─────────────────────────────────────────────────
inline void check_inputs(const std::vector<Tensor>& input,
                         const AttentionConfig& cfg,
                         std::size_t batch,
                         std::size_t seq_len,
                         std::size_t sparse_slots) {
    if (cfg.hidden() != cfg.num_heads * cfg.head_dim) {
        throw std::runtime_error("softmax: cfg.hidden() != num_heads*head_dim");
    }
    if (input.size() != cfg.num_heads) {
        throw std::runtime_error(
            "softmax: input.size()=" + std::to_string(input.size()) +
            " != cfg.num_heads=" + std::to_string(cfg.num_heads));
    }
    for (std::size_t h = 0; h < input.size(); ++h) {
        if (input[h].size() != seq_len) {
            throw std::runtime_error(
                "softmax: input[" + std::to_string(h) + "].size()=" +
                std::to_string(input[h].size()) +
                " != seq_len=" + std::to_string(seq_len));
        }
    }
    if (batch * seq_len != sparse_slots) {
        throw std::runtime_error(
            "softmax: batch*seq_len=" + std::to_string(batch * seq_len) +
            " != sparse_slots=" + std::to_string(sparse_slots));
    }
}

// ─── Goldschmidt 1/x with optional mid-iteration BTS ──────────────────
inline PhantomCiphertext goldschmidt_inverse(CkksContext& ctx,
                                             const PhantomCiphertext& x_in,
                                             int iter,
                                             const PhantomRelinKey& relin,
                                             double canonical_scale,
                                             Bts* bts_engine,
                                             int bts_at_iter) {
    const auto& pctx = ctx.context();
    const std::size_t chain_idx = x_in.chain_index();

    auto one_pt0 = encode_scalar(ctx, 1.0, chain_idx, canonical_scale);
    PhantomCiphertext y = sub_plain(pctx, x_in, one_pt0);
    negate_inplace(pctx, y);
    y.set_scale(canonical_scale);

    PhantomCiphertext tmp = add_plain(pctx, y, one_pt0);
    PhantomCiphertext res = tmp;

    for (int i = 0; i < iter; ++i) {
        if (bts_engine && bts_at_iter > 0 && i == bts_at_iter) {
            constexpr double kBtsScale = 1.0 / 16.0;
            auto scale_pt = encode_scalar(ctx, kBtsScale,
                                          res.chain_index(), canonical_scale);
            multiply_plain_inplace(pctx, res, scale_pt);
            rescale_to_next_inplace(pctx, res);
            res.set_scale(canonical_scale);

            modswitch_to_lowest(pctx, y);
            modswitch_to_lowest(pctx, res);
            y.set_scale(canonical_scale);
            res.set_scale(canonical_scale);
            y   = bts_engine->apply(y);
            res = bts_engine->apply(res);
            y.set_scale(canonical_scale);
            res.set_scale(canonical_scale);

            auto unscale_pt = encode_scalar(ctx, 1.0 / kBtsScale,
                                            res.chain_index(), canonical_scale);
            multiply_plain_inplace(pctx, res, unscale_pt);
            rescale_to_next_inplace(pctx, res);
            res.set_scale(canonical_scale);
        }

        multiply_inplace(pctx, y, y);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);

        auto one_pt = encode_scalar(ctx, 1.0,
                                    y.chain_index(), canonical_scale);
        tmp = add_plain(pctx, y, one_pt);

        obelisk::primitives::modswitch_align_inplace(pctx, res, tmp);
        multiply_inplace(pctx, res, tmp);
        relinearize_inplace(pctx, res, relin);
        rescale_to_next_inplace(pctx, res);
        res.set_scale(canonical_scale);
    }

    return res;
}

}  // namespace obelisk::blocks::softmax_common

namespace obelisk::blocks::softmax_l13 {

namespace common = obelisk::blocks::softmax_common;

namespace {

// OBELISK sm1 exp poly (P_EXP1, low-to-high, from thor/eval_4task.py).
constexpr int kSm1ExpNumCoeffs = 16;   // deg-15
constexpr int kSm2ExpNumCoeffs = 16;   // deg-15

constexpr double kSm1ExpCoeffs[kSm1ExpNumCoeffs] = {
    0.0006522770224130905,
    0.005218196900295354,
    0.020873931555133732,
    0.05566510463488879,
    0.11128698173597897,
    0.1780344447042791,
    0.2379982262906916,
    0.27220647178765545,
    0.26787311936472025,
    0.23721029007596767,
    0.20618261949210986,
    0.15202099984697098,
    0.0670090353368128,
    0.03881607331549499,
    0.05948672763856172,
    0.032855468333339584,
};

// OBELISK sm2 exp poly (P_EXP2, low-to-high, from thor/eval_4task.py).
constexpr double kSm2ExpCoeffs[kSm2ExpNumCoeffs] = {
    8.615994668877663e-05,
    0.0006877176070101981,
    0.0027930565779849003,
    0.00749909544008294,
    0.014216636671807894,
    0.022268203231858744,
    0.03517495704921328,
    0.04217318306400685,
    0.02336452059478656,
    0.016604320800445653,
    0.04817928878801878,
    0.0397324053296174,
    -0.009262268572236316,
    -0.008386712802267769,
    0.014226972463907047,
    0.008201736399899691,
};

// DEPLOYED sm2 exp poly — DEG-11 (P_EXP2, low-to-high). Copied from
// softmax2_l13.cu's kSm2ExpCoeffs (the deployed sm2 block). This is the poly the
// OBELISK_SM1_DENOM64 path uses: deg-11 + 1 update_inv_D pass lands at L_out=3
// (vs the deg-15 array above which needs 2 updates → L_out=1). See block comment
// at sm1_denom64() and softmax2_l13.cu LEVEL CONTRACT.
constexpr int kSm2Deg11NumCoeffs = 12;   // deg-11
constexpr double kSm2Deg11ExpCoeffs[kSm2Deg11NumCoeffs] = {
    8.6159793567255026e-05,
    0.00068771848224159944,
    0.0027930963256543929,
    0.007498977565401359,
    0.014215211061580003,
    0.022272822496801577,
    0.035185529331158344,
    0.04209303463048366,
    0.023485771203205663,
    0.01732028450707452,
    0.046178575312360214,
    0.036300583669139803,
};

// Domain envelopes (THOR he_softmax1 / he_softmax2, reused without refit).
constexpr double kSm1Min = -27.2493;
constexpr double kSm1Max = 21.72692;
constexpr double kSm1Mid = (kSm1Min + kSm1Max) / 2.0;
constexpr double kSm1Scale = 32.0;
// kSm1InvEpsilon: the en-START of the delta-tracked NR (= the *assumed* value of
// σ·an at iteration 0). It controls TWO things:
//   (1) the smallest σ the iteration can invert before en exits the loop (floor
//       ≈ epsilon), and
//   (2) — the cross-task divergence cause — the en-schedule alignment with the
//       actual σ·an. en starts at epsilon ≪ σ, so for the first few iterations the
//       true σ·an (= bn_eff) races up to ~1 while en lags near 0. The per-iter
//       multiplier bn_temp = (en+1) − bn_eff then passes through a catastrophic
//       cancellation: two ~1 values differencing to ~1e-3, RIGHT AT the inline-BTS
//       iteration. BTS noise flips that tiny positive margin NEGATIVE → an → −1/σ →
//       downstream Goldschmidt diverges to ±1e31. The worst margin sits at a fixed
//       resonance σ≈0.146 (where bn_eff crosses en+1 exactly at the BTS iter); its
//       size scales ~linearly with epsilon (measured: 5e-4 @2^-15 → 0.03 @2^-9).
//       RTE L1 head-6 σ=0.151 / MRPC L8 σ=0.160 land on that resonance → divergence;
//       SST-2's sm1 σ stay off-resonance → it survived. This is NOT an algorithmic
//       ceiling (exact arithmetic inverts σ=0.5 fine); it is a noise-margin ceiling.
// ROOT CAUSE of the cross-task ceiling (measured, --he-inv-sweep[-narrow]
// at the production L=7 he_inv input). en starts at epsilon ≪ σ, so for the first
// iterations the TRUE σ·an (the ciphertext bn) races to ~1 while the HOST scalar en
// lags near 0. The per-iter multiplier bn_temp = (en+1)·bn_delta − bn is then a
// CATASTROPHIC CANCELLATION of two ~1·bn_delta values down to ~1e-3·bn_delta, and it
// lands at the LOWEST-level iteration (adjacent to the inline BTS). The CKKS noise on
// that tiny difference, amplified across the BTS, makes high-σ slots invert with a
// huge relerr (resonance peak σ≈0.15; RTE L1 head-6 σ=0.151 / MRPC L8 σ=0.160 sit on
// it). FAITHFUL per-head sweep (--he-inv-sweep-narrow, σ in a tight ±1.5× band like a
// real row-sum): nothing goes NEGATIVE, but a few high-σ TAIL slots blow up to
// relerr≫1 (worst 0.32 @σ=0.158, 1e8 @σ=0.4) — cascade poison. (The wide log-ramp
// sweep ALSO shows a hard negative flip, but that is a sweep artifact: packing 4
// decades of σ into one ct pushes the tiny-σ slots' an past BTS boundary_K and
// garbles the whole ct — it does not occur on real per-head σ.)
// CEILING-EXTENSION ATTEMPT: raising epsilon DOES extend the STANDALONE
// per-head he_inv ceiling — at 2^-11 the worst high-σ tail relerr drops 0.32 → 0.024
// @σ=0.158 (1e8 → 1.1 @σ=0.4; --he-inv-sweep-narrow), and --softmax stays cosine 1.0
// (the L=7 floor σ≈2.8e-4 still inverts, inv/σ 0.91→0.89). LEVEL-FREE (epsilon is just
// the host en-start; no extra BTS / iteration / level change).
//   BUT it does NOT rescue the real RTE-L1 cascade. Diagnosing the live layer-1 σ
//   (OBELISK_SOFTMAX_DIAG) shows the heads span [σ≈7.7e-5 FLOOR … σ≈0.15+ CEILING]
//   *simultaneously*, AND enter he_inv at L=6 (one level shallower than the L=7
//   single-block path → fewer NR iters). A single shared-en epsilon cannot serve a
//   ~2000× σ span: 2^-11 helps the ceiling heads but the floor heads under-converge
//   (inv/σ 0.55 @σ=7.7e-5,L=6) → row-sum |Σ−1| mean 0.24/max 0.74 → downstream LN var
//   explosion. RTE-L1 cos_a stays ≈1e-4 (mean|e|≈2.2e6) at BOTH 2^-15 and 2^-11. The
//   genuine cross-task fix is per-(layer,head) σ normalization (the exp_c table that
//   was moved to .bak for this test), NOT a single he_inv epsilon. Kept at the tuned
//   2^-15 baseline (no floor-head regression). Env OBELISK_SM1_INV_EPSILON=<v> to A/B.
constexpr double kSm1InvEpsilonDefault = 1.0 / 32768.0;  // 2^-15
double sm1_inv_epsilon() {
    if (const char* e = std::getenv("OBELISK_SM1_INV_EPSILON")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return kSm1InvEpsilonDefault;
}
constexpr double kSm1InvEpsilon = kSm1InvEpsilonDefault;

// sm1 exp_u scale-DOWN factor (cross-task divergence fix).
// Symmetric to sm2's sm2_exp_c() in softmax2_l13.cu, but here it is < 1: it
// scales exp_u DOWN before the row-sum, moving Σ into he_inv's valid window.
// Softmax is scale-invariant (out_i = (c·exp_u_i·inv_D)²/Σ(...) — c cancels in
// update_inv_D), so c affects ONLY the first he_inv's Σ magnitude, never the
// softmax result. Folded into the padding mask (apply_mask_inplace, exp_scale=c)
// so it is LEVEL-FREE (no extra BTS / rescale). Measured per-task worst Σmax was
// 0.151 (RTE L1) / 0.160 (MRPC L8) — 1.5-1.6× he_inv's ~0.1 ceiling, which is
// where the ceiling-overshoot divergence (→1e31) came from. Default 0.45 moves
// worst Σmax 0.16×0.45≈0.072 < 0.1, covering RTE/MRPC, while SST-2's sm1 Σmax
// (already <0.1) stays safely lower. Revert with OBELISK_SM1_EXP_C=1.
double sm1_exp_c() {
    if (const char* e = std::getenv("OBELISK_SM1_EXP_C")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return 0.45;
}

// ─── sm1 denom=64 representation (env: OBELISK_SM1_DENOM64=1, default OFF) ──────
// Correctness-neutral re-representation of the sm1 exp path. Default sm1 divides
// the (1/√HD-folded) score by 32 and evaluates the deg-15 kSm1ExpCoeffs poly fit
// for scale=32, mid=kSm1Mid. Peaked heads' shifted values can exceed the poly fit
// window (|shifted|>0.5) → extrapolation → row-sum Σ inflates → he_inv diverges
// cross-task. The denom=64 representation halves shifted (in-window) and uses the
// DEPLOYED-sm2 DEG-11 poly (kSm2Deg11ExpCoeffs, mid=0) + 1 update_inv_D pass
// (LEVER-3), landing at L_out=3. The denominator CANCELS in softmax
// (out_i = exp(true_logit_i)/Σ exp(true_logit_j)), so this computes the SAME true
// softmax — it only moves Σ into he_inv's valid window (measured RTE L1 head6 Σ
// 0.135 → 6.5e-6). exp_c lift (default 650) compensates the tiny exp_u (~1e-6,
// below the he_inv epsilon floor 2^-15) so Σ stays invertible. exp_c cancels in
// softmax exactly like denom (scale-invariance), so it is correctness-neutral too.
//
// Default OFF → the sm1 path is BYTE-IDENTICAL to before.
bool sm1_denom64() {
    static const bool en = [] {
        const char* e = std::getenv("OBELISK_SM1_DENOM64");
        return e != nullptr && std::string(e) != "0";
    }();
    return en;
}

// exp_c lift for the denom=64 path (env: OBELISK_SM1_DENOM64_EXPC, default 650).
// Applied as an integer scalar (level-free) on exp_u so it works whether or not a
// padding mask is present (the --softmax block test passes key_mask=nullptr, so
// the mask-fold path is not exercised; this lift fires regardless).
std::uint64_t sm1_denom64_exp_c() {
    if (const char* e = std::getenv("OBELISK_SM1_DENOM64_EXPC")) {
        const long v = std::atol(e);
        if (v > 0) return static_cast<std::uint64_t>(v);
    }
    // 650: validated (plaintext faithful-cascade) to center ALL (task,layer,head)
    // σ inside he_inv's window; feasible range [243,1763]. See sm1_denom64() note.
    return 650ULL;
}

constexpr double kSm2Min = -70.0;
constexpr double kSm2Max = 70.0;
constexpr double kSm2Mid = (kSm2Min + kSm2Max) / 2.0;  // 0
constexpr double kSm2Scale = 64.0;
constexpr double kSm2InvEpsilon = 1.0 / 262144.0;  // 2^-18

constexpr double kInternalAlpha = 0.1;
constexpr double kOutputAlpha = 0.01;
// Env-overridable output-alpha for he_inv precision A/B.
// Set OBELISK_SOFTMAX_OUTPUT_ALPHA=0.001 for tighter inverse precision.
double softmax_output_alpha() {
    if (const char* e = std::getenv("OBELISK_SOFTMAX_OUTPUT_ALPHA")) {
        const double v = std::atof(e);
        if (v > 0.0 && v < 1.0) return v;
    }
    return kOutputAlpha;  // 0.01 default — unchanged behavior
}

struct SoftmaxVariant {
    const double* exp_coeffs;
    int n_coeffs;       // 12 (deg-11, sm1) or 16 (deg-15, sm2)
    double mid;
    double scale;
    double inv_epsilon;
    int n_update_loop;  // log2(l) - 1: sm1=0 (l=2), sm2=1 (l=4)
};

constexpr SoftmaxVariant kSm1Variant = {
    kSm1ExpCoeffs, kSm1ExpNumCoeffs, kSm1Mid, kSm1Scale, kSm1InvEpsilon, 0,
};
constexpr SoftmaxVariant kSm2Variant = {
    kSm2ExpCoeffs, kSm2ExpNumCoeffs, kSm2Mid, kSm2Scale, kSm2InvEpsilon, 1,
};

const SoftmaxVariant& variant_for_layer(std::size_t layer_id) {
    return layer_id == 2 ? kSm2Variant : kSm1Variant;
}

bool bts_sigma_only_enabled() {
    static const bool en =
        (std::getenv("OBELISK_SOFTMAX_BTS_SIGMA_ONLY") != nullptr);
    return en;
}

// Inline he_inv BTS when an.L < this. Env override:
//   OBELISK_HE_INV_BTS_MIN_L=<n>  — fixed threshold (legacy).
// Default (no env): auto-adapt to input bn level so ~3 NR iters complete before
// BTS, preserving the scale_adjust cap invariant across input L variations.
// At L_bn=6 (L_in=12 path) → returns 4; at L_bn=7 (L_in=13 path) → returns 5.
// Below L_bn=6, falls back to 4 (legacy minimum).
std::size_t he_inv_bts_min_L(std::size_t bn_input_L = 0) {
    if (const char* e = std::getenv("OBELISK_HE_INV_BTS_MIN_L")) {
        const long n = std::atol(e);
        return n >= 2 ? static_cast<std::size_t>(n) : 4;
    }
    if (bn_input_L >= 6) return bn_input_L - 2;
    return 4;
}

// THOR he_softmax (complex pack): mult_int_scalar(exp, int(1/(2*D_delta)) + 1).
std::uint64_t thor_complex_delta_int_factor(double delta) {
    return static_cast<std::uint64_t>(1.0 / (2.0 * delta)) + 1ULL;
}

// Real-only anti-diag: same ct·inv step without complex fold; int(1/δ) matches
// measured row-sum scale (~2× vs int(1/(2δ))+1 when δ≈new_inv.delta).
std::uint64_t thor_antidiag_final_int_factor(double delta) {
    return std::max<std::uint64_t>(static_cast<std::uint64_t>(1.0 / delta), 1ULL);
}

// Outlier heads (layer-0 h3/h10): σ has tiny slots → tighten NR and BTS σ only.
constexpr double kOutlierInvAlpha     = 1e-4;
constexpr std::uint64_t kOutlierSigmaBoost = 4096ULL;  // int mult before σ he_inv (0-level)

std::uint64_t final_int_factor(double new_inv_delta, bool /*outlier*/) {
    return thor_antidiag_final_int_factor(new_inv_delta);
}

// Cap THOR scale_adjust when bn_delta is tiny (avoids 1/(δ·4) blow-up).
std::uint64_t capped_scale_adjust(double bn_delta, double divisor, std::uint64_t cap) {
    const std::uint64_t adj = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(1.0 / (bn_delta * divisor)), 1ULL);
    return std::min(adj, cap);
}

constexpr double kPostBtsScale = 1.0 / (16.0 * 1.2);  // THOR: 1/2**4/1.2

// Pin output ct to target_output_L. CKKS can only drop moduli; if L < target,
// bootstrap once then modswitch down.
std::size_t slot_index(std::size_t b, std::size_t sq, std::size_t batch) {
    return sq * batch + b;
}

double decode_slot(CkksContext& ctx, const PhantomCiphertext& ct,
                   std::size_t b, std::size_t sq, std::size_t batch) {
    PhantomPlaintext pt;
    ctx.secret_key().decrypt(ctx.context(), ct, pt);
    std::vector<double> slots;
    ctx.encoder().decode(ctx.context(), pt, slots);
    return slots[slot_index(b, sq, batch)];
}

void diag_print_slot(CkksContext& ctx, const char* label,
                     const PhantomCiphertext& ct,
                     std::size_t b, std::size_t sq, std::size_t batch) {
    std::cout << "  [diag] " << std::setw(22) << std::left << label
              << " slot(b=" << b << ",sq=" << sq << ")="
              << std::scientific << std::setprecision(6)
              << decode_slot(ctx, ct, b, sq, batch) << std::defaultfloat
              << "  L=" << ct.coeff_modulus_size() << "\n";
}

// ─── Accuracy corrections (env, default OFF → deployed path unchanged) ───
// OBELISK_SOFTMAX_REAL_PROJECT=1: after each unpaired softmax boot on the inverse
//   path (update_inv_D summation, renorm input), keep only the real part
//   (ct + conj(ct) = 2·Re). The real bootstrap leaves an imaginary seed that a
//   later ct·ct turns into real error; the paired he_inv boot already strips it
//   in its unpack. The ×2 is folded into an existing constant, so no level is added.
// OBELISK_SOFTMAX_IMAG_DIAG=1: decrypt-only probe of the imaginary part at those
//   boots (complex decode; the deployed diagnostics decode the real part only).
bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::string(v) != "0";
}
bool softmax_real_project_enabled() {
    static const bool v = env_flag_on("OBELISK_SOFTMAX_REAL_PROJECT");
    return v;
}
bool softmax_imag_diag_enabled() {
    static const bool v = env_flag_on("OBELISK_SOFTMAX_IMAG_DIAG");
    return v;
}
// OBELISK_SOFTMAX_RENORM_CENTER=1: boot the renorm input as (x − 1) and add 1 back.
//   The boot's sine step shrinks the slot mean (DC) of its input by K·DC³
//   (K = (2π/32)²/6), and the renorm input sits near 1, so without centering every
//   row comes out ~0.5% too large. Plaintext adds only, no level.
bool softmax_renorm_center_enabled() {
    static const bool v = env_flag_on("OBELISK_SOFTMAX_RENORM_CENTER");
    return v;
}
void diag_imag(CkksContext& ctx, const PhantomCiphertext& ct, const char* tag) {
    PhantomPlaintext pt;
    ctx.secret_key().decrypt(ctx.context(), ct, pt);
    std::vector<std::complex<double>> z;
    ctx.encoder().decode(ctx.context(), pt, z);
    double max_im = 0.0, ss_im = 0.0, max_re = 0.0, min_re = 1e300;
    for (const auto& v : z) {
        max_im = std::max(max_im, std::abs(v.imag()));
        ss_im += v.imag() * v.imag();
        max_re = std::max(max_re, std::abs(v.real()));
        min_re = std::min(min_re, v.real());
    }
    std::cout << "  [imag-diag] " << std::setw(20) << std::left << tag << std::right
              << " L=" << ct.coeff_modulus_size() << std::scientific << std::setprecision(3)
              << "  max|Im|=" << max_im
              << "  rms|Im|=" << std::sqrt(ss_im / static_cast<double>(z.size()))
              << "  min Re=" << min_re << "  max|Re|=" << max_re
              << std::defaultfloat << "\n";
}

// Σ_i decode(out[i]) at fixed (b,sq); reports worst rows and scale factor vs 1.
void diag_analyze_row_sums(CkksContext& ctx,
                           const std::vector<PhantomCiphertext>& out,
                           std::size_t batch, std::size_t seq_len) {
    const std::size_t n_slots = batch * seq_len;
    std::vector<double> row_sum(n_slots, 0.0);
    for (std::size_t i = 0; i < out.size(); ++i) {
        PhantomPlaintext pt;
        ctx.secret_key().decrypt(ctx.context(), out[i], pt);
        std::vector<double> slots;
        ctx.encoder().decode(ctx.context(), pt, slots);
        for (std::size_t s = 0; s < n_slots; ++s) {
            row_sum[s] += slots[s];
        }
    }

    struct RowErr {
        double err;
        double sum;
        std::size_t b;
        std::size_t sq;
    };
    std::vector<RowErr> errs;
    errs.reserve(n_slots);
    double mean_err = 0.0;
    for (std::size_t sq = 0; sq < seq_len; ++sq) {
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t s = slot_index(b, sq, batch);
            const double e = std::abs(row_sum[s] - 1.0);
            mean_err += e;
            errs.push_back({e, row_sum[s], b, sq});
        }
    }
    mean_err /= static_cast<double>(n_slots);
    std::sort(errs.begin(), errs.end(),
              [](const RowErr& a, const RowErr& b) { return a.err > b.err; });

    std::cout << "[diag] row_sum over " << n_slots << " (b,sq) rows: "
              << "mean|sum-1|=" << std::scientific << mean_err
              << "  max|sum-1|=" << errs[0].err << std::defaultfloat << "\n";
    std::cout << "[diag] top-5 worst rows (HE sum, factor vs 1):\n";
    for (std::size_t k = 0; k < std::min<std::size_t>(5, errs.size()); ++k) {
        std::cout << "    #" << k << " (b=" << errs[k].b << ", sq=" << errs[k].sq
                  << ")  sum=" << std::scientific << errs[k].sum
                  << "  |sum-1|=" << errs[k].err
                  << "  scale=" << errs[k].sum << std::defaultfloat << "\n";
    }
}

void drain_ct_to_target_L(const PhantomContext& pctx,
                          PhantomCiphertext& ct,
                          std::size_t target_L) {
    if (ct.coeff_modulus_size() > target_L) {
        common::modswitch_down_to(pctx, ct, target_L);
    }
}

PhantomPlaintext encode_scalar(CkksContext& ctx, double value,
                               std::size_t chain_index, double scale) {
    return common::encode_scalar(ctx, value, chain_index, scale);
}

void square_in_place(const PhantomContext& pctx, const PhantomRelinKey& relin,
                     PhantomCiphertext& ct, double canonical_scale) {
    const PhantomCiphertext op = ct;
    multiply_inplace(pctx, ct, op);
    relinearize_inplace(pctx, ct, relin);
    rescale_to_next_inplace(pctx, ct);
    ct.set_scale(canonical_scale);
}

PhantomCiphertext mult_const(CkksContext& ctx, const PhantomCiphertext& ct,
                             double coeff, double canonical_scale) {
    const auto& pctx = ctx.context();
    PhantomPlaintext pt = encode_scalar(ctx, coeff, ct.chain_index(), canonical_scale);
    PhantomCiphertext out = ct;
    multiply_plain_inplace(pctx, out, pt);
    rescale_to_next_inplace(pctx, out);
    out.set_scale(canonical_scale);
    return out;
}

// ─── Padding mask (level-free, scale-1) ──────────────────────────────────
// Encode the public 0/1 key mask as a plaintext at SCALE 1 and the given chain
// then multiply it into `ct` IN PLACE with NO rescale. result.scale =
// ct.scale · 1 = ct.scale, so no level is consumed and no BTS is added.
//
// SLOT LAYOUT (anti-diag): in query-offset ciphertext `i`, slot[sq·B + b] holds
// KEY position (sq + i) mod S of batch b. The caller passes the BASE mask
// `mask_base[sk·B + b] = key_mask[b, key=sk]` (key-position layout). For ct `i`
// the APPLIED mask must therefore be rotated: applied[sq·B+b] =
// mask_base[((sq+i)%S)·B + b]. We build that gather on the host (plaintext, free)
// per `i` and encode at scale 1.
std::vector<double> build_rotated_mask(const std::vector<double>& mask_base,
                                       std::size_t i,
                                       std::size_t batch, std::size_t seq_len) {
    std::vector<double> applied(batch * seq_len, 0.0);
    for (std::size_t sq = 0; sq < seq_len; ++sq) {
        const std::size_t sk = (sq + i) % seq_len;     // KEY position in this ct
        const std::size_t dst = sq * batch;
        const std::size_t src = sk * batch;
        for (std::size_t b = 0; b < batch; ++b) {
            applied[dst + b] = mask_base[src + b];
        }
    }
    return applied;
}

// MASK SCALE / LEVEL NOTE — see softmax2_l13.cu for the measured rationale. In
// this phantom fork a per-slot 0/1 mask encoded at scale 1 decodes to all zeros
// (integer-coeff rounding), and at scale Δ=2^46 the product overflows the prime
// unless rescaled, so faithful masking costs exactly ONE rescale (1 level). No
// BTS is added. (sm1 is rotation-free / single-update; for the sm1 `--softmax`
// test key_mask is nullptr so this path is not exercised there.)
void apply_mask_inplace(CkksContext& ctx, PhantomCiphertext& ct,
                        const std::vector<double>& mask_base,
                        std::size_t i, std::size_t batch, std::size_t seq_len,
                        double canonical_scale, double exp_scale = 1.0) {
    const auto& pctx = ctx.context();
    std::vector<double> applied =
        build_rotated_mask(mask_base, i, batch, seq_len);
    if (exp_scale != 1.0) {
        for (double& v : applied) v *= exp_scale;
    }
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), applied, canonical_scale, pt,
                         ct.chain_index());
    multiply_plain_inplace(pctx, ct, pt);   // scale → s·Δ
    rescale_to_next_inplace(pctx, ct);      // back to ~Δ (costs 1 level)
    ct.set_scale(canonical_scale);
}

// Align two ciphertexts to the same chain_index by dropping the one with more
// levels down to the other's level. Delegates to the modswitch primitive.
void align_levels(const PhantomContext& pctx,
                  PhantomCiphertext& a, PhantomCiphertext& b) {
    obelisk::primitives::modswitch_align_inplace(pctx, a, b);
}

// Drop every ct to the shallowest level in the vector (min coeff modulus size).
void align_vector_to_shallowest_L(const PhantomContext& pctx,
                                 std::vector<PhantomCiphertext>& cts) {
    if (cts.empty()) return;
    std::size_t target_L = cts[0].coeff_modulus_size();
    for (const auto& ct : cts) {
        target_L = std::min(target_L, ct.coeff_modulus_size());
    }
    for (auto& ct : cts) {
        common::modswitch_down_to(pctx, ct, target_L);
    }
}

PhantomCiphertext ct_ct_mult(const PhantomContext& pctx,
                             const PhantomRelinKey& relin,
                             PhantomCiphertext a, PhantomCiphertext b,
                             double canonical_scale) {
    align_levels(pctx, a, b);
    PhantomCiphertext out = a;
    multiply_inplace(pctx, out, b);
    relinearize_inplace(pctx, out, relin);
    rescale_to_next_inplace(pctx, out);
    out.set_scale(canonical_scale);
    return out;
}

// ─── PS evaluator (handles deg-11 and deg-15) ────────────────────────────
// deg-11 (n_coeffs=12, 3 chunks): result = chunk0 + x⁴·chunk1 + x⁸·chunk2
//                                 — 1 level cheaper than deg-15
// deg-15 (n_coeffs=16, 4 chunks): result = (chunk0 + x⁴·chunk1) +
//                                          x⁸·(chunk2 + x⁴·chunk3)
PhantomCiphertext eval_exp_poly(CkksContext& ctx,
                                const PhantomRelinKey& relin,
                                PhantomCiphertext s,
                                const double* coeffs,
                                int n_coeffs,
                                double canonical_scale) {
    const auto& pctx = ctx.context();
    const double* C = coeffs;
    if (n_coeffs != 12 && n_coeffs != 16) {
        throw std::runtime_error("eval_exp_poly: only deg-11 (12 coeffs) and "
                                 "deg-15 (16 coeffs) supported");
    }
    const int n_chunks = n_coeffs / 4;  // 3 or 4

    PhantomCiphertext x  = s;
    PhantomCiphertext x2 = s;
    square_in_place(pctx, relin, x2, canonical_scale);

    PhantomCiphertext x3;
    {
        PhantomCiphertext x_ms = x;
        obelisk::primitives::modswitch_to_match_inplace(pctx, x_ms, x2);
        x3 = x2;
        multiply_inplace(pctx, x3, x_ms);
        relinearize_inplace(pctx, x3, relin);
        rescale_to_next_inplace(pctx, x3);
        x3.set_scale(canonical_scale);
    }

    PhantomCiphertext x4 = x2;
    square_in_place(pctx, relin, x4, canonical_scale);

    PhantomCiphertext x8 = x4;
    square_in_place(pctx, relin, x8, canonical_scale);

    auto eval_chunk = [&](int k) -> PhantomCiphertext {
        PhantomCiphertext acc = mult_const(ctx, x3, C[4*k + 3], canonical_scale);
        PhantomCiphertext term2 = mult_const(ctx, x2, C[4*k + 2], canonical_scale);
        obelisk::primitives::modswitch_to_match_inplace(pctx, term2, acc);
        add_inplace(pctx, acc, term2);

        PhantomCiphertext term1 = mult_const(ctx, x, C[4*k + 1], canonical_scale);
        obelisk::primitives::modswitch_to_match_inplace(pctx, term1, acc);
        add_inplace(pctx, acc, term1);

        PhantomPlaintext pt0 = encode_scalar(ctx, C[4*k], acc.chain_index(), canonical_scale);
        add_plain_inplace(pctx, acc, pt0);
        return acc;
    };

    auto gs1_eval = [&](PhantomCiphertext low_chunk,
                        PhantomCiphertext high_chunk,
                        PhantomCiphertext x4_ref) -> PhantomCiphertext {
        obelisk::primitives::modswitch_align_inplace(pctx, high_chunk, x4_ref);
        PhantomCiphertext prod = high_chunk;
        multiply_inplace(pctx, prod, x4_ref);
        relinearize_inplace(pctx, prod, relin);
        rescale_to_next_inplace(pctx, prod);
        prod.set_scale(canonical_scale);
        obelisk::primitives::modswitch_align_inplace(pctx, prod, low_chunk);
        add_inplace(pctx, low_chunk, prod);
        return low_chunk;
    };

    PhantomCiphertext chunk0 = eval_chunk(0);
    PhantomCiphertext chunk1 = eval_chunk(1);
    PhantomCiphertext chunk2 = eval_chunk(2);

    PhantomCiphertext gs1_0 = gs1_eval(chunk0, chunk1, x4);

    // For deg-11 (3 chunks): high_part = x⁸ · chunk2 (no inner gs1_eval).
    // For deg-15 (4 chunks): high_part = x⁸ · (chunk2 + x⁴·chunk3).
    PhantomCiphertext high_part;
    if (n_chunks == 4) {
        PhantomCiphertext chunk3 = eval_chunk(3);
        high_part = gs1_eval(chunk2, chunk3, x4);
    } else {
        high_part = std::move(chunk2);
    }

    obelisk::primitives::modswitch_align_inplace(pctx, high_part, x8);
    PhantomCiphertext final_prod = high_part;
    multiply_inplace(pctx, final_prod, x8);
    relinearize_inplace(pctx, final_prod, relin);
    rescale_to_next_inplace(pctx, final_prod);
    final_prod.set_scale(canonical_scale);

    obelisk::primitives::modswitch_align_inplace(pctx, final_prod, gs1_0);
    add_inplace(pctx, gs1_0, final_prod);
    return gs1_0;
}

// ─── THOR he_inv port ────────────────────────────────────────────────────
// Faithful port of THOR/src/thor/nonlinear/softmax.py:he_inv (lines 122-178).
// Removes complex-packing tricks (imult/conjugate denoising) since OBELISK
// uses real-only packing per head.
//
// Inputs: an_init (numerator, usually encrypted 1), bn_init (denominator = sigma_exp).
// Software-side `delta` tracks accumulated integer scalings so we can apply
// `multiply_int_scalar_inplace` (Phase 0, 0-level) without losing semantics.
//
// Output: ciphertext approximating an_init / bn_init, with output_delta tracking
// the residual integer-scalar factor (final value = ct_decode / output_delta).
struct InvResult {
    PhantomCiphertext ct;
    double delta;
    double output_precision;
};

InvResult he_inv(CkksContext& ctx, Bts& bts,
                 const PhantomRelinKey& relin,
                 PhantomCiphertext an_init, PhantomCiphertext bn_init,
                 double epsilon, double alpha,
                 double canonical_scale,
                 bool force_sigma_bts_only = false) {
    const auto& pctx = ctx.context();

    PhantomCiphertext an = std::move(an_init);
    PhantomCiphertext bn = std::move(bn_init);
    double an_delta = 1.0;
    double bn_delta = 1.0;
    double en = epsilon;
    int iter = 0;

    // Capture initial bn level so BTS trigger adapts to input L (preserves the
    // "3 NR iters before BTS" invariant across L_in=12/13 paths).
    const std::size_t bn_initial_L = bn.coeff_modulus_size();
    const std::size_t bts_trigger_L = he_inv_bts_min_L(bn_initial_L);

    // Per-iteration diagnostic (OBELISK_HE_INV_DIAG=<slot>): decrypt an/bn at the
    // probe slot each iter and print effective an, bn(=σ·an), bn_temp. Pinpoints
    // the iteration where the sign flips. Slow (decrypts per iter) — diag only.
    const long diag_slot = [] {
        if (const char* e = std::getenv("OBELISK_HE_INV_DIAG")) return std::atol(e);
        return -1L;
    }();
    auto diag_dec = [&](const PhantomCiphertext& ct) -> double {
        PhantomPlaintext pt;
        auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), ct, pt);
        std::vector<double> s;
        ctx.encoder().decode(ctx.context(), pt, s);
        return s[static_cast<std::size_t>(diag_slot)];
    };

    while (en < 1.0 - alpha && iter < 30) {  // safety cap
        // ─── Inline bootstrap path (when level too low) ────────────────
        // Faithful port of THOR softmax.py:128-151. We drop the complex-packing
        // tricks (imult/conjugate) since OBELISK uses real-only packing, but
        // preserve the *16 pre-BTS / *(1/(16·1.2)) post-BTS noise-tolerance
        // scaling that THOR uses.
        if (an.coeff_modulus_size() < bts_trigger_L) {
            // THOR: scale_adjust = int(1/(bn.delta * 4) / 2)
            const std::uint64_t scale_adjust =
                capped_scale_adjust(bn_delta, 4.0, 4096ULL);

            if (scale_adjust > 1) {
                multiply_int_scalar_inplace(pctx, bn, scale_adjust);
                bn_delta *= static_cast<double>(scale_adjust);
            }

            align_levels(pctx, an, bn);

            multiply_int_scalar_inplace(pctx, an, 16ULL);
            an_delta *= 16.0;
            multiply_int_scalar_inplace(pctx, bn, 16ULL);
            bn_delta *= 16.0;

            if (force_sigma_bts_only || bts_sigma_only_enabled()) {
                // BTS on sum CT (bn = σ) only; refresh encrypted 1 at bn's level.
                common::modswitch_to_lowest(pctx, bn);
                bn = obelisk_smboot::timed(bts, bn, /*pairable=*/false);   // sigma-only (not deployed)
                bn.set_scale(canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                bn_delta *= kPostBtsScale;

                PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, bn.chain_index(),
                                                        bn.scale());
                PhantomCiphertext one_ct;
                ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
                an = std::move(one_ct);
                an_delta = 1.0;
            } else if (std::getenv("OBELISK_HEINV_PAIR") == nullptr ||
                       std::string(std::getenv("OBELISK_HEINV_PAIR")) != "0") {
                // FLB (he_inv): an, bn are two independent real ct booted at the
                // same point → pack into ONE complex boot (2 real boots → 1),
                // lossless. unpack_pair returns 2·boot(an), 2·boot(bn); absorb the
                // ×2 by using kPostBtsScale·0.5 so the result is bit-identical to
                // the two-boot path (both an & bn scale by 2·(kPostBtsScale/2)).
                // DEFAULT ON (deployed single path): this makes the softmax-internal
                // partial bootstrap HYBRID — the two he_inv boots pair complex, the
                // row-sum boot stays real (paper Tables 2-3 mark it H). =0 disables.
                common::modswitch_to_lowest(pctx, an);
                common::modswitch_to_lowest(pctx, bn);
                an.set_scale(canonical_scale);
                bn.set_scale(canonical_scale);
                PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, an, bn);
                z.set_scale(canonical_scale);
                z = obelisk_smboot::timed(bts, z, /*pairable=*/true);   // 1 complex boot
                z.set_scale(canonical_scale);
                obelisk::primitives::unpack_pair(ctx, z, bts.galois_keys(), an, bn);
                an.set_scale(canonical_scale);
                bn.set_scale(canonical_scale);
                an = mult_const(ctx, an, kPostBtsScale * 0.5, canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale * 0.5, canonical_scale);
                an_delta *= kPostBtsScale;
                bn_delta *= kPostBtsScale;
            } else {
                common::modswitch_to_lowest(pctx, an);
                an = obelisk_smboot::timed(bts, an, /*pairable=*/true);   // he_inv numerator
                an.set_scale(canonical_scale);
                common::modswitch_to_lowest(pctx, bn);
                bn = obelisk_smboot::timed(bts, bn, /*pairable=*/true);   // he_inv denominator
                bn.set_scale(canonical_scale);
                an = mult_const(ctx, an, kPostBtsScale, canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                an_delta *= kPostBtsScale;
                bn_delta *= kPostBtsScale;
            }
        }

        // Per-iteration delta bookkeeping. Kept (not a scratch probe): bn_delta
        // SQUARES every NR step and is only restored inside the bootstrap
        // branch, so its trajectory is what distinguishes a healthy run from
        // a collapsing one.
        if (diag_slot >= 0) {
            std::cout << "  [he_inv-boot] pre-NR an_delta=" << an_delta
                      << " bn_delta=" << bn_delta
                      << " L(an)=" << an.coeff_modulus_size() << "\n";
        }
        ++iter;
        const double kn = 2.0 / (en + 1.0);
        const double shift_val = -2.0 / kn * bn_delta;  // = -(en+1)·bn_delta

        // bn_temp = -(bn + shift)  [shift is plaintext scalar]
        PhantomCiphertext bn_temp = bn;
        PhantomPlaintext shift_pt = encode_scalar(ctx, shift_val,
                                                  bn_temp.chain_index(),
                                                  bn_temp.scale());
        add_plain_inplace(pctx, bn_temp, shift_pt);
        negate_inplace(pctx, bn_temp);
        const double bn_temp_delta = bn_delta;

        // an_new = an · bn_temp  (then delta /= kn²)
        // Make a copy for an's update (bn_temp will be reused for bn's update)
        PhantomCiphertext bn_temp_for_an = bn_temp;
        an = ct_ct_mult(pctx, relin, std::move(an), std::move(bn_temp_for_an),
                        canonical_scale);
        an_delta = an_delta * bn_temp_delta / (kn * kn);

        // bn_new = bn · bn_temp  (then delta /= kn²)
        bn = ct_ct_mult(pctx, relin, std::move(bn), std::move(bn_temp),
                        canonical_scale);
        bn_delta = bn_delta * bn_temp_delta / (kn * kn);

        // Update en convergence
        en = kn * en * (2.0 - kn * en);

        if (diag_slot >= 0) {
            const double an_eff = diag_dec(an) / an_delta;
            const double bn_eff = diag_dec(bn) / bn_delta;
            std::cout << "  [he_inv-diag] it=" << iter
                      << " L(an)=" << an.coeff_modulus_size()
                      << " en=" << std::fixed << std::setprecision(5) << en
                      << " kn=" << kn
                      << std::scientific << std::setprecision(4)
                      << " an_eff=" << an_eff << " bn_eff(σ·an)=" << bn_eff
                      << " an_delta=" << an_delta
                      << " bn_delta=" << bn_delta
                      << std::defaultfloat
                      << (an_eff < 0 ? "   <-- an NEGATIVE" : "") << "\n";
        }

        // ─── Periodic scale adjust ────────────────────────────────────
        // THOR: scale_adjust = int(1/bn.delta/2**8); apply if > 1
        const std::uint64_t scale_adjust =
            capped_scale_adjust(bn_delta, 256.0, 4096ULL);
        if (scale_adjust > 1) {
            multiply_int_scalar_inplace(pctx, bn, scale_adjust);
            bn_delta *= static_cast<double>(scale_adjust);
            multiply_int_scalar_inplace(pctx, an, scale_adjust);
            an_delta *= static_cast<double>(scale_adjust);
        }
    }

    return InvResult{std::move(an), an_delta, en};
}

// Goldschmidt iteration budget: each iter drops ~2 levels on `res`; keep `reserve`
// levels for downstream ct·ct (final_mul + margin).
int goldschmidt_iters_for_L(std::size_t L, std::size_t reserve_levels) {
    if (L <= reserve_levels + 1) return 1;
    const int budget = static_cast<int>(L - reserve_levels);
    return std::max(1, budget / 2);
}

// ─── Helper: partial-BTS + Goldschmidt inverse of a row-sum ciphertext ──────
// Takes a single ct `row_sum_ct` (holding Σ_j partial_j or Σ_j out_j per slot),
// drops it to L=1, BTS-lifts it back to full depth, then runs Goldschmidt 1/x.
// Used by both the post-final renorm (renormalize_row_sums_goldschmidt) and the
// pre-fold renorm (compute_prefold_inv_corr). The caller is responsible for
// level-alignment between the returned inv ct and the cts it will multiply into.
//
// NOTE: `row_sum_ct` is taken by value — callers pass a copy if they need the
// original sum after the call.
PhantomCiphertext goldschmidt_inverse_with_bts(CkksContext& ctx, Bts& bts,
                                               const PhantomRelinKey& relin,
                                               PhantomCiphertext row_sum_ct,
                                               double canonical_scale) {
    const auto& pctx = ctx.context();

    const bool project = softmax_real_project_enabled();
    const bool imag_diag = softmax_imag_diag_enabled();
    if (imag_diag) diag_imag(ctx, row_sum_ct, "renorm-in pre-BTS");
    // Real projection: fold ×½ into the level that the drop to L=1 discards anyway,
    // so the post-BTS 2·Re restores the magnitude at no level cost.
    bool halved = false;
    if (project && row_sum_ct.coeff_modulus_size() >= 2) {
        row_sum_ct = mult_const(ctx, row_sum_ct, 0.5, canonical_scale);
        halved = true;
    }
    common::modswitch_to_lowest(pctx, row_sum_ct);
    const double center = softmax_renorm_center_enabled() ? (halved ? 0.5 : 1.0) : 0.0;
    if (center != 0.0) {
        auto c_pt = encode_scalar(ctx, -center, row_sum_ct.chain_index(), row_sum_ct.scale());
        add_plain_inplace(pctx, row_sum_ct, c_pt);
    }
    row_sum_ct = obelisk_smboot::timed(bts, row_sum_ct, /*pairable=*/false);
    row_sum_ct.set_scale(canonical_scale);
    if (center != 0.0) {
        auto c_pt = encode_scalar(ctx, center, row_sum_ct.chain_index(), row_sum_ct.scale());
        add_plain_inplace(pctx, row_sum_ct, c_pt);
    }
    if (imag_diag) diag_imag(ctx, row_sum_ct, "renorm-in post-BTS");
    if (project) {
        if (!halved) row_sum_ct = mult_const(ctx, row_sum_ct, 0.5, canonical_scale);
        obelisk::primitives::real_project_double_inplace(ctx, row_sum_ct, bts.galois_keys());
        row_sum_ct.set_scale(canonical_scale);
        if (imag_diag) diag_imag(ctx, row_sum_ct, "renorm-in projected");
    }

    const std::size_t L_bts = row_sum_ct.coeff_modulus_size();
    int gs_iters = goldschmidt_iters_for_L(L_bts, 2);
    if (const char* gi = std::getenv("OBELISK_SOFTMAX_GS_ITERS")) {
        gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
    } else {
        gs_iters = std::min(gs_iters, 4);  // default cap: latency vs accuracy
    }
    return common::goldschmidt_inverse(
        ctx, row_sum_ct, gs_iters, relin, canonical_scale, nullptr, 0);
}

// Post-final row-sum fix: BTS on Σ out[i], Goldschmidt 1/x, ct·ct per anti-diag.
// Costs 1 level (L=3→2) unless he_inv path is accurate enough to skip.
void renormalize_row_sums_goldschmidt(CkksContext& ctx, Bts& bts,
                                             const PhantomRelinKey& relin,
                                             std::vector<PhantomCiphertext>& outs,
                                             std::size_t seq_len,
                                             double canonical_scale) {
    const auto& pctx = ctx.context();
    if (outs.empty()) return;

    PhantomCiphertext row_sigma = outs[0];
    for (std::size_t i = 1; i < seq_len; ++i) {
        obelisk::primitives::modswitch_align_inplace(pctx, outs[i], row_sigma);
        add_inplace(pctx, row_sigma, outs[i]);
    }

    PhantomPlaintext eps_pt = encode_scalar(ctx, 1e-5, row_sigma.chain_index(),
                                            row_sigma.scale());
    add_plain_inplace(pctx, row_sigma, eps_pt);
    row_sigma.set_scale(canonical_scale);

    // Delegate BTS + Goldschmidt to the shared helper.
    PhantomCiphertext inv_sigma = goldschmidt_inverse_with_bts(
        ctx, bts, relin, std::move(row_sigma), canonical_scale);

    if (inv_sigma.chain_index() < outs[0].chain_index()) {
        obelisk::primitives::modswitch_to_match_inplace(pctx, inv_sigma, outs[0]);
    } else if (inv_sigma.chain_index() > outs[0].chain_index()) {
        for (std::size_t i = 0; i < seq_len; ++i) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, outs[i], inv_sigma);
        }
    }

    for (std::size_t i = 0; i < seq_len; ++i) {
        multiply_inplace(pctx, outs[i], inv_sigma);
        relinearize_inplace(pctx, outs[i], relin);
        rescale_to_next_inplace(pctx, outs[i]);
        outs[i].set_scale(canonical_scale);
    }
}

bool row_renorm_disabled() {
    return std::getenv("OBELISK_SOFTMAX_NO_ROW_RENORM") != nullptr;
}

// Pre-fold renorm gate (env: OBELISK_SOFTMAX_PREFOLD_RENORM=0 to disable).
// When a key_mask is present, the pre-folded row renorm fires by default so the
// masked path gets correct row sums at L_out=3 (without the post-final BTS that
// would drop L to 2). Set OBELISK_SOFTMAX_PREFOLD_RENORM=0 to revert to the
// old masked-path behavior (renorm skipped, row sums ~5% off).
bool prefold_renorm_enabled() {
    const char* v = std::getenv("OBELISK_SOFTMAX_PREFOLD_RENORM");
    // Default ON (return true) unless explicitly set to "0".
    return (v == nullptr) || (std::string(v) != "0");
}

// Pre-final: partial_i ← partial_i / Σ_j partial_j via he_inv(1, Σpartial). No BTS on
// the sum when L≥4; one ct·ct per slot. Keeps L for final_mul → target_output_L.
void renormalize_partials_pre_final(CkksContext& ctx,
                                    const PhantomRelinKey& relin,
                                    std::vector<PhantomCiphertext>& partial,
                                    double canonical_scale) {
    const auto& pctx = ctx.context();
    if (partial.empty()) return;

    align_vector_to_shallowest_L(pctx, partial);

    PhantomCiphertext sum_p = partial[0];
    for (std::size_t i = 1; i < partial.size(); ++i) {
        add_inplace(pctx, sum_p, partial[i]);
    }

    PhantomPlaintext eps_pt =
        encode_scalar(ctx, 1e-5, sum_p.chain_index(), sum_p.scale());
    add_plain_inplace(pctx, sum_p, eps_pt);
    sum_p.set_scale(canonical_scale);

    const std::size_t L_sum = sum_p.coeff_modulus_size();
    int gs_iters = goldschmidt_iters_for_L(L_sum, /*reserve=*/1);
    if (const char* gi = std::getenv("OBELISK_SOFTMAX_GS_ITERS")) {
        gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
    } else {
        gs_iters = std::min(gs_iters, 3);
    }

    PhantomCiphertext inv_sum = common::goldschmidt_inverse(
        ctx, sum_p, gs_iters, relin, canonical_scale, nullptr, 0);
    inv_sum.set_scale(canonical_scale);

    if (inv_sum.chain_index() < partial[0].chain_index()) {
        obelisk::primitives::modswitch_to_match_inplace(pctx, inv_sum, partial[0]);
    } else if (inv_sum.chain_index() > partial[0].chain_index()) {
        for (auto& p : partial) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, p, inv_sum);
        }
    }

    for (std::size_t i = 0; i < partial.size(); ++i) {
        partial[i].set_scale(canonical_scale);
        multiply_inplace(pctx, partial[i], inv_sum);
        relinearize_inplace(pctx, partial[i], relin);
        rescale_to_next_inplace(pctx, partial[i]);
        partial[i].set_scale(canonical_scale);
    }
}

bool partial_renorm_enabled() {
    const char* v = std::getenv("OBELISK_SOFTMAX_PARTIAL_RENORM");
    return v && std::string(v) != "0";
}

// Skip update_inv_D; out_i ≈ u_i · he_inv(σ) (plain softmax). A/B via env.
bool plain_softmax_enabled() {
    const char* v = std::getenv("OBELISK_SOFTMAX_PLAIN");
    return v && std::string(v) != "0";
}

// BERT layer-0 fixture: heads 3 and 10 have high row-max logits.
bool head_needs_row_renorm(std::size_t layer_id, std::size_t head_index) {
    (void)head_index;
    (void)layer_id;
    // Recalibrated: Goldschmidt-on-sum path leaves all heads with ~30%
    // uniform row-sum bias. Universal post-final row renorm corrects all
    // heads, not just bert_base/layer0's h3/h10.
    //
    // applied to ALL layers (was layer_id==0). The BTS-scaling fix
    // (sum_scale, above) makes spread-out layer-1+ rows numerically stable, but
    // they then sum to ~0.44 not 1.0 (measured max|sum-1|=0.557) — the SAME
    // uniform row-sum bias the comment describes, just previously masked for
    // layers>0 because those were never exercised in HE (renorm gated to layer 0).
    // Disable with OBELISK_SOFTMAX_NO_ROW_RENORM=1.
    return true;
}

bool head_is_outlier(std::size_t layer_id, std::size_t head_index) {
    (void)head_index;
    // Original semantics: bert_base/layer0 h3/h10 high-logit heads. Kept layer-0
    // scoped (decoupled from the now-universal row_renorm) so the env-gated
    // partial-renorm path's behavior is unchanged for layers>0.
    return layer_id == 0;
}

// ─── THOR update_inv_D port ─────────────────────────────────────────────
// Faithful port of THOR/src/thor/nonlinear/softmax.py:update_inv_D (lines 80-120).
//
// Computes: refined_softmax_i = (exp_u_i · inv_D)² / Σ_j (exp_u_j · inv_D)²
//
// This refinement step HALVES the effective temperature (T=4 → T=2 for he_softmax1).
//
// Steps:
//   1. For each ct: partial = (k · exp_u · inv_D)² where k = int(1/D_delta/2)
//      (k absorbs part of D_delta correction into the integer mult).
//   2. summation = Σ partial
//   3. summation = mult_int_scalar(summation, 2^6); bootstrap; / 2^6
//      (scale-up before BTS to keep value in CKKS noise range)
//   4. new_inv = he_inv(1, summation)
//   5. Output: (partial[i], new_inv, new_delta)
//
// The caller then multiplies partial[i] · new_inv / new_delta to get refined softmax_i.
struct UpdateResult {
    std::vector<PhantomCiphertext> partial;  // size seq_len: (k·exp_u·inv_D)²
    PhantomCiphertext new_inv;
    double new_delta;
    double new_precision;
};

UpdateResult update_inv_D(CkksContext& ctx, Bts& bts,
                          const PhantomRelinKey& relin,
                          std::vector<PhantomCiphertext> exp_u,  // size seq_len
                          PhantomCiphertext inv_D,
                          double D_delta,
                          double output_precision,
                          double alpha,
                          bool final_inv,
                          std::size_t batch,
                          std::size_t seq_len,
                          double canonical_scale,
                          bool use_goldschmidt_on_sum,
                          bool diag_this = false) {
    const auto& pctx = ctx.context();
    const std::size_t n_keys = exp_u.size();

    // k = max(int(1/D_delta/2), 1) — integer factor to absorb partial delta correction
    const std::uint64_t k = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(1.0 / D_delta / 2.0), 1ULL);

    // Step 1: For each position, compute partial_i = (k · 2·exp_u_i · inv_D)²
    // THOR uses `cc_add(exp_u, exp_u)` (= 2·exp_u). Then mult by inv_D, mult_int_scalar by k, square.
    std::vector<PhantomCiphertext> partial(n_keys);
    for (std::size_t i = 0; i < n_keys; ++i) {
        // 2·exp_u_i (free add)
        PhantomCiphertext two_exp = exp_u[i];
        add_inplace(pctx, two_exp, exp_u[i]);

        // (2·exp_u_i) · inv_D
        PhantomCiphertext sm = ct_ct_mult(pctx, relin, std::move(two_exp), inv_D, canonical_scale);

        // mult_int_scalar by k (0-level)
        if (k > 1) {
            multiply_int_scalar_inplace(pctx, sm, k);
        }

        // Square: (k · 2 · sm_partial)²
        square_in_place(pctx, relin, sm, canonical_scale);
        partial[i] = std::move(sm);
    }

    // Step 2: summation = Σ partial
    PhantomCiphertext summation = partial[0];
    for (std::size_t i = 1; i < n_keys; ++i) {
        add_inplace(pctx, summation, partial[i]);
    }

    // Step 3: Scale-up, bootstrap, scale-down
    // THOR: summation = mult_int_scalar(summation, 2^6); bootstrap; mult_scalar(summation, 1/2^6).
    const bool uinvd_diag = diag_this &&
                            (std::getenv("OBELISK_SOFTMAX_UINVD_DIAG") != nullptr);
    std::size_t uinvd_diag_b = 0, uinvd_diag_sq = 0;
    if (const char* e = std::getenv("OBELISK_SOFTMAX_UINVD_SLOT")) {
        // format "b,sq"
        std::string s(e);
        auto comma = s.find(',');
        if (comma != std::string::npos) {
            uinvd_diag_b = static_cast<std::size_t>(std::atol(s.substr(0, comma).c_str()));
            uinvd_diag_sq = static_cast<std::size_t>(std::atol(s.substr(comma + 1).c_str()));
        }
    }
    if (uinvd_diag) {
        std::cout << "  [uinvd-diag] (a) summation BEFORE scale  slot(b=" << uinvd_diag_b
                  << ",sq=" << uinvd_diag_sq << ")=" << std::scientific
                  << decode_slot(ctx, summation, uinvd_diag_b, uinvd_diag_sq, batch)
                  << std::defaultfloat << "  L=" << summation.coeff_modulus_size() << "\n";
    }
    // BTS-scaling fix. THOR's fixed ×2^6=64 was calibrated for
    // THOR's BTS preset; with OBELISK's boundary_K=25 it OVERFLOWS for PEAKED
    // attention rows. summation = Σ_seq (2·sm_i)² ∈ (4/seq, 4]: a peaked row
    // has summation≈4, so ×64 → 256 ≫ boundary_K=25. CKKS minimax mod-reduction
    // diverges once ANY slot exceeds boundary_K, corrupting the WHOLE ct —
    // including the in-band spread-out slots (head-3 measured: BTS input 1.115
    // → BTS output −11.26, garbage). Replace the fixed ×64 with a scale that
    // keeps the LARGEST (peaked) slot inside ~0.4·boundary_K=10 while still
    // boosting the smallest (spread, ≈0.017) slot above the BTS noise floor.
    // scale=2: peaked 4·2=8 (0.32·K, safe), spread 0.017·2=0.034 (BTS-able).
    // Restore is the matching ×(1/scale) after BTS (level cost identical to the
    // old ÷64). Same "fit BTS input inside boundary_K via a folded scale" pattern
    // as the LN var-BTS / u-BTS fix (bert_ln2_l2.cu). Tunable: OBELISK_SOFTMAX_SUMSCALE.
    long sum_scale = 2;
    if (const char* v = std::getenv("OBELISK_SOFTMAX_SUMSCALE")) {
        long s = std::atol(v);
        if (s >= 1) sum_scale = s;
    }
    multiply_int_scalar_inplace(pctx, summation,
                                static_cast<std::uint64_t>(sum_scale));
    if (uinvd_diag) {
        std::cout << "  [uinvd-diag] (b) summation AFTER x" << sum_scale
                  << " (BTS input) =" << std::scientific
                  << decode_slot(ctx, summation, uinvd_diag_b, uinvd_diag_sq, batch)
                  << std::defaultfloat << "  (boundary_K=25)\n";
    }
    common::modswitch_to_lowest(pctx, summation);
    summation = obelisk_smboot::timed(bts, summation, /*pairable=*/false);
    summation.set_scale(canonical_scale);
    if (uinvd_diag) {
        std::cout << "  [uinvd-diag] (c) summation AFTER BTS      ="
                  << std::scientific
                  << decode_slot(ctx, summation, uinvd_diag_b, uinvd_diag_sq, batch)
                  << std::defaultfloat << "\n";
    }
    double sum_restore = 1.0 / static_cast<double>(sum_scale);
    if (softmax_imag_diag_enabled()) diag_imag(ctx, summation, "suminv post-BTS");
    if (softmax_real_project_enabled()) {
        // 2·Re; the ×2 is absorbed by the ÷sum_scale constant below (no extra level).
        obelisk::primitives::real_project_double_inplace(ctx, summation, bts.galois_keys());
        summation.set_scale(canonical_scale);
        sum_restore *= 0.5;
    }
    summation = mult_const(ctx, summation, sum_restore, canonical_scale);
    if (uinvd_diag) {
        std::cout << "  [uinvd-diag] (d) summation AFTER /" << sum_scale << "       ="
                  << std::scientific
                  << decode_slot(ctx, summation, uinvd_diag_b, uinvd_diag_sq, batch)
                  << std::defaultfloat << "\n";
    }

    PhantomPlaintext eps_sum_pt = encode_scalar(ctx, 1e-5, summation.chain_index(),
                                                 summation.scale());
    add_plain_inplace(pctx, summation, eps_sum_pt);
    summation.set_scale(canonical_scale);

    // Step 4: 1 / summation.
    PhantomCiphertext new_inv_ct;
    double new_delta = 1.0;
    double new_precision = 1.0;

    if (use_goldschmidt_on_sum) {
        const std::size_t L_sum = summation.coeff_modulus_size();
        int gs_iters = goldschmidt_iters_for_L(L_sum, 4);
        // OBELISK_SOFTMAX_SUMINV_ITERS (accuracy correction, default unset):
        // more Goldschmidt iterations for 1/summation, since k iterations leave a
        // (1 − x)^(2^(k+1)) shortfall on flat rows (small x). Each costs ~2 levels.
        if (const char* e = std::getenv("OBELISK_SOFTMAX_SUMINV_ITERS")) {
            const long v = std::atol(e);
            if (v >= 1) gs_iters = static_cast<int>(v);
        }
        new_inv_ct = common::goldschmidt_inverse(
            ctx, summation, gs_iters, relin, canonical_scale, nullptr, 0);
        new_delta = 1.0;
        new_precision = 1.0;
    } else {
        PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, summation.chain_index(),
                                                summation.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, summation);

        const double epsilon2 = output_precision / 128.0 / 2.0;
        const double inv_alpha = alpha / 10.0;
        InvResult new_inv_res = he_inv(ctx, bts, relin,
                                       std::move(one_ct), std::move(summation),
                                       epsilon2, inv_alpha,
                                       canonical_scale,
                                       /*force_sigma_bts_only=*/false);
        new_inv_ct = std::move(new_inv_res.ct);
        new_delta = new_inv_res.delta;
        new_precision = new_inv_res.output_precision;
    }
    (void)final_inv;
    (void)batch;
    (void)seq_len;

    return UpdateResult{std::move(partial), std::move(new_inv_ct),
                        new_delta, new_precision};
}

}  // namespace

double qk_matrix_fold_scale(std::size_t layer_id, std::size_t head_dim) {
    const double denom = (layer_id == 2) ? 64.0 : 32.0;
    const double qk_prescale =
        1.0 / (std::sqrt(static_cast<double>(head_dim)) * denom);
    return std::sqrt(qk_prescale);
}

bool he_inv_ceiling_sweep(double sigma_lo, double sigma_hi, std::size_t n_buckets,
                          std::size_t he_inv_input_L, double epsilon) {
    std::cout << "[he-inv-sweep] constructing CkksContext + Bts ...\n";
    CkksContext ctx(CkksParams::default_preset());
    Bts bts(ctx, BtsParams::default_preset());
    (void)ctx.relin_key();
    const auto& pctx = ctx.context();
    const PhantomRelinKey& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const double eps = (epsilon > 0.0) ? epsilon : sm1_inv_epsilon();

    // Log-spaced ramp of σ in slots [0, n_buckets). Remaining slots pad with the
    // geometric-mean σ (kept in-window so they don't perturb the shared-en path).
    const std::size_t slot_count = ctx.params().sparse_slots;
    std::vector<double> ramp(slot_count, 0.0);
    const double lg_lo = std::log10(sigma_lo);
    const double lg_hi = std::log10(sigma_hi);
    std::vector<double> bucket_sigma(n_buckets);
    for (std::size_t b = 0; b < n_buckets; ++b) {
        const double t = (n_buckets == 1) ? 0.0
                       : static_cast<double>(b) / static_cast<double>(n_buckets - 1);
        bucket_sigma[b] = std::pow(10.0, lg_lo + t * (lg_hi - lg_lo));
    }
    const double pad_sigma = std::pow(10.0, 0.5 * (lg_lo + lg_hi));
    for (std::size_t i = 0; i < slot_count; ++i) {
        ramp[i] = (i < n_buckets) ? bucket_sigma[i] : pad_sigma;
    }

    // Encrypt σ at scale=canonical, then modswitch down to he_inv_input_L (the
    // level sigma carries when softmax calls he_inv — L=7 for the L_in=13 path).
    PhantomPlaintext sig_pt;
    ctx.encoder().encode(ctx.context(), ramp, canonical_scale, sig_pt, 1);
    PhantomCiphertext sigma_ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), sig_pt, sigma_ct);
    while (sigma_ct.coeff_modulus_size() > he_inv_input_L) {
        mod_switch_to_next_inplace(ctx.context(), sigma_ct);
    }

    // Encrypted 1 (an_init), matched to σ's level — exactly as the block does.
    PhantomPlaintext one_pt =
        encode_scalar(ctx, 1.0, sigma_ct.chain_index(), sigma_ct.scale());
    PhantomCiphertext one_ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
    obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, sigma_ct);

    std::cout << "[he-inv-sweep] epsilon=" << std::scientific << eps
              << std::defaultfloat << "  alpha=" << softmax_output_alpha()
              << "  input_L=" << he_inv_input_L
              << "  buckets=" << n_buckets << "  σ∈[" << sigma_lo << ", "
              << sigma_hi << "]\n";

    InvResult inv = he_inv(ctx, bts, relin, std::move(one_ct), std::move(sigma_ct),
                           eps, softmax_output_alpha(), canonical_scale,
                           bts_sigma_only_enabled());

    // Decrypt and report per-σ relerr (raw decode / delta vs true 1/σ).
    PhantomPlaintext out_pt;
    auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), inv.ct, out_pt);
    std::vector<double> out_slots;
    ctx.encoder().decode(ctx.context(), out_pt, out_slots);

    std::cout << "[he-inv-sweep] he_inv.delta=" << std::scientific << inv.delta
              << std::defaultfloat << "\n";
    std::cout << "  " << std::setw(12) << "sigma" << std::setw(16) << "he_inv(1/σ)"
              << std::setw(14) << "true(1/σ)" << std::setw(14) << "relerr"
              << "  flag\n";
    bool all_ok = true;
    double worst_relerr = 0.0;
    double ceiling = sigma_lo;   // largest σ still inverting OK (contiguous from lo)
    bool ceiling_broken = false;
    for (std::size_t b = 0; b < n_buckets; ++b) {
        const double sigma = bucket_sigma[b];
        const double he = out_slots[b] / inv.delta;
        const double tr = 1.0 / sigma;
        const double relerr = (he - tr) / tr;
        const bool neg = (he <= 0.0);
        const bool bad = neg || std::abs(relerr) > 0.05;
        if (bad) { all_ok = false; ceiling_broken = true; }
        if (!ceiling_broken) ceiling = sigma;
        if (!bad) worst_relerr = std::max(worst_relerr, std::abs(relerr));
        std::cout << "  " << std::setw(12) << std::fixed << std::setprecision(5)
                  << sigma << std::scientific << std::setprecision(4)
                  << std::setw(16) << he << std::setw(14) << tr
                  << std::setw(14) << relerr << std::defaultfloat
                  << (neg ? "  <-- NEGATIVE/diverged"
                          : (bad ? "  <-- relerr>5%" : "")) << "\n";
    }
    std::cout << "[he-inv-sweep] contiguous safe ceiling (from σ=" << sigma_lo
              << ") = " << std::fixed << std::setprecision(4) << ceiling
              << std::defaultfloat << "   worst in-window relerr=" << std::scientific
              << worst_relerr << std::defaultfloat << "\n";
    std::cout << "[he-inv-sweep] " << (all_ok ? "PASS (whole window inverts)"
                                              : "FAIL (window exceeds ceiling)")
              << "\n";
    return all_ok;
}

bool he_inv_ceiling_sweep_narrow(double center_lo, double center_hi,
                                 std::size_t n_centers, double band_spread,
                                 std::size_t he_inv_input_L, double epsilon) {
    std::cout << "[he-inv-narrow] constructing CkksContext + Bts ...\n";
    CkksContext ctx(CkksParams::default_preset());
    Bts bts(ctx, BtsParams::default_preset());
    (void)ctx.relin_key();
    const auto& pctx = ctx.context();
    const PhantomRelinKey& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const double eps = (epsilon > 0.0) ? epsilon : sm1_inv_epsilon();
    const std::size_t slot_count = ctx.params().sparse_slots;

    std::cout << "[he-inv-narrow] epsilon=" << std::scientific << eps
              << std::defaultfloat << "  band_spread=×" << band_spread
              << "  input_L=" << he_inv_input_L << "  centers=" << n_centers
              << "  center∈[" << center_lo << ", " << center_hi << "]\n";
    std::cout << "  " << std::setw(12) << "center" << std::setw(14) << "median_relerr"
              << std::setw(10) << "n_neg" << std::setw(14) << "worst_relerr" << "\n";

    bool all_ok = true;
    double best_ceiling = center_lo;
    bool ceiling_broken = false;
    std::mt19937 rng(12345);
    for (std::size_t c = 0; c < n_centers; ++c) {
        const double t = (n_centers == 1) ? 0.0
                       : static_cast<double>(c) / static_cast<double>(n_centers - 1);
        const double center =
            std::pow(10.0, std::log10(center_lo)
                           + t * (std::log10(center_hi) - std::log10(center_lo)));
        // Fill the whole ct with σ in the tight band around `center`.
        const double lg_c = std::log10(center);
        const double lg_s = std::log10(band_spread);
        std::uniform_real_distribution<double> u(-lg_s, lg_s);
        std::vector<double> ramp(slot_count);
        for (std::size_t i = 0; i < slot_count; ++i)
            ramp[i] = std::pow(10.0, lg_c + u(rng));

        PhantomPlaintext sig_pt;
        ctx.encoder().encode(ctx.context(), ramp, canonical_scale, sig_pt, 1);
        PhantomCiphertext sigma_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), sig_pt, sigma_ct);
        while (sigma_ct.coeff_modulus_size() > he_inv_input_L)
            mod_switch_to_next_inplace(ctx.context(), sigma_ct);

        PhantomPlaintext one_pt =
            encode_scalar(ctx, 1.0, sigma_ct.chain_index(), sigma_ct.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, sigma_ct);

        InvResult inv = he_inv(ctx, bts, relin, std::move(one_ct), std::move(sigma_ct),
                               eps, softmax_output_alpha(), canonical_scale,
                               bts_sigma_only_enabled());
        PhantomPlaintext out_pt;
        auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), inv.ct, out_pt);
        std::vector<double> out_slots;
        ctx.encoder().decode(ctx.context(), out_pt, out_slots);

        std::vector<double> relerrs;
        std::size_t n_neg = 0;
        double worst = 0.0;
        for (std::size_t i = 0; i < slot_count; ++i) {
            const double he = out_slots[i] / inv.delta;
            const double tr = 1.0 / ramp[i];
            const double re = (he - tr) / tr;
            if (he <= 0.0) ++n_neg;
            relerrs.push_back(re);
            worst = std::max(worst, std::abs(re));
        }
        std::nth_element(relerrs.begin(), relerrs.begin() + relerrs.size() / 2,
                         relerrs.end());
        const double med = relerrs[relerrs.size() / 2];
        const bool bad = (n_neg > 0) || std::abs(med) > 0.05;
        if (bad) { all_ok = false; ceiling_broken = true; }
        if (!ceiling_broken) best_ceiling = center;
        std::cout << "  " << std::setw(12) << std::fixed << std::setprecision(5)
                  << center << std::scientific << std::setprecision(4)
                  << std::setw(14) << med << std::defaultfloat << std::setw(10)
                  << n_neg << std::scientific << std::setw(14) << worst
                  << std::defaultfloat << (bad ? "  <-- bad" : "") << "\n";
    }
    std::cout << "[he-inv-narrow] contiguous safe ceiling (from center="
              << center_lo << ") = " << std::fixed << std::setprecision(4)
              << best_ceiling << std::defaultfloat << "\n";
    std::cout << "[he-inv-narrow] " << (all_ok ? "PASS" : "FAIL") << "\n";
    return all_ok;
}

std::vector<Tensor>
softmax(CkksContext&            ctx,
        Bts&                    bts,
        std::vector<Tensor>     input,
        const AttentionConfig&  cfg,
        std::size_t             batch,
        std::size_t             seq_len,
        std::size_t             layer_id,
        bool                    qk_folded_in_weights,
        std::size_t             target_output_L,
        std::size_t             global_head_index,
        double                  stab_const,
        int                     newton_iters,
        const std::vector<double>* key_mask) {
    const auto&  pctx           = ctx.context();
    const auto&  relin          = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const std::size_t sparse_slots = ctx.params().sparse_slots;
    (void)stab_const;
    (void)newton_iters;

    // Validate the optional padding mask (anti-diag key-position layout, 0/1).
    if (key_mask != nullptr && key_mask->size() != sparse_slots) {
        throw std::runtime_error(
            "softmax_l13: key_mask size=" + std::to_string(key_mask->size()) +
            " != sparse_slots=" + std::to_string(sparse_slots));
    }

    if (target_output_L < 1) {
        throw std::runtime_error(
            "softmax_l13: target_output_L must be >= 1");
    }

    common::check_inputs(input, cfg, batch, seq_len, sparse_slots);

    const SoftmaxVariant& variant = variant_for_layer(layer_id);

    // sm1 denom=64 re-representation (env-gated, default OFF → unchanged).
    // For sm1 layers (layer_id != 2) when OBELISK_SM1_DENOM64 is set, swap the
    // exp poly to the scale-64 DEPLOYED-sm2 DEG-11 poly (kSm2Deg11ExpCoeffs, mid=0)
    // with the 0.5 (32→64 rescale) folded into the coeffs (level-free), and use the
    // deployed sm2's 1 update_inv_D pass (LEVER-3). The denom + exp_c both cancel in
    // softmax → same true result, but Σ moves into he_inv's window. The deg-11 + 1
    // update lands at L_out=3 (the deg-15 + 2 update variant lands at L_out=1).
    const bool denom64 = (layer_id != 2) && sm1_denom64();
    // In denom=64 mode the exp poly expects shifted = (score − kSm2Mid)/kSm2Scale
    // = score/64 (kSm2Mid=0). The block input is score/(√HD·32) (folded), so we
    // need poly(0.5·s). Rather than a ×0.5 ciphertext rescale (which would cost a
    // level), we fold the 0.5 into the poly coefficients: poly(0.5·s) =
    // Σ (c_k·0.5^k)·s^k. This is LEVEL-FREE (host-side constant fold). The poly is
    // then evaluated on the unscaled `s`, mid=0 (kSm2Mid).
    std::array<double, kSm2Deg11NumCoeffs> denom64_coeffs{};
    if (denom64) {
        double p = 1.0;  // 0.5^k
        for (int k = 0; k < kSm2Deg11NumCoeffs; ++k) {
            denom64_coeffs[k] = kSm2Deg11ExpCoeffs[k] * p;
            p *= 0.5;
        }
    }
    const double* exp_coeffs = denom64 ? denom64_coeffs.data() : variant.exp_coeffs;
    const int     exp_n_coeffs = denom64 ? kSm2Deg11NumCoeffs : variant.n_coeffs;
    const double prescale = qk_folded_in_weights ? 1.0 : (1.0 / variant.scale);
    const double shift_offset =
        denom64 ? (-kSm2Mid / kSm2Scale) : (-variant.mid / variant.scale);
    // The DEPLOYED sm2 deg-11 poly is fit to be followed by 1 update_inv_D pass
    // (LEVER-3 in softmax2_l13.cu), landing at L_out=3. (The deg-15 P_EXP2 needs 2
    // updates → L_out=1, too deep.) So the denom=64 path uses 1 update, matching the
    // default sm1 update count — only the poly + denom representation differ.
    const int n_update_total =
        denom64 ? 1 : (variant.n_update_loop + 1);

    const std::size_t NH = cfg.num_heads;
    (void)cfg.head_dim;  // 1/√HD prescale is folded into W_Q/W_K offline

    std::vector<Tensor> out(NH);

    const bool diag = common::diag_enabled();
    constexpr std::size_t kDiagB = 0;
    constexpr std::size_t kDiagSq = 0;

    for (std::size_t h = 0; h < NH; ++h) {
        const std::size_t head_id = (NH == 1) ? global_head_index : h;
        Tensor& exp_h = input[h];
        out[h].resize(seq_len);
        const bool dbg = common::trace_enabled() && (h == 0);
        const std::size_t diag_head_label = [head_id]() -> std::size_t {
            if (const char* dh = std::getenv("OBELISK_SOFTMAX_DIAG_HEAD")) {
                return static_cast<std::size_t>(std::atol(dh));
            }
            return head_id;
        }();
        const bool outlier = head_is_outlier(layer_id, head_id);
        const bool diag_h = diag && (head_id == diag_head_label);
        const bool use_plain = plain_softmax_enabled();
        if (diag_h) {
            const std::size_t label_h = head_id;
            std::cout << "\n[diag] === head " << label_h << " (layer_id=" << layer_id
                      << ", sm" << (layer_id == 2 ? "2" : "1")
                      << ", n_update=" << n_update_total
                      << (use_plain ? ", PLAIN u·inv" : "") << ") ===\n";
        }

        const std::size_t L_in = exp_h[0].coeff_modulus_size();
        // exp path costs ~6 levels from typical L_in=13; need headroom for he_inv.
        const std::size_t kMinInputL = 8;
        (void)target_output_L;  // drain-only cap on outputs; no output BTS
        if (L_in < kMinInputL) {
            throw std::runtime_error(
                "softmax_l13: input L=" + std::to_string(L_in) +
                " < " + std::to_string(kMinInputL) +
                " (target_output_L=" + std::to_string(target_output_L) + ")");
        }
        if (dbg) common::trace("input", L_in, L_in);

        // ─── Step 1: exp poly + 1 squaring (n=2) ──────────────────────────
        const bool skip_prescale_mult = std::abs(prescale - 1.0) < 1e-15;
        for (std::size_t i = 0; i < seq_len; ++i) {
            PhantomCiphertext s = skip_prescale_mult
                ? std::move(exp_h[i])
                : mult_const(ctx, exp_h[i], prescale, canonical_scale);
            // denom=64: the 0.5 (32→64 rescale) is folded into the poly
            // coefficients (denom64_coeffs, level-free) — see the coeff fold above.
            // No ciphertext ×0.5 here, so he_inv still enters at the same L as
            // default sm1, leaving budget for P_EXP2's 2 update_inv_D passes.
            if (std::abs(shift_offset) > 1e-15) {
                PhantomPlaintext shift_pt = encode_scalar(ctx, shift_offset,
                                                         s.chain_index(), s.scale());
                add_plain_inplace(pctx, s, shift_pt);
            }

            const std::size_t L_pre_poly = s.coeff_modulus_size();
            PhantomCiphertext poly_out = eval_exp_poly(ctx, relin, s,
                                                       exp_coeffs,
                                                       exp_n_coeffs,
                                                       canonical_scale);
            if (dbg && i == 0) {
                common::trace("exp_poly", L_pre_poly,
                              poly_out.coeff_modulus_size());
            }
            square_in_place(pctx, relin, poly_out, canonical_scale);
            // denom=64 exp_c lift (level-free integer scalar). With the scale-64
            // poly the exp_u values are tiny (~1e-6), below the he_inv epsilon
            // floor (2^-15), so Σ would under-converge. Lift exp_u by exp_c
            // (default 650). c cancels in softmax (scale-invariance), so this is
            // correctness-neutral; it only restores Σ to an invertible magnitude.
            // Applied here (not only via the mask) so it fires when key_mask is
            // nullptr (the --softmax block test passes no mask).
            if (denom64) {
                multiply_int_scalar_inplace(pctx, poly_out, sm1_denom64_exp_c());
            }
            // ─── Padding mask: exp_u = where(key_mask, exp_u, 0) ───────────
            // Multiply by the public 0/1 mask (rotated per query-offset i to the
            // anti-diag key position). Costs 1 rescale, NO BTS (scale-1 is
            // unfaithful in this phantom; see apply_mask_inplace note). Mirrors
            // eval_he_faithful.softmax_he L112.
            if (key_mask != nullptr) {
                // sm1 exp_u scale-DOWN (cross-task divergence fix): fold the
                // softmax-invariant factor c into the padding mask, level-free.
                // Only sm1 (layer_id != 2) uses this path; layer 2 goes through
                // softmax2_l13.cu's own sm2_exp_c().
                // Per-(layer,head) calibrated exp_c overrides the global
                // sm1_exp_c() when a table is installed (RTE/QNLI/MRPC fix);
                // global remains the fallback (SST-2 / single-block back-compat).
                // In denom=64 mode the exp_c lift was already applied above as a
                // level-free integer scalar, so the mask carries only the 0/1
                // pattern (exp_c=1.0) — avoids a double lift.
                const double exp_c = (layer_id == 2 || denom64)
                    ? 1.0
                    : obelisk::blocks::softmax_exp_c_for(layer_id, head_id,
                                                         sm1_exp_c());
                apply_mask_inplace(ctx, poly_out, *key_mask, i, batch, seq_len,
                                   canonical_scale, exp_c);
            }
            exp_h[i] = std::move(poly_out);
        }
        if (key_mask != nullptr && dbg) {
            common::trace("mask(exp_u, +1 rescale)", exp_h[0].coeff_modulus_size(),
                          exp_h[0].coeff_modulus_size());
        }
        if (dbg) {
            common::trace("exp_sq", L_in, exp_h[0].coeff_modulus_size());
            if (!skip_prescale_mult) {
                common::trace("exp_poly+sq (incl prescale)", L_in,
                              exp_h[0].coeff_modulus_size());
            }
        }
        if (diag_h) {
            diag_print_slot(ctx, "exp[0] after poly+sq", exp_h[0],
                            kDiagB, kDiagSq, batch);
        }

        // ─── Step 2: row sum ────────────────────────────────────────────
        const std::size_t L_pre_sum = exp_h[0].coeff_modulus_size();
        PhantomCiphertext sigma = exp_h[0];
        for (std::size_t i = 1; i < seq_len; ++i) {
            add_inplace(pctx, sigma, exp_h[i]);
        }
        if (dbg) common::trace("sum", L_pre_sum, sigma.coeff_modulus_size());
        PhantomCiphertext sigma_probe;
        if (diag_h) {
            sigma_probe = sigma;
            diag_print_slot(ctx, "sigma (row sum exp)", sigma_probe,
                            kDiagB, kDiagSq, batch);
        }

        // ─── Step 3: he_inv(sigma) ───────────────────────────────────────
        PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, sigma.chain_index(), sigma.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, sigma);

        const std::size_t L_pre_inv = sigma.coeff_modulus_size();
        // sm1 (layer != 2) uses the env-overridable, ceiling-extended epsilon;
        // sm2 (layer == 2) keeps its own calibrated inv_epsilon (kSm2InvEpsilon).
        const double first_inv_epsilon =
            (layer_id == 2) ? variant.inv_epsilon : sm1_inv_epsilon();
        InvResult inv = he_inv(ctx, bts, relin,
                               std::move(one_ct), std::move(sigma),
                               first_inv_epsilon, softmax_output_alpha(),
                               canonical_scale,
                               bts_sigma_only_enabled());
        if (dbg) {
            common::trace("he_inv", L_pre_inv, inv.ct.coeff_modulus_size());
        }
        if (diag_h) {
            const double sig_dec =
                decode_slot(ctx, sigma_probe, kDiagB, kDiagSq, batch);
            const double inv_dec =
                decode_slot(ctx, inv.ct, kDiagB, kDiagSq, batch);
            const double inv_eff = inv_dec / inv.delta;
            std::cout << "  [diag] he_inv.delta        = " << std::scientific
                      << inv.delta << std::defaultfloat << "\n";
            std::cout << "  [diag] he_inv.output_prec  = " << inv.output_precision
                      << "\n";
            std::cout << "  [diag] inv decode (raw)     = " << std::scientific
                      << inv_dec << std::defaultfloat << "\n";
            std::cout << "  [diag] inv/sigma (eff)     = " << std::scientific
                      << inv_eff * sig_dec
                      << "  (expect ~1)\n" << std::defaultfloat;
            diag_print_slot(ctx, "inv ct", inv.ct, kDiagB, kDiagSq, batch);
        }

        std::vector<PhantomCiphertext> exp_work = std::move(exp_h);
        PhantomCiphertext inv_ct = std::move(inv.ct);
        const double inv_delta = inv.delta;

        if (use_plain) {
            // Plain softmax: out_i ≈ int(1/δ)·u_i · inv  (no update_inv_D, no square).
            const std::uint64_t k_inv =
                thor_antidiag_final_int_factor(inv_delta);
            if (diag_h) {
                std::cout << "  [diag] plain path: skip update_inv_D, k=int(1/δ)="
                          << k_inv << "  inv_delta=" << std::scientific
                          << inv_delta << std::defaultfloat << "\n";
            }
            if (dbg) common::trace("plain_skip_update", L_pre_inv,
                                  inv_ct.coeff_modulus_size());

            align_vector_to_shallowest_L(pctx, exp_work);
            obelisk::primitives::modswitch_to_match_inplace(pctx, inv_ct, exp_work[0]);
            const std::size_t L_pre_final = exp_work[0].coeff_modulus_size();
            for (std::size_t i = 0; i < seq_len; ++i) {
                obelisk::primitives::modswitch_to_match_inplace(pctx, exp_work[i], inv_ct);
                if (k_inv > 1) {
                    multiply_int_scalar_inplace(pctx, exp_work[i], k_inv);
                }
                multiply_inplace(pctx, exp_work[i], inv_ct);
                relinearize_inplace(pctx, exp_work[i], relin);
                rescale_to_next_inplace(pctx, exp_work[i]);
                exp_work[i].set_scale(canonical_scale);
                out[h][i] = std::move(exp_work[i]);
                if (dbg && i == 0) {
                    common::trace("plain_final_mul", L_pre_final,
                                    out[h][i].coeff_modulus_size());
                }
                if (diag_h && i == 0) {
                    diag_print_slot(ctx, "out[0] plain final", out[h][i],
                                    kDiagB, kDiagSq, batch);
                }
            }
        } else {
        // ─── Step 4: update_inv_D (×1 sm1, ×2 sm2) ─────────────────────
        double inv_delta_track = inv_delta;
        double inv_precision = inv.output_precision;

        UpdateResult upd;
        for (int u = 0; u < n_update_total; ++u) {
            const bool is_final = (u == n_update_total - 1);
            const double upd_alpha = is_final ? softmax_output_alpha() : kInternalAlpha;
            const std::uint64_t k_int = std::max<std::uint64_t>(
                static_cast<std::uint64_t>(1.0 / inv_delta_track / 2.0), 1ULL);
            if (diag_h) {
                std::cout << "  [diag] update_inv_D pass " << u
                          << "/" << (n_update_total - 1)
                          << "  inv_delta=" << std::scientific << inv_delta_track
                          << "  k=int(1/inv_delta/2)=" << k_int
                          << std::defaultfloat << "\n";
            }
            upd = update_inv_D(ctx, bts, relin,
                               std::move(exp_work),
                               inv_ct, inv_delta_track, inv_precision,
                               upd_alpha, is_final, batch, seq_len,
                               canonical_scale,
                               /*use_goldschmidt_on_sum=*/true,
                               /*diag_this=*/diag_h);
            if (diag_h) {
                diag_print_slot(ctx, "partial[0] after update", upd.partial[0],
                                kDiagB, kDiagSq, batch);
                std::cout << "  [diag] new_inv.delta       = " << std::scientific
                          << upd.new_delta << std::defaultfloat << "\n";
            }
            if (!is_final) {
                exp_work = std::move(upd.partial);
                inv_ct = std::move(upd.new_inv);
                inv_delta_track = upd.new_delta;
                inv_precision = upd.new_precision;
            }
        }
        if (dbg) common::trace("update_inv_D", L_pre_inv,
                               upd.new_inv.coeff_modulus_size());

        // ─── Pre-fold row renorm: fold inv_corr into new_inv BEFORE final_mul ──
        // Inserted here — BEFORE Step 5 alignment — so that new_inv is still at its
        // natural high level (~L9 post-update_inv_D) when we build sigma_f.  If this
        // ran after Step 5, new_inv would have been dropped to partial's level (~L5),
        // and the two subsequent ct·ct mults (sigma_f, new_inv') would exhaust the
        // remaining budget → L_out=2 instead of 3.
        //
        // Mathematical identity: final_i = partial_i · new_inv  (per slot)
        // Row sum after final_mul: Σ_j final_j = S_p · new_inv  (where S_p = Σ_j partial_j)
        // For softmax, Σ_j final_j should equal 1.  The true normalization factor is
        //   true_inv = 1 / (S_p · new_inv)
        // So the corrected new_inv' = new_inv · inv_corr  where  inv_corr = 1/(S_p · new_inv).
        // This is applied ONCE to the single new_inv ct (not 128 separate ct·ct multiplies)
        // and then final_mul proceeds unchanged, giving:
        //   final_i = partial_i · new_inv' = partial_i · new_inv · inv_corr
        //           = partial_i · new_inv / (S_p · new_inv)
        //           = partial_i / S_p  — identical to the post-final renorm, applied
        //             associatively to the single-ct factor.
        //
        // Level flow (design estimates, verified empirically via OBELISK_SOFTMAX_TRACE):
        //   new_inv (post-update_inv_D) ~L9
        //   S_p (row-sum of partials)   ~L5 (partial's natural level before Step5 alignment)
        //   sigma_f = new_inv ⊙ S_p    → align new_inv copy down to L5, multiply → L4
        //   partial-BTS lift sigma_f    → L1 → BTS → L16
        //   GS ~4 iters on sigma_f      → ~L8   (inv_corr)
        //   new_inv' = new_inv × inv_corr → align to min(L9,L8)=L8, multiply → L7
        //   Step 5 alignment then aligns new_inv'(L7) with partial (L5) → modswitch
        //     new_inv' down to L5 (partial stays at L5)
        //   final_mul: partial(L5) × new_inv'(L5) → L4
        //   drain to target_output_L=3 (modswitch one step)
        //   L_out = 3  ✓
        //
        // Why fold into new_inv vs post-final: folding costs 0 extra BTS on the 128
        // out cts (BTS is only on the SINGLE sigma_f ct). Post-final applied BTS AFTER
        // final_mul → multiplied inv_corr into ALL 128 out cts → L 3→2. Here new_inv
        // absorbs inv_corr before final_mul, single-ct ops only → L_out=3.
        //
        // Enabled when key_mask present (masked path) and not row_renorm_disabled()
        // and OBELISK_SOFTMAX_PREFOLD_RENORM != "0" (default ON for masked path).
        // The unmasked post-final renorm path is kept exactly as-is (key_mask==nullptr).
        const bool use_partial_renorm =
            outlier && partial_renorm_enabled() && !row_renorm_disabled();
        const bool use_prefold_renorm = (key_mask != nullptr)
            && !row_renorm_disabled()
            && !use_partial_renorm
            && prefold_renorm_enabled()
            && head_needs_row_renorm(layer_id, head_id);
        if (use_prefold_renorm) {
            if (diag_h) {
                std::cout << "  [diag] pre-fold row renorm: folding inv_corr into new_inv\n";
            }

            // Step A: S_p = Σ_j partial_j (plain adds, level-free — same row-sum
            // machinery the block uses to build σ for he_inv, reused on current partials).
            // Partials at this point are at their natural level from update_inv_D (~L5);
            // Step 5 alignment hasn't run yet so new_inv is still at ~L9.
            PhantomCiphertext S_p = upd.partial[0];
            for (std::size_t i = 1; i < seq_len; ++i) {
                obelisk::primitives::modswitch_align_inplace(pctx, upd.partial[i], S_p);
                add_inplace(pctx, S_p, upd.partial[i]);
            }
            // Ensure all partials are at S_p's level (modswitch_align_inplace may have
            // dropped some; make the vector uniform so Step 5 alignment is a no-op on them).
            {
                const std::size_t L_sp = S_p.coeff_modulus_size();
                for (std::size_t i = 0; i < seq_len; ++i) {
                    if (upd.partial[i].coeff_modulus_size() > L_sp) {
                        common::modswitch_down_to(pctx, upd.partial[i], L_sp);
                    }
                }
            }
            // Stabilize S_p numerically (same ε as post-final renorm).
            PhantomPlaintext eps_sp_pt = encode_scalar(ctx, 1e-5,
                                                       S_p.chain_index(), S_p.scale());
            add_plain_inplace(pctx, S_p, eps_sp_pt);
            S_p.set_scale(canonical_scale);

            if (common::trace_enabled()) {
                std::cout << "  [level prefold] S_p L=" << S_p.coeff_modulus_size()
                          << "  new_inv L=" << upd.new_inv.coeff_modulus_size() << "\n";
            }

            // Step B: sigma_f = new_inv ⊙ S_p  (one ct·ct multiply + relin + rescale;
            // ct_ct_mult aligns levels first). Work on a COPY of new_inv so the original
            // is preserved at its high level for Step D.
            PhantomCiphertext new_inv_copy = upd.new_inv;
            PhantomCiphertext sigma_f = ct_ct_mult(pctx, relin,
                                                   std::move(new_inv_copy),
                                                   S_p,
                                                   canonical_scale);
            if (common::trace_enabled()) {
                std::cout << "  [level prefold] sigma_f (new_inv⊙S_p) L="
                          << sigma_f.coeff_modulus_size() << "\n";
            }

            // Step C: inv_corr = goldschmidt_inverse_with_bts(sigma_f).
            // Reuses the EXACT machinery of renormalize_row_sums_goldschmidt — partial
            // BTS lift on the single row-sum ct + common::goldschmidt_inverse with the
            // same gs_iters policy (OBELISK_SOFTMAX_GS_ITERS env). Does NOT touch any
            // out tensor (operates only on the single sigma_f ct).
            PhantomCiphertext inv_corr = goldschmidt_inverse_with_bts(
                ctx, bts, relin, std::move(sigma_f), canonical_scale);
            if (common::trace_enabled()) {
                std::cout << "  [level prefold] inv_corr (GS) L="
                          << inv_corr.coeff_modulus_size() << "\n";
            }

            // Step D: new_inv' = new_inv × inv_corr  (one ct·ct multiply + relin + rescale,
            // after level alignment). upd.new_inv is modified in-place; it is still at its
            // high level (~L9) because only the copy was consumed in Step B.
            upd.new_inv = ct_ct_mult(pctx, relin,
                                     std::move(upd.new_inv),
                                     inv_corr,
                                     canonical_scale);
            if (common::trace_enabled()) {
                std::cout << "  [level prefold] new_inv' L="
                          << upd.new_inv.coeff_modulus_size() << "\n";
            }
            // Step 5 (alignment below) will now align new_inv'(~L7) with partial(~L5).
        }

        // ─── Step 5: align new_inv with partial ─────────────────────────
        if (upd.new_inv.chain_index() < upd.partial[0].chain_index()) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, upd.new_inv, upd.partial[0]);
        } else if (upd.new_inv.chain_index() > upd.partial[0].chain_index()) {
            for (std::size_t i = 0; i < seq_len; ++i) {
                obelisk::primitives::modswitch_to_match_inplace(pctx, upd.partial[i], upd.new_inv);
            }
        }
        if (use_prefold_renorm && common::trace_enabled()) {
            std::cout << "  [level prefold] after step5 align: new_inv' L="
                      << upd.new_inv.coeff_modulus_size()
                      << "  partial[0] L=" << upd.partial[0].coeff_modulus_size() << "\n";
        }

        // Outlier row-sum: normalize partials at L≈4 (no BTS) before final_mul.
        if (use_partial_renorm) {
            if (diag_h) {
                std::cout << "  [diag] pre-final Goldschmidt partial renorm\n";
            }
            renormalize_partials_pre_final(ctx, relin, upd.partial, canonical_scale);
        }

        // ─── Step 6: final ct·ct mult (THOR: int(1/(2δ))+1 then × inv) ───
        const std::size_t L_pre_final = upd.partial[0].coeff_modulus_size();
        const double new_inv_delta = upd.new_delta;
        const std::uint64_t k_final = final_int_factor(new_inv_delta, outlier);

        std::uint64_t k_final_eff = k_final;
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (k_final_eff > 1) {
                multiply_int_scalar_inplace(pctx, upd.partial[i], k_final_eff);
            }
            multiply_inplace(pctx, upd.partial[i], upd.new_inv);
            relinearize_inplace(pctx, upd.partial[i], relin);
            rescale_to_next_inplace(pctx, upd.partial[i]);
            upd.partial[i].set_scale(canonical_scale);
            out[h][i] = std::move(upd.partial[i]);
            if (dbg && i == 0) {
                common::trace("final_mul", L_pre_final,
                                out[h][i].coeff_modulus_size());
            }
            if (diag_h && i == 0) {
                std::cout << "  [diag] new_inv_delta=" << std::scientific
                          << new_inv_delta
                          << "  k_final=int(1/δ)=" << k_final
                          << "  (THOR complex: int(1/(2δ))+1="
                          << thor_complex_delta_int_factor(new_inv_delta) << ")"
                          << std::defaultfloat << "\n";
                diag_print_slot(ctx, "out[0] final", out[h][i],
                                kDiagB, kDiagSq, batch);
            }
        }

        // Post-final renorm (PARTIAL BTS on row-sum ct + Goldschmidt; never a
        // full-tensor 768-ct BTS). Skipped when a padding mask is present AND the
        // pre-fold renorm already handled the correction (use_prefold_renorm=true):
        // the fold folds inv_corr into new_inv BEFORE final_mul → L_out stays 3.
        // Without a mask OR when pre-fold is disabled, behavior is unchanged.
        // OBELISK_SOFTMAX_MASK_RENORM=1 forces the post-final path even with masking
        // (kept for A/B comparison; overrides pre-fold in masked path).
        // NO_ROW_RENORM=1 always disables both paths.
        const bool mask_renorm_on = (key_mask != nullptr) &&
            (std::getenv("OBELISK_SOFTMAX_MASK_RENORM") != nullptr);
        if ((key_mask == nullptr || mask_renorm_on) &&
            !row_renorm_disabled() && !use_partial_renorm && !use_prefold_renorm &&
            head_needs_row_renorm(layer_id, head_id)) {
            if (diag_h) {
                std::cout << "  [diag] post-final Goldschmidt row renorm\n";
            }
            renormalize_row_sums_goldschmidt(ctx, bts, relin, out[h], seq_len,
                                             canonical_scale);
        }
        }  // !use_plain (THOR update path)

        // ─── Re-zero padding on the final softmax (sm = where(mask, sm, 0)) ──
        // Mirrors eval_he_faithful.softmax_he line 126. With exp_u already masked
        // to 0 on padding keys (above) and the row-renorm off, the final softmax
        // on padding keys is already 0 (0·inv_sum = 0), so this second mask is
        // REDUNDANT and would cost a SECOND level (mask multiply needs a rescale
        // in this phantom — see apply_mask_inplace note). It is therefore OFF by
        // default; OBELISK_SOFTMAX_MASK_REZERO=1 re-enables it (matches the ref
        // exactly, at the cost of one more output level).
        if (key_mask != nullptr &&
            std::getenv("OBELISK_SOFTMAX_MASK_REZERO") != nullptr) {
            for (std::size_t i = 0; i < seq_len; ++i) {
                apply_mask_inplace(ctx, out[h][i], *key_mask, i, batch, seq_len,
                                   canonical_scale);
            }
        }

        for (std::size_t i = 0; i < seq_len; ++i) {
            const std::size_t L_pre_drain = out[h][i].coeff_modulus_size();
            drain_ct_to_target_L(pctx, out[h][i], target_output_L);
            if (dbg && i == 0) {
                common::trace("drain_out", L_pre_drain,
                                out[h][i].coeff_modulus_size());
            }
        }

        if (dbg && h == 0) {
            const std::size_t L_out = out[h][0].coeff_modulus_size();
            if (L_out != target_output_L) {
                std::cout << "  [level] WARNING: L_out=" << L_out
                          << " != target_output_L=" << target_output_L << "\n";
            }
        }

        if (diag_h) {
            std::cout << "[diag] row-sum analysis (L_out may be < target_output_L="
                      << target_output_L << ", no output BTS):\n";
            diag_analyze_row_sums(ctx, out[h], batch, seq_len);
        }

        input[h].clear();
        input[h].shrink_to_fit();
    }

    return out;
}

}  // namespace obelisk::blocks::softmax_l13

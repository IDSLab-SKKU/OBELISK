// softmax_l13 — THOR-style softmax (poly exp + he_inv + update_inv_D) for the
// integrated encoder path. One block per variant: layer 2 → softmax2_l13,
// every other layer → this block.
//
// Contract:
//   input   Score = Q·K^T/√HD per head (1/√HD folded into W_Q/W_K offline),
//           L=13 integrated path (standalone L=12 also works; L_in ≥ 8)
//   output  attention probabilities, L=3 — drain-only, never BTS on outputs
//
// Per-layer variant (layer_id selects sm1 vs sm2):
//   sm1 (layer != 2): shifted = (Score − kSm1Mid)/32, P_EXP1, l=2 → 1× update_inv_D
//   sm2 (layer == 2): shifted = Score/64,            P_EXP2, l=4 → 2× update_inv_D

#include "softmax_l13.cuh"
#include "softmax_exp_c_table.cuh"  // per-(layer,head) exp_c calibration table
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (Phase 0 primitive)
#include "encode_scalar.cuh"        // primitives::encode_scalar
#include "modswitch.cuh"            // primitives::modswitch_align_inplace / to_match_inplace
#include "complex_pairing.cuh"      // primitives::pack_pair / unpack_pair (he_inv FLB)
#include "he_inv_numerator.cuh"     // public numerator of he_inv (no encryption)
#include "bts.cuh"                  // Bts / BtsParams (he_inv_ceiling_sweep)
#include "ckks_params.cuh"          // CkksParams::default_preset (he_inv_ceiling_sweep)

#include "phantom.h"

#include <algorithm>
#include <array>
#include <cmath>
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

// ═══════════════════════════════════════════════════════════════════════
//  Private helpers, kept in the obelisk::blocks::softmax_common namespace
//  (shared naming with softmax2_l13) and reached via the `common =` alias
//  declared below.
// ═══════════════════════════════════════════════════════════════════════
namespace obelisk::blocks::softmax_common {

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

// sm1 exp poly (P_EXP1, low-to-high).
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

// sm2 exp poly (P_EXP2, low-to-high).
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

// sm2 deg-11 exp poly (P_EXP2, low-to-high; same coefficients as softmax2_l13).
// Used by the OBELISK_SM1_DENOM64 path: deg-11 + 1 update_inv_D pass lands at
// L_out=3 (the deg-15 array above needs 2 updates → L_out=1). See sm1_denom64().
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
// kSm1InvEpsilon: the en-start of the delta-tracked NR (= the assumed σ·an at
// iteration 0). It sets (1) the smallest invertible σ (floor ≈ epsilon) and
// (2) the noise margin at the inline-BTS iteration: en lags the true σ·an for
// the first iterations, so bn_temp = (en+1) − bn_eff cancels two ~1 values down
// to ~1e-3 right at the BTS; BTS noise can flip that margin negative → an →
// −1/σ → downstream divergence. The worst margin sits at a resonance σ≈0.15 and
// scales ~linearly with epsilon — a noise-margin ceiling, not an algorithmic one.
// Raising epsilon extends the per-head ceiling but under-converges the
// smallest-σ heads when one layer spans a wide σ range, so a single epsilon
// cannot fix cross-task divergence; the per-(layer,head) exp_c table does.
// Kept at the tuned 2^-15. Env OBELISK_SM1_INV_EPSILON=<v> to A/B.
constexpr double kSm1InvEpsilonDefault = 1.0 / 32768.0;  // 2^-15
double sm1_inv_epsilon() {
    if (const char* e = std::getenv("OBELISK_SM1_INV_EPSILON")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return kSm1InvEpsilonDefault;
}
constexpr double kSm1InvEpsilon = kSm1InvEpsilonDefault;

// sm1 exp_u scale-DOWN factor (< 1; symmetric to sm2_exp_c() in softmax2_l13).
// Softmax is scale-invariant (c cancels in update_inv_D), so c affects only the
// first he_inv's Σ magnitude, never the softmax result. Folded into the padding
// mask (apply_mask_inplace, exp_scale=c) so it is level-free. Default 0.45
// moves the worst measured Σmax (~0.16, above he_inv's ~0.1 ceiling) down to
// ≈0.072 < 0.1. Revert with OBELISK_SM1_EXP_C=1.
double sm1_exp_c() {
    if (const char* e = std::getenv("OBELISK_SM1_EXP_C")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return 0.45;
}

// ─── sm1 denom=64 representation (env: OBELISK_SM1_DENOM64=1, default OFF) ──────
// Correctness-neutral re-representation of the sm1 exp path. Peaked heads'
// shifted values can exceed the deg-15 poly's fit window (|shifted|>0.5) →
// extrapolation → row-sum Σ inflates → he_inv diverges cross-task. denom=64
// halves shifted (in-window) and uses the sm2 deg-11 poly (kSm2Deg11ExpCoeffs,
// mid=0) + 1 update_inv_D pass, landing at L_out=3. The denominator cancels in
// softmax, so this computes the SAME true softmax — it only moves Σ into
// he_inv's valid window. The exp_c lift (default 650) compensates the tiny
// exp_u (below the he_inv epsilon floor 2^-15) so Σ stays invertible; it
// cancels in softmax like the denom (scale invariance).
// Default OFF → the sm1 path is byte-identical to the default.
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
    // 650 centers all (task,layer,head) σ inside he_inv's window; feasible
    // range [243,1763]. See sm1_denom64() note.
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

// ─── Padding mask ────────────────────────────────────────────────────────
// SLOT LAYOUT (anti-diag): in query-offset ciphertext `i`, slot[sq·B + b] holds
// KEY position (sq + i) mod S of batch b. The caller passes the BASE mask
// `mask_base[sk·B + b] = key_mask[b, key=sk]` (key-position layout). For ct `i`
// the APPLIED mask must therefore be rotated: applied[sq·B+b] =
// mask_base[((sq+i)%S)·B + b], built on the host (plaintext, free) per `i`.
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

// MASK SCALE / LEVEL NOTE — see softmax2_l13.cu for the full rationale. In
// this phantom fork a per-slot 0/1 mask encoded at scale 1 decodes to all zeros
// (integer-coeff rounding), and at scale Δ=2^46 the product overflows the prime
// unless rescaled, so faithful masking costs exactly ONE rescale (1 level). No
// BTS is added.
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
// Faithful port of THOR's he_inv (softmax.py).
// Removes complex-packing tricks (imult/conjugate denoising) since OBELISK
// uses real-only packing per head.
//
// Inputs: numerator (a public constant, 1 at every call site), bn_init
// (denominator = sigma_exp). The numerator is never encrypted: it enters the
// first update through a plaintext multiply (he_inv_numerator.cuh).
// Software-side `delta` tracks accumulated integer scalings so we can apply
// `multiply_int_scalar_inplace` (Phase 0, 0-level) without losing semantics.
//
// Output: ciphertext approximating numerator / bn_init, with output_delta tracking
// the residual integer-scalar factor (final value = ct_decode / output_delta).
struct InvResult {
    PhantomCiphertext ct;
    double delta;
    double output_precision;
};

InvResult he_inv(CkksContext& ctx, Bts& bts,
                 const PhantomRelinKey& relin,
                 double numerator, PhantomCiphertext bn_init,
                 double epsilon, double alpha,
                 double canonical_scale,
                 bool force_sigma_bts_only = false) {
    const auto& pctx = ctx.context();

    PhantomCiphertext bn = std::move(bn_init);
    // Numerator: the public constant `numerator`, at bn's level and entry scale,
    // until the first update
    // multiplies it into bn_temp with a plaintext multiply; a ciphertext after.
    bool   an_public       = true;
    double an_public_value = numerator;
    double an_public_scale = bn.scale();
    PhantomCiphertext an;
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
    // Needs the client's secret key: client-role test harness only; in a
    // server-role process secret_key() aborts with a message.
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
        // THOR's inline BTS, minus complex-packing tricks (real-only packing);
        // keeps the *16 pre-BTS / *(1/(16·1.2)) post-BTS noise-tolerance scaling.
        if ((an_public ? bn.coeff_modulus_size() : an.coeff_modulus_size()) < bts_trigger_L) {
            if (an_public) {
                // Only with a raised OBELISK_HE_INV_BTS_MIN_L: the numerator is
                // bootstrapped before its first update, so it needs a ciphertext.
                an = common::public_constant_ciphertext(ctx, bn, an_public_value, an_public_scale);
                an_public = false;
            }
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
                // BTS on sum CT (bn = σ) only; restart the numerator as the
                // public constant 1 at bn's level and scale.
                common::modswitch_to_lowest(pctx, bn);
                bn = bts.apply(bn);
                bn.set_scale(canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                bn_delta *= kPostBtsScale;

                an_public       = true;
                an_public_value = 1.0;
                an_public_scale = bn.scale();
                an              = PhantomCiphertext();
                an_delta = 1.0;
            } else if (std::getenv("OBELISK_HEINV_PAIR") == nullptr ||
                       std::string(std::getenv("OBELISK_HEINV_PAIR")) != "0") {
                // FLB (he_inv): an, bn are two independent real cts booted at the
                // same point → pack into ONE complex boot (2 real boots → 1),
                // lossless. unpack_pair returns 2·boot(an), 2·boot(bn); absorb the
                // ×2 via kPostBtsScale·0.5 so the result is bit-identical to the
                // two-boot path. DEFAULT ON; OBELISK_HEINV_PAIR=0 disables.
                common::modswitch_to_lowest(pctx, an);
                common::modswitch_to_lowest(pctx, bn);
                an.set_scale(canonical_scale);
                bn.set_scale(canonical_scale);
                PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, an, bn);
                z.set_scale(canonical_scale);
                z = bts.apply(z);   // 1 complex boot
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
                an = bts.apply(an);
                an.set_scale(canonical_scale);
                common::modswitch_to_lowest(pctx, bn);
                bn = bts.apply(bn);
                bn.set_scale(canonical_scale);
                an = mult_const(ctx, an, kPostBtsScale, canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                an_delta *= kPostBtsScale;
                bn_delta *= kPostBtsScale;
            }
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
        if (an_public) {
            an = common::mul_public_constant(ctx, std::move(bn_temp_for_an), an_public_value,
                                             an_public_scale, canonical_scale);
            an_public = false;
        } else {
            an = ct_ct_mult(pctx, relin, std::move(an), std::move(bn_temp_for_an),
                            canonical_scale);
        }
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

    if (an_public)   // the loop did not run (epsilon already ≥ 1 − alpha)
        an = common::public_constant_ciphertext(ctx, bn, an_public_value, an_public_scale);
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

    common::modswitch_to_lowest(pctx, row_sum_ct);
    row_sum_ct = bts.apply(row_sum_ct);
    row_sum_ct.set_scale(canonical_scale);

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

// Universal (all layers, all heads): the Goldschmidt-on-sum path leaves a
// uniform row-sum bias on every head, so the post-final row renorm applies
// everywhere. Disable with OBELISK_SOFTMAX_NO_ROW_RENORM=1.
bool head_needs_row_renorm(std::size_t layer_id, std::size_t head_index) {
    (void)head_index;
    (void)layer_id;
    return true;
}

// bert_base layer-0 h3/h10 high-logit heads; kept layer-0 scoped (decoupled
// from the universal row_renorm) so the env-gated partial-renorm path is
// unchanged for layers > 0.
bool head_is_outlier(std::size_t layer_id, std::size_t head_index) {
    (void)head_index;
    return layer_id == 0;
}

// ─── THOR update_inv_D port ─────────────────────────────────────────────
// Faithful port of THOR's update_inv_D (softmax.py).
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
                          bool use_goldschmidt_on_sum) {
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
    // BTS-scaling fix: THOR's fixed ×2^6=64 overflows for PEAKED attention rows
    // under this preset's boundary_K=25 (summation ∈ (4/seq, 4], so ×64 → 256 ≫
    // K; the CKKS minimax mod-reduction then diverges and corrupts the WHOLE
    // ct, in-band slots included). sum_scale=2 keeps the peaked slot at 0.32·K
    // while lifting the smallest spread slot above the BTS noise floor; the
    // matching ×(1/scale) restore after BTS costs the same level as the old
    // ÷64. Tunable: OBELISK_SOFTMAX_SUMSCALE.
    long sum_scale = 2;
    if (const char* v = std::getenv("OBELISK_SOFTMAX_SUMSCALE")) {
        long s = std::atol(v);
        if (s >= 1) sum_scale = s;
    }
    multiply_int_scalar_inplace(pctx, summation,
                                static_cast<std::uint64_t>(sum_scale));
    common::modswitch_to_lowest(pctx, summation);
    summation = bts.apply(summation);
    summation.set_scale(canonical_scale);
    summation = mult_const(ctx, summation,
                           1.0 / static_cast<double>(sum_scale), canonical_scale);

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
        const int gs_iters = goldschmidt_iters_for_L(L_sum, 4);
        new_inv_ct = common::goldschmidt_inverse(
            ctx, summation, gs_iters, relin, canonical_scale, nullptr, 0);
        new_delta = 1.0;
        new_precision = 1.0;
    } else {

        const double epsilon2 = output_precision / 128.0 / 2.0;
        const double inv_alpha = alpha / 10.0;
        InvResult new_inv_res = he_inv(ctx, bts, relin,
                                       /*numerator=*/1.0, std::move(summation),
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
    // Test harness: one client-role process encrypts its own σ ramp, runs he_inv
    // and decrypts the result (the encrypted cascade never runs this).
    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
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

    // Numerator: the public constant 1 at σ's level and scale — exactly as the block does.

    std::cout << "[he-inv-sweep] epsilon=" << std::scientific << eps
              << std::defaultfloat << "  alpha=" << softmax_output_alpha()
              << "  input_L=" << he_inv_input_L
              << "  buckets=" << n_buckets << "  σ∈[" << sigma_lo << ", "
              << sigma_hi << "]\n";

    InvResult inv = he_inv(ctx, bts, relin, /*numerator=*/1.0, std::move(sigma_ct),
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
    // Test harness (client role), as he_inv_ceiling_sweep.
    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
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


        InvResult inv = he_inv(ctx, bts, relin, /*numerator=*/1.0, std::move(sigma_ct),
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

    // sm1 denom=64 re-representation (env-gated, default OFF → unchanged): swap
    // the exp poly to the scale-64 sm2 deg-11 poly + 1 update_inv_D pass; denom
    // and exp_c cancel in softmax, Σ moves into he_inv's window (see sm1_denom64()).
    const bool denom64 = (layer_id != 2) && sm1_denom64();
    // The deg-11 poly expects shifted = score/64 but the block input is
    // score/(√HD·32) folded, so poly(0.5·s) is needed. A ×0.5 ciphertext rescale
    // would cost a level; fold the 0.5 into the coefficients instead
    // (poly(0.5·s) = Σ (c_k·0.5^k)·s^k — host-side, level-free).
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
    // The sm2 deg-11 poly is fit for 1 update_inv_D pass (L_out=3; deg-15 needs
    // 2 updates → L_out=1), so the denom=64 path uses 1 update — matching the
    // default sm1 update count; only the poly + denom representation differ.
    const int n_update_total =
        denom64 ? 1 : (variant.n_update_loop + 1);

    const std::size_t NH = cfg.num_heads;
    (void)cfg.head_dim;  // 1/√HD prescale is folded into W_Q/W_K offline

    std::vector<Tensor> out(NH);

    for (std::size_t h = 0; h < NH; ++h) {
        const std::size_t head_id = (NH == 1) ? global_head_index : h;
        Tensor& exp_h = input[h];
        out[h].resize(seq_len);
        const bool outlier = head_is_outlier(layer_id, head_id);
        const bool use_plain = plain_softmax_enabled();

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

        // ─── Step 1: exp poly + 1 squaring (n=2) ──────────────────────────
        const bool skip_prescale_mult = std::abs(prescale - 1.0) < 1e-15;
        for (std::size_t i = 0; i < seq_len; ++i) {
            PhantomCiphertext s = skip_prescale_mult
                ? std::move(exp_h[i])
                : mult_const(ctx, exp_h[i], prescale, canonical_scale);
            // denom=64: the 0.5 rides the poly coefficients (denom64_coeffs,
            // level-free), so he_inv still enters at the same L as default sm1.
            if (std::abs(shift_offset) > 1e-15) {
                PhantomPlaintext shift_pt = encode_scalar(ctx, shift_offset,
                                                         s.chain_index(), s.scale());
                add_plain_inplace(pctx, s, shift_pt);
            }

            PhantomCiphertext poly_out = eval_exp_poly(ctx, relin, s,
                                                       exp_coeffs,
                                                       exp_n_coeffs,
                                                       canonical_scale);
            square_in_place(pctx, relin, poly_out, canonical_scale);
            // denom=64 exp_c lift (level-free integer scalar). With the scale-64
            // poly exp_u is tiny (below the he_inv epsilon floor 2^-15); the
            // lift restores Σ to an invertible magnitude and cancels in softmax.
            // Applied here (not via the mask) so it fires when key_mask is nullptr.
            if (denom64) {
                multiply_int_scalar_inplace(pctx, poly_out, sm1_denom64_exp_c());
            }
            // ─── Padding mask: exp_u = where(key_mask, exp_u, 0) ───────────
            // Costs 1 rescale, NO BTS (see apply_mask_inplace note).
            if (key_mask != nullptr) {
                // sm1 folds the softmax-invariant scale-down c into the mask
                // (level-free); a per-(layer,head) table overrides the global
                // sm1_exp_c() when installed. In denom=64 mode the lift was
                // already applied above, so the mask carries only the 0/1 pattern.
                const double exp_c = (layer_id == 2 || denom64)
                    ? 1.0
                    : obelisk::blocks::softmax_exp_c_for(layer_id, head_id,
                                                         sm1_exp_c());
                apply_mask_inplace(ctx, poly_out, *key_mask, i, batch, seq_len,
                                   canonical_scale, exp_c);
            }
            exp_h[i] = std::move(poly_out);
        }

        // ─── Step 2: row sum ────────────────────────────────────────────
        PhantomCiphertext sigma = exp_h[0];
        for (std::size_t i = 1; i < seq_len; ++i) {
            add_inplace(pctx, sigma, exp_h[i]);
        }

        // ─── Step 3: he_inv(sigma) ───────────────────────────────────────

        // sm1 (layer != 2) uses the env-overridable, ceiling-extended epsilon;
        // sm2 (layer == 2) keeps its own calibrated inv_epsilon (kSm2InvEpsilon).
        const double first_inv_epsilon =
            (layer_id == 2) ? variant.inv_epsilon : sm1_inv_epsilon();
        InvResult inv = he_inv(ctx, bts, relin,
                               /*numerator=*/1.0, std::move(sigma),
                               first_inv_epsilon, softmax_output_alpha(),
                               canonical_scale,
                               bts_sigma_only_enabled());

        std::vector<PhantomCiphertext> exp_work = std::move(exp_h);
        PhantomCiphertext inv_ct = std::move(inv.ct);
        const double inv_delta = inv.delta;

        if (use_plain) {
            // Plain softmax: out_i ≈ int(1/δ)·u_i · inv  (no update_inv_D, no square).
            const std::uint64_t k_inv =
                thor_antidiag_final_int_factor(inv_delta);

            align_vector_to_shallowest_L(pctx, exp_work);
            obelisk::primitives::modswitch_to_match_inplace(pctx, inv_ct, exp_work[0]);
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
            }
        } else {
        // ─── Step 4: update_inv_D (×1 sm1, ×2 sm2) ─────────────────────
        double inv_delta_track = inv_delta;
        double inv_precision = inv.output_precision;

        UpdateResult upd;
        for (int u = 0; u < n_update_total; ++u) {
            const bool is_final = (u == n_update_total - 1);
            const double upd_alpha = is_final ? softmax_output_alpha() : kInternalAlpha;
            upd = update_inv_D(ctx, bts, relin,
                               std::move(exp_work),
                               inv_ct, inv_delta_track, inv_precision,
                               upd_alpha, is_final, batch, seq_len,
                               canonical_scale,
                               /*use_goldschmidt_on_sum=*/true);
            if (!is_final) {
                exp_work = std::move(upd.partial);
                inv_ct = std::move(upd.new_inv);
                inv_delta_track = upd.new_delta;
                inv_precision = upd.new_precision;
            }
        }

        // ─── Pre-fold row renorm: fold inv_corr into new_inv BEFORE final_mul ──
        // final_i = partial_i·new_inv, so Σ_j final_j = S_p·new_inv (S_p = Σ_j
        // partial_j). Folding inv_corr = 1/(S_p·new_inv) into new_inv gives
        // final_i = partial_i/S_p — identical to the post-final renorm, applied
        // associatively to the single-ct factor: one BTS on the single sigma_f
        // ct instead of a post-final multiply on all 128 outputs (L 3→2).
        // Must run BEFORE Step-5 alignment: new_inv must still be at its natural
        // post-update level (~L9); after alignment it would sit at partial's ~L5
        // and the two extra ct·ct mults would exhaust the budget → L_out=2.
        // Enabled when key_mask is present and renorm is not disabled;
        // OBELISK_SOFTMAX_PREFOLD_RENORM=0 reverts. The unmasked post-final
        // renorm path is unchanged (key_mask==nullptr).
        const bool use_partial_renorm =
            outlier && partial_renorm_enabled() && !row_renorm_disabled();
        const bool use_prefold_renorm = (key_mask != nullptr)
            && !row_renorm_disabled()
            && !use_partial_renorm
            && prefold_renorm_enabled()
            && head_needs_row_renorm(layer_id, head_id);
        if (use_prefold_renorm) {
            // Step A: S_p = Σ_j partial_j (plain adds, level-free). Partials are
            // at their natural update_inv_D level (~L5); Step-5 alignment hasn't
            // run yet so new_inv is still at ~L9.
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

            // Step B: sigma_f = new_inv ⊙ S_p (ct_ct_mult aligns levels first).
            // Work on a COPY of new_inv so the original keeps its high level
            // for Step D.
            PhantomCiphertext new_inv_copy = upd.new_inv;
            PhantomCiphertext sigma_f = ct_ct_mult(pctx, relin,
                                                   std::move(new_inv_copy),
                                                   S_p,
                                                   canonical_scale);

            // Step C: inv_corr via partial-BTS lift on the single sigma_f ct +
            // Goldschmidt (same machinery as the post-final renorm); no out
            // tensor is touched.
            PhantomCiphertext inv_corr = goldschmidt_inverse_with_bts(
                ctx, bts, relin, std::move(sigma_f), canonical_scale);

            // Step D: new_inv' = new_inv × inv_corr (in place; only the copy
            // was consumed in Step B, so new_inv is still at ~L9).
            upd.new_inv = ct_ct_mult(pctx, relin,
                                     std::move(upd.new_inv),
                                     inv_corr,
                                     canonical_scale);
        }

        // ─── Step 5: align new_inv with partial ─────────────────────────
        if (upd.new_inv.chain_index() < upd.partial[0].chain_index()) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, upd.new_inv, upd.partial[0]);
        } else if (upd.new_inv.chain_index() > upd.partial[0].chain_index()) {
            for (std::size_t i = 0; i < seq_len; ++i) {
                obelisk::primitives::modswitch_to_match_inplace(pctx, upd.partial[i], upd.new_inv);
            }
        }

        // Outlier row-sum: normalize partials at L≈4 (no BTS) before final_mul.
        if (use_partial_renorm) {
            renormalize_partials_pre_final(ctx, relin, upd.partial, canonical_scale);
        }

        // ─── Step 6: final ct·ct mult (THOR: int(1/(2δ))+1 then × inv) ───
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
        }

        // Post-final renorm (PARTIAL BTS on the row-sum ct + Goldschmidt; never
        // a full-tensor 768-ct BTS). Skipped when the pre-fold renorm already
        // handled the correction (masked path, L_out stays 3).
        // OBELISK_SOFTMAX_MASK_RENORM=1 forces the post-final path with masking
        // (A/B); NO_ROW_RENORM=1 always disables both paths.
        const bool mask_renorm_on = (key_mask != nullptr) &&
            (std::getenv("OBELISK_SOFTMAX_MASK_RENORM") != nullptr);
        if ((key_mask == nullptr || mask_renorm_on) &&
            !row_renorm_disabled() && !use_partial_renorm && !use_prefold_renorm &&
            head_needs_row_renorm(layer_id, head_id)) {
            renormalize_row_sums_goldschmidt(ctx, bts, relin, out[h], seq_len,
                                             canonical_scale);
        }
        }  // !use_plain (THOR update path)

        // ─── Re-zero padding on the final softmax (sm = where(mask, sm, 0)) ──
        // With exp_u already masked to 0 on padding keys and the row-renorm off,
        // the padding softmax is already 0, so this second mask is redundant and
        // would cost a SECOND level (the mask multiply needs a rescale — see
        // apply_mask_inplace note). OFF by default;
        // OBELISK_SOFTMAX_MASK_REZERO=1 re-enables (one more output level).
        if (key_mask != nullptr &&
            std::getenv("OBELISK_SOFTMAX_MASK_REZERO") != nullptr) {
            for (std::size_t i = 0; i < seq_len; ++i) {
                apply_mask_inplace(ctx, out[h][i], *key_mask, i, batch, seq_len,
                                   canonical_scale);
            }
        }

        for (std::size_t i = 0; i < seq_len; ++i) {
            drain_ct_to_target_L(pctx, out[h][i], target_output_L);
        }

        input[h].clear();
        input[h].shrink_to_fit();
    }

    return out;
}

}  // namespace obelisk::blocks::softmax_l13

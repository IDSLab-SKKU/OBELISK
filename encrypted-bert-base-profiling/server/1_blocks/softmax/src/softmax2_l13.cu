// softmax2_l13 — deg-11 softmax variant for layer 2 (sm2). One block per
// variant: layer 2 → this block, every other layer → softmax_l13.
//
// Contract:
//   input   Score = Q·K^T/√HD (scale folded into W_Q/W_K offline)
//           L=13 unmasked / L=14 masked
//   output  attention probabilities, L=3
//
// deg-11 (not 15): the deg-15 sm2 poly overruns the level budget by one,
// breaking the L_out=3 contract; deg-11 saves exactly that level.
// Masked input needs +1 level: a 0/1 mask cannot ride an existing rescale
// at logp=46 (a scale-2^0 plaintext encodes to zero), so it costs one
// dedicated rescale wherever it lands — charged to the upstream budget.

#include "softmax2_l13.cuh"
#include "softmax_exp_c_table.cuh"  // per-(layer,head) exp_c calibration table
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (Phase 0 primitive)
#include "encode_scalar.cuh"        // primitives::encode_scalar
#include "modswitch.cuh"            // primitives::modswitch_align_inplace / to_match_inplace
#include "he_inv_numerator.cuh"     // public numerator of he_inv (no encryption)
#include "complex_pairing.cuh"      // primitives::pack_pair / unpack_pair (paired he_inv bootstrap)

#include "phantom.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ═══════════════════════════════════════════════════════════════════════
//  Private helpers, kept in the obelisk::blocks::softmax_common namespace
//  (shared naming with softmax_l13) and reached via the `common =` alias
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

namespace obelisk::blocks::softmax2_l13 {

namespace common = obelisk::blocks::softmax_common;

namespace {

// SM2-ONLY block (layer 2's he_softmax2). The sm1 variant lives in softmax_l13;
// this block always runs sm2 regardless of layer_id.
//
// sm2 exp poly — DEG-11 (Chebyshev LSQ on shifted∈[-0.5,0.5], low-to-high).
// Accuracy-neutral vs deg-15 at task level; costs 1 fewer HE level (exp_poly 13→9).
//
// EXP SCALE-UP: softmax is scale-invariant (softmax_i = c·exp_u_i / (c·Σ)), and
// the masked row-sum Σ is tiny — below he_inv's inv_epsilon floor, which clamps
// and under-normalizes rows. exp_u is therefore scaled UP by c so the masked Σ
// lands inside he_inv's window (epsilon, ~0.1 ceiling]; past the ceiling he_inv
// overshoots to a NEGATIVE 1/σ and downstream Goldschmidt diverges. c is FOLDED
// INTO THE PADDING MASK (apply_mask_inplace, exp_scale=c) so it rides the
// mask's existing rescale → zero extra level, and c cancels in update_inv_D so
// only the first he_inv is affected. Revert via OBELISK_SM2_EXP_C=1.
//
// ROW-RENORM: the goldschmidt-on-sum new_inv still leaves masked rows under/
// over-normalized; the fused post-final row-renorm
// (renormalize_fused_with_new_inv) inverts Σpartial robustly and applies it in
// ONE output multiply, so the masked output spends only one final level.
constexpr int kSm2ExpNumCoeffs = 12;   // deg-11
constexpr double kSm2ExpCoeffs[kSm2ExpNumCoeffs] = {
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

// SM2FIX (10/16, env-gated, default OFF → byte-identical): the deg-11 polynomial above equals
// 8.616e-5·exp(8x) on x = Score/64, fitted for TWO update passes (P^2 ∝ exp(Score/4), each pass squares).
// With the deployed ONE pass, layer 2 computes softmax(Score/2). OBELISK_SM2_EXP_COEFFS = 12 comma-separated
// low-to-high coefficients (run.sh SM2FIX=1) replaces it with a deg-11 fit of c·exp(16x), so the one pass
// gives softmax(Score). Same degree, same depth, same number of operations; fitted on training data.
const double* sm2_exp_coeffs() {
    static double buf[kSm2ExpNumCoeffs];
    static const double* p = []() -> const double* {
        const char* e = std::getenv("OBELISK_SM2_EXP_COEFFS");
        if (e == nullptr || *e == '\0') return kSm2ExpCoeffs;
        const std::string s(e);
        std::size_t pos = 0;
        int n = 0;
        while (n < kSm2ExpNumCoeffs && pos <= s.size()) {
            const std::size_t q = s.find(',', pos);
            buf[n++] = std::stod(s.substr(pos, q == std::string::npos ? std::string::npos : q - pos));
            if (q == std::string::npos) break;
            pos = q + 1;
        }
        if (n != kSm2ExpNumCoeffs)
            throw std::runtime_error("OBELISK_SM2_EXP_COEFFS: need 12 comma-separated coefficients");
        return buf;
    }();
    return p;
}

// c — exp_u scale-up factor folded into the mask. Tunable via OBELISK_SM2_EXP_C.
// Bounded ABOVE by the sink ([CLS]) heads: their peaked rows make the
// final-pass summation explode past Goldschmidt's (0,2) basin (new_inv → ±1e44
// → whole head diverges), and no cheap HE op can clamp that dynamic range back
// (he_inv would need more iters than the level budget; a polynomial cannot
// saturate; min/compare costs ~13 levels) — so the SOURCE is bounded by
// lowering c until every head's summation stays in-basin and every head's
// masked Σmax stays under the he_inv ceiling.
double sm2_exp_c() {
    if (const char* e = std::getenv("OBELISK_SM2_EXP_C")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return 256.0;  // keeps every measured head's Σmax under the he_inv ceiling;
                   // larger values overflow the sink heads
}

// ─── Per-head SINK exp_c override ────────────────────────────────────────────
// Sink ([CLS]) heads can carry an HE-accumulated-error-inflated σ that pushes
// the first he_inv past its ceiling to a NON-FINITE value, poisoning the whole
// cascade. The softmax output is the ratio
//   out_i = (exp_u_i·inv_D)² / Σ_j (exp_u_j·inv_D)²,
// so inv_D CANCELS — it only needs to be FINITE and per-row-constant, not
// accurate. A LOW per-head exp_c drops the sink head's scaled σ below the
// ceiling → he_inv stays finite → the renorm cancellation makes the output
// correct. Folded into the padding-mask multiply (which carries fractional
// values for free) → level-free, no extra BTS/rescale.
//
// Env (default OFF → byte-identical):
//   OBELISK_SM2_SINK_HEADS=0,9       comma list of sink head ids on layer 2
//   OBELISK_SM2_SINK_EXP_C=0.001     scalar for ALL listed heads, OR a comma
//                                    list PARALLEL to SINK_HEADS (per-head: a
//                                    too-low c pushes the tiniest σ slot below
//                                    the he_inv floor → negative overshoot →
//                                    the fused-renorm Goldschmidt diverges).
// Only fires on layer 2 sm2 (this block). Bulk heads keep sm2_exp_c() / the table.
// Returns the 0-based position of head_id within OBELISK_SM2_SINK_HEADS, or -1.
int sm2_sink_index(std::size_t head_id) {
    const char* e = std::getenv("OBELISK_SM2_SINK_HEADS");
    if (e == nullptr) return -1;
    std::string s(e);
    std::size_t pos = 0;
    int idx = 0;
    while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        const std::string tok = s.substr(pos, comma == std::string::npos
                                                  ? std::string::npos : comma - pos);
        if (!tok.empty() &&
            static_cast<std::size_t>(std::atol(tok.c_str())) == head_id) {
            return idx;
        }
        ++idx;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return -1;
}

bool sm2_head_is_sink(std::size_t head_id) {
    return sm2_sink_index(head_id) >= 0;
}

// exp_c for a sink head. OBELISK_SM2_SINK_EXP_C is either a single value (all heads)
// or a comma list parallel to OBELISK_SM2_SINK_HEADS (per-head). Default 0.001.
double sm2_sink_exp_c(std::size_t head_id) {
    const char* e = std::getenv("OBELISK_SM2_SINK_EXP_C");
    if (e == nullptr) return 0.001;
    std::string s(e);
    if (s.find(',') == std::string::npos) {           // single scalar → all heads
        const double v = std::atof(s.c_str());
        return v > 0.0 ? v : 0.001;
    }
    const int idx = sm2_sink_index(head_id);           // per-head list
    if (idx < 0) return 0.001;
    std::size_t pos = 0;
    int k = 0;
    while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        const std::string tok = s.substr(pos, comma == std::string::npos
                                                  ? std::string::npos : comma - pos);
        if (k == idx) {
            const double v = std::atof(tok.c_str());
            return v > 0.0 ? v : 0.001;
        }
        ++k;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return 0.001;
}

// Domain envelope (THOR he_softmax2 — wide range / outliers, layer 2).
constexpr double kSm2Min = -70.0;
constexpr double kSm2Max = 70.0;
constexpr double kSm2Mid = (kSm2Min + kSm2Max) / 2.0;  // 0
constexpr double kSm2Scale = 64.0;
constexpr double kSm2InvEpsilonDefault = 1.0 / 262144.0;  // 2^-18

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
    int n_coeffs;       // 12 (deg-11 sm2)
    double mid;
    double scale;
    double inv_epsilon;
    int n_update_loop;  // log2(l) - 1: sm2 = 1 (l=4) → 2 update_inv_D passes
};

// A larger inv_epsilon starts he_inv's convergence (en=epsilon) higher → fewer
// NR iters → he_inv exits 1 level higher; combined with deg-11 that keeps
// `partial` 1 level higher, so final_mul reaches L=3 instead of 2.
// Caveat: a larger floor clips very small σ on the wide sm2 domain, hence the
// 2^-18 default. Env OBELISK_SM2_INV_EPS_LOG2=<n> sets inv_epsilon = 2^-n.
double sm2_inv_epsilon() {
    if (const char* e = std::getenv("OBELISK_SM2_INV_EPS_LOG2")) {
        const long n = std::atol(e);
        if (n > 0) return std::ldexp(1.0, -static_cast<int>(n));
    }
    return kSm2InvEpsilonDefault;
}

// sm2 runs ONE update_inv_D pass by default (n_update_loop=0), the same
// structure as sm1. The former 2nd "sharpening" pass (sm ← sm²/Σsm²) costs the
// level that forced masked sm2 to L=2 from L=13 input; dropping it reclaims
// that level (L=3, no upstream bump). The 1-pass softmax is ∝exp_u², slightly
// softer than the 2-pass ∝exp_u⁴ — a level/latency tradeoff, not an accuracy
// bug. 2-pass (OBELISK_SM2_NUPDATE=1) reaches full accuracy either at L=2, or
// at L=3 via OBELISK_SM2_PARTIAL_BTS=1 (per-head partial-BTS refresh of the
// 128 partial cts before the final multiply — ~128 boots/head, expensive, so
// OFF by default) or a +1 upstream L=14 feed.
int sm2_n_update_loop() {
    if (const char* e = std::getenv("OBELISK_SM2_NUPDATE")) {
        const long n = std::atol(e);
        if (n >= 0) return static_cast<int>(n);
    }
    return 0;  // 1 update_inv_D pass — reclaims a level (L=13→3 masked); task-neutral
}

// sm2-only: variant is layer-independent here.
const SoftmaxVariant& variant_for_layer(std::size_t /*layer_id*/) {
    static const SoftmaxVariant v = {
        sm2_exp_coeffs(), kSm2ExpNumCoeffs, kSm2Mid, kSm2Scale, sm2_inv_epsilon(),
        sm2_n_update_loop(),
    };
    return v;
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
// See softmax_l13.cu for the slot layout. The BASE mask is key-position layout
// mask_base[sk·B+b]; for query-offset ct `i` the applied mask is rotated
// applied[sq·B+b] = mask_base[((sq+i)%S)·B+b] (built host-side, free).
std::vector<double> build_rotated_mask(const std::vector<double>& mask_base,
                                       std::size_t i,
                                       std::size_t batch, std::size_t seq_len) {
    std::vector<double> applied(batch * seq_len, 0.0);
    for (std::size_t sq = 0; sq < seq_len; ++sq) {
        const std::size_t sk = (sq + i) % seq_len;
        const std::size_t dst = sq * batch;
        const std::size_t src = sk * batch;
        for (std::size_t b = 0; b < batch; ++b) {
            applied[dst + b] = mask_base[src + b];
        }
    }
    return applied;
}

// MASK SCALE / LEVEL NOTE: in this phantom fork the encoder rounds plaintext
// polynomial coeffs to integers, so a per-slot 0/1 mask encoded at scale 1
// decodes to ALL ZEROS; a faithful mask needs scale ≳ 2^20, and its product
// with exp_u (at Δ=2^46 in a ~2^46–51 prime) overflows the prime unless
// rescaled. Faithful masking therefore costs exactly ONE rescale (1 level),
// no matter where in the multiplicative chain it lands. NO BTS is added.
// `exp_scale` (= c, the softmax-invariant exp_u scale-up) is folded into the
// mask values, riding the existing rescale → zero extra level; padding slots
// stay exactly 0 (c·0=0).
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
// levels (lower chain_index) down to the other's level.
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

// ─── Real-valued sigma and paired he_inv bootstrap (layer 2) ──────────────────
// Without OBELISK_RESCALE_ROUND / OBELISK_MODDOWN_EXACT, every rescale and key switch adds a small
// error whose mean is not zero (Phantom's floor rescale and fast-conversion ModDown, rns.cu and
// rns_bconv.cu); its e1*s part lands in the slots whose roots of unity lie closest to 1,
// mostly as an imaginary part. The masked layer-2 exp_u values are tiny before exp_c, and
// the 128 key-offset ciphertexts add that error coherently, so sigma can carry an imaginary
// part as large as its real part in those slots. he_inv's Newton step multiplies the
// imaginary part by about 4 per iteration and feeds it into the real part through b^2; with
// the two separate an / bn bootstraps it survives the bootstrap, and (en+1) - b turns negative.
//   SIGMA_REAL: exp_u carries c/2 in the padding mask and sigma <- sigma + conj(sigma) before
//               he_inv (one key switch, no level); k doubles in update_inv_D, so partial,
//               and everything after it, is unchanged.
//   HEINV_PAIR: he_inv's inline bootstrap packs an + i*bn into one bootstrap and unpacks with
//               a conjugation (as softmax_l13.cu does), so both come back real; one bootstrap
//               per head instead of two.
// Env-gated: OBELISK_SM2_SIGMA_REAL=1, OBELISK_SM2_HEINV_PAIR=1 (run.sh sets both); unset = as shipped.
bool sm2_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::string(v) == "1";
}
bool sm2_sigma_real() { static const bool on = sm2_env_on("OBELISK_SM2_SIGMA_REAL"); return on; }
bool sm2_heinv_pair() { static const bool on = sm2_env_on("OBELISK_SM2_HEINV_PAIR"); return on; }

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
            } else if (sm2_heinv_pair()) {
                // One complex bootstrap of an + i*bn; unpack_pair returns 2*an and 2*bn,
                // both real, and the x2 rides the post-bootstrap constant.
                common::modswitch_to_lowest(pctx, an);
                common::modswitch_to_lowest(pctx, bn);
                an.set_scale(canonical_scale);
                bn.set_scale(canonical_scale);
                PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, an, bn);
                z.set_scale(canonical_scale);
                z = bts.apply(z);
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

    // ─── Robust post-final row-renorm (sm2 masked) ──────────────────────────
    // out_i ← out_i / row_sigma so every REAL query row sums to 1; PADDING query
    // rows (row_sigma ≈ 0) must stay BOUNDED (they are discarded downstream).
    // Raw Goldschmidt 1/x converges only for x ∈ (0,2) but row sums span
    // [~0, ~5.3], so it is conditioned with two free (folded) transforms:
    //   1. BASIN DIVIDE by D (renorm_div, default 4): maps the peaked max into
    //      (0,2). One const-mult on the SUM ct only, not the outputs.
    //   2. POSITIVE FLOOR (renorm_eps, default 0.02): keeps padding/noise-
    //      negative rows strictly positive; small in true row_sigma units so
    //      real rows are essentially unbiased.
    // After Goldschmidt(g) = D/(row_sigma+eps), one ×(1/D) on the INVERSE (not
    // per-output) restores 1/(row_sigma+eps); the iter count is capped so tiny
    // rows get a BOUNDED under-estimate instead of a many-iter blow-up.
    // Tunable: OBELISK_SM2_RENORM_DIV, OBELISK_SM2_RENORM_EPS,
    //          OBELISK_SM2_RENORM_GS_ITERS / OBELISK_SOFTMAX_GS_ITERS.
    double renorm_div = 4.0;
    if (const char* v = std::getenv("OBELISK_SM2_RENORM_DIV")) {
        double d = std::atof(v); if (d >= 1.0) renorm_div = d;
    }
    double renorm_eps = 0.02;
    if (const char* v = std::getenv("OBELISK_SM2_RENORM_EPS")) {
        double e = std::atof(v); if (e >= 0.0) renorm_eps = e;
    }

    common::modswitch_to_lowest(pctx, row_sigma);
    row_sigma = bts.apply(row_sigma);
    row_sigma.set_scale(canonical_scale);

    // g = (row_sigma + eps) / D  — basin divide + positive floor, one const-mult
    // (1 level) and one add_plain (0 level). add the eps BEFORE the divide so the
    // floor is expressed in true row_sigma units.
    {
        PhantomPlaintext eps_pt = encode_scalar(ctx, renorm_eps,
                                                row_sigma.chain_index(),
                                                row_sigma.scale());
        add_plain_inplace(pctx, row_sigma, eps_pt);
        row_sigma.set_scale(canonical_scale);
    }
    row_sigma = mult_const(ctx, row_sigma, 1.0 / renorm_div, canonical_scale);

    const std::size_t L_bts = row_sigma.coeff_modulus_size();
    int gs_iters = goldschmidt_iters_for_L(L_bts, 2);
    if (const char* gi = std::getenv("OBELISK_SM2_RENORM_GS_ITERS")) {
        gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
    } else if (const char* gi2 = std::getenv("OBELISK_SOFTMAX_GS_ITERS")) {
        gs_iters = std::max(1, static_cast<int>(std::atol(gi2)));
    } else {
        gs_iters = std::min(gs_iters, 6);  // default cap: latency vs accuracy
    }
    int gs_bts_at = 0;
    if (const char* gb = std::getenv("OBELISK_SM2_RENORM_GS_BTS_AT")) {
        gs_bts_at = static_cast<int>(std::atol(gb));
    }
    PhantomCiphertext inv_sigma = common::goldschmidt_inverse(
        ctx, row_sigma, gs_iters, relin, canonical_scale,
        gs_bts_at > 0 ? &bts : nullptr, gs_bts_at);
    // Goldschmidt returned D/(row_sigma+eps); compensate ×(1/D) → 1/(row_sigma+eps).
    // One const-mult on the inverse (1 level), NOT per-output.
    inv_sigma = mult_const(ctx, inv_sigma, 1.0 / renorm_div, canonical_scale);

    // Align inv_sigma with the outputs, then one ct·ct multiply per output.
    if (inv_sigma.chain_index() < outs[0].chain_index()) {
        obelisk::primitives::modswitch_to_match_inplace(pctx, inv_sigma, outs[0]);
    } else if (inv_sigma.chain_index() > outs[0].chain_index()) {
        for (std::size_t i = 0; i < seq_len; ++i) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, outs[i], inv_sigma);
        }
    }

    for (std::size_t i = 0; i < seq_len; ++i) {
        outs[i].set_scale(canonical_scale);
        multiply_inplace(pctx, outs[i], inv_sigma);
        relinearize_inplace(pctx, outs[i], relin);
        rescale_to_next_inplace(pctx, outs[i]);
        outs[i].set_scale(canonical_scale);
    }
}

bool row_renorm_disabled() {
    return std::getenv("OBELISK_SOFTMAX_NO_ROW_RENORM") != nullptr;
}

// FUSED robust row-renorm (masked path). Replaces final_mul + post-renorm by a
// SINGLE output multiply so the masked output stays at L=2 (the mask rescale
// already spent the lever-2 level). On entry `partial[i]` are the raw
// update_inv_D partials (with the THOR int-scalar applied) at L_pre_final and
// `new_inv` ≈ 1/Σpartial (imperfect, the source of the row-sum bias). We:
//   1. row_sigma := new_inv · Σ_j partial_j            (well-conditioned ∈ [~0,~5])
//   2. BTS row_sigma; inv_sigma := 1/(row_sigma + eps) via basin-divide + positive
//      floored Goldschmidt (floor bounds padding rows where Σpartial≈0)
//   3. combined := new_inv · inv_sigma = new_inv/(new_inv·Σpartial+eps) ≈ 1/Σpartial
//   4. partial[i] ← partial[i] · combined               (single ct·ct → L−1)
// Steps 1–3 run on the BTS-headroom inverse ciphertexts; only step 4 touches the
// output level. Result: out_i = partial_i/Σpartial = exact normalized softmax,
// rows sum to 1, padding rows bounded. NO full 768-ct BTS (one partial BTS on the
// single row-sum ct). Tunable: OBELISK_SM2_RENORM_DIV (basin, default 4),
// OBELISK_SM2_RENORM_EPS (floor in row_sigma units, default 0.05),
// OBELISK_SM2_RENORM_GS_ITERS / OBELISK_SOFTMAX_GS_ITERS.
void renormalize_fused_with_new_inv(CkksContext& ctx, Bts& bts,
                                    const PhantomRelinKey& relin,
                                    std::vector<PhantomCiphertext>& partial,
                                    PhantomCiphertext new_inv,
                                    std::size_t seq_len,
                                    double canonical_scale) {
    const auto& pctx = ctx.context();
    if (partial.empty()) return;

    // D=4 is the only basin that keeps the most-peaked rows (row_sigma up to
    // ~7) under 2 without over-shrinking the low rows; a SMALL eps (0.002)
    // bounds the near-zero rows without biasing the legit low-but-real rows.
    double renorm_div = 4.0;
    if (const char* v = std::getenv("OBELISK_SM2_RENORM_DIV")) {
        double d = std::atof(v); if (d >= 1.0) renorm_div = d;
    }
    double renorm_eps = 0.002;
    if (const char* v = std::getenv("OBELISK_SM2_RENORM_EPS")) {
        double e = std::atof(v); if (e >= 0.0) renorm_eps = e;
    }

    // 1. Σ_j partial_j  (free adds), then row_sigma = new_inv · Σpartial.
    PhantomCiphertext sum_p = partial[0];
    for (std::size_t i = 1; i < seq_len; ++i) {
        obelisk::primitives::modswitch_align_inplace(pctx, partial[i], sum_p);
        add_inplace(pctx, sum_p, partial[i]);
    }
    PhantomCiphertext row_sigma = ct_ct_mult(pctx, relin, new_inv, std::move(sum_p),
                                             canonical_scale);

    // 2. BTS + robust floored inverse: inv_sigma = 1/(row_sigma + eps).
    common::modswitch_to_lowest(pctx, row_sigma);
    row_sigma = bts.apply(row_sigma);
    row_sigma.set_scale(canonical_scale);
    {
        PhantomPlaintext eps_pt = encode_scalar(ctx, renorm_eps,
                                                row_sigma.chain_index(),
                                                row_sigma.scale());
        add_plain_inplace(pctx, row_sigma, eps_pt);
        row_sigma.set_scale(canonical_scale);
    }
    row_sigma = mult_const(ctx, row_sigma, 1.0 / renorm_div, canonical_scale);

    // 8 iters converge the low-but-real rows (x≈0.02 after ÷D wants ~8 iters;
    // more iters amplify CKKS noise on near-zero slots). The mid-iteration BTS
    // (gs_bts_at=5) refreshes accumulated noise — without it, 8-9 iters
    // intermittently tip a whole head's near-zero slots past the |1−x|<1
    // boundary and the head diverges (non-deterministic).
    // Override: OBELISK_SM2_RENORM_GS_ITERS / OBELISK_SM2_RENORM_GS_BTS_AT.
    int gs_iters = 8;
    if (const char* gi = std::getenv("OBELISK_SM2_RENORM_GS_ITERS")) {
        gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
    } else if (const char* gi2 = std::getenv("OBELISK_SOFTMAX_GS_ITERS")) {
        gs_iters = std::max(1, static_cast<int>(std::atol(gi2)));
    }
    int gs_bts_at = 5;
    if (const char* gb = std::getenv("OBELISK_SM2_RENORM_GS_BTS_AT")) {
        gs_bts_at = static_cast<int>(std::atol(gb));
    }
    // Inverse method. Raw Goldschmidt converges only for the (eps/D, 2) basin and
    // DIVERGES on the most-peaked rows (row_sigma up to ~7 → near the basin edge
    // after ÷D, where CKKS noise tips |1−x|>1). he_inv (THOR) tracks an internal
    // delta and converges over the FULL dynamic range with no (0,2) restriction,
    // so it eliminates the peaked-row outliers; it costs more levels but the BTS
    // here gives L≈15 of headroom. OBELISK_SM2_RENORM_HE_INV=1 selects it.
    PhantomCiphertext inv_sigma;
    if (std::getenv("OBELISK_SM2_RENORM_HE_INV")) {
        // he_inv(an=1, bn=row_sigma) ≈ 1/row_sigma (= D/(true row_sigma + eps)).
        InvResult ir = he_inv(ctx, bts, relin, /*numerator=*/1.0, std::move(row_sigma),
                              /*epsilon=*/1.0 / 256.0, /*alpha=*/softmax_output_alpha(),
                              canonical_scale, /*force_sigma_bts_only=*/false);
        inv_sigma = std::move(ir.ct);
        // he_inv returns ct ≈ delta/row_sigma; fold its delta into the basin restore.
        inv_sigma = mult_const(ctx, inv_sigma,
                               1.0 / (renorm_div * ir.delta), canonical_scale);
    } else {
        inv_sigma = common::goldschmidt_inverse(
            ctx, row_sigma, gs_iters, relin, canonical_scale,
            gs_bts_at > 0 ? &bts : nullptr, gs_bts_at);
        inv_sigma = mult_const(ctx, inv_sigma, 1.0 / renorm_div, canonical_scale);
    }

    // 3. combined = new_inv · inv_sigma  (= 1/Σpartial). new_inv exits update_inv_D
    // at L_pre_final (=3), which would cap combined at L=2 and the final output at
    // L=1. So refresh new_inv with ONE partial BTS (single ct, NOT a 768-ct full
    // BTS) so combined lands high; the output then spends only the single final
    // multiply. new_inv ≈ 1/Σpartial reaches ~50 on near-empty rows (well above
    // BTS boundary_K=25), so scale DOWN before the BTS and back UP after.
    constexpr double kNewInvBtsDown = 1.0 / 16.0;
    new_inv = mult_const(ctx, new_inv, kNewInvBtsDown, canonical_scale);
    common::modswitch_to_lowest(pctx, new_inv);
    new_inv = bts.apply(new_inv);
    new_inv.set_scale(canonical_scale);
    new_inv = mult_const(ctx, new_inv, 1.0 / kNewInvBtsDown, canonical_scale);
    PhantomCiphertext combined = ct_ct_mult(pctx, relin, std::move(new_inv),
                                            std::move(inv_sigma), canonical_scale);

    // 4. partial[i] ← partial[i] · combined  (single output multiply → L−1).
    // combined comes from the BTS-headroom inverse, so it is at a higher level
    // than the partials; drop it to each partial's level then multiply.
    //
    // 2-PASS LEVEL RECLAIM (OBELISK_SM2_PARTIAL_BTS): in 2-pass mode the 2nd
    // update_inv_D square lowers the partials an extra level (output L=2); to
    // restore L=3 the head's seq_len partial cts are partial-BTS-refreshed
    // (head-level, NEVER the full 768-ct tensor) before the final multiply.
    // Off by default: the 1-pass default already lands at L=3 with no BTS.
    if (std::getenv("OBELISK_SM2_PARTIAL_BTS")) {
        // Peaked partials are well below boundary_K, but the BTS noise window
        // prefers small values and the THOR int-scalar already inflated them:
        // scale down before BTS, restore after.
        constexpr double kPartialBtsDown = 1.0 / 16.0;
        for (std::size_t i = 0; i < seq_len; ++i) {
            partial[i] = mult_const(ctx, partial[i], kPartialBtsDown, canonical_scale);
            common::modswitch_to_lowest(pctx, partial[i]);
            partial[i] = bts.apply(partial[i]);
            partial[i].set_scale(canonical_scale);
            partial[i] = mult_const(ctx, partial[i], 1.0 / kPartialBtsDown,
                                    canonical_scale);
        }
    }
    for (std::size_t i = 0; i < seq_len; ++i) {
        PhantomCiphertext c = combined;
        align_levels(pctx, c, partial[i]);
        partial[i].set_scale(canonical_scale);
        c.set_scale(canonical_scale);
        multiply_inplace(pctx, partial[i], c);
        relinearize_inplace(pctx, partial[i], relin);
        rescale_to_next_inplace(pctx, partial[i]);
        partial[i].set_scale(canonical_scale);
    }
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
                          bool use_goldschmidt_on_sum,
                          bool masked = false,
                          std::uint64_t k_mult = 1) {
    const auto& pctx = ctx.context();
    const std::size_t n_keys = exp_u.size();

    // k = max(int(1/D_delta/2), 1) — integer factor to absorb partial delta correction
    // (times k_mult: 2 when exp_u carries c/2 for the real-valued sigma, sm2_sigma_real()).
    const std::uint64_t k = k_mult * std::max<std::uint64_t>(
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
    // BTS-scaling fix (mirrors softmax_l13.cu sm1): THOR's fixed ×2^6=64
    // overflows for PEAKED attention rows under this preset's boundary_K=25
    // (summation ∈ (4/seq, 4], so ×64 → 256 ≫ K → the CKKS minimax
    // mod-reduction diverges and poisons the whole ct). sum_scale=2 keeps the
    // peaked slot at 0.32·K while the spread slot stays above the BTS noise
    // floor; the ×(1/sum_scale) restore costs the same level as the old ÷64.
    // Tunable: OBELISK_SM2_SUMSCALE (falls back to OBELISK_SOFTMAX_SUMSCALE).
    long sum_scale = 2;
    if (const char* v = std::getenv("OBELISK_SM2_SUMSCALE")) {
        long s = std::atol(v);
        if (s >= 1) sum_scale = s;
    } else if (const char* v2 = std::getenv("OBELISK_SOFTMAX_SUMSCALE")) {
        long s = std::atol(v2);
        if (s >= 1) sum_scale = s;
    }
    // Goldschmidt basin: goldschmidt_inverse converges only for x ∈ (0,2), and
    // the summation's peaked rows overshoot that basin, so summation is
    // pre-divided by gs_basin — folded into the EXISTING post-BTS restore
    // (÷sum_scale → ÷(sum_scale·gs_basin)), zero extra levels; the ×(1/gs_basin)
    // compensation on new_inv (below) restores 1/S.
    // The divisor is per pass and per masked/unmasked: the final pass is far
    // more peaked than the non-final pass (a basin/floor tuned for the final
    // pass would drown the non-final pass's real signal), and the masked
    // summation is smaller (sums over ~real-len keys), so its basin must shrink
    // or the spread rows get divided into the floor. The conditioning applies
    // ONLY to the raw-goldschmidt path — he_inv tracks its own delta and
    // converges over the full dynamic range, so it gets the CLEAN summation
    // (basin/eps there would inject an additive scale error).
    // Caveat: spread rows divided into the basin can fall below the post-BTS
    // CKKS noise and cannot be recovered cleanly — the hard ceiling of the
    // goldschmidt-on-sum refinement. Tunable: OBELISK_SM2_GS_BASIN0 (non-final
    // masked), OBELISK_SM2_GS_BASIN (final).
    long gs_basin_div;
    if (use_goldschmidt_on_sum) {
        if (final_inv) {
            gs_basin_div = masked ? 2 : 4;
        } else {
            gs_basin_div = masked ? 6 : 1;  // non-final: peaked summation ≈3.85
        }
    } else {
        gs_basin_div = 1;
    }
    if (use_goldschmidt_on_sum) {
        if (!final_inv) {
            if (const char* v = std::getenv("OBELISK_SM2_GS_BASIN0")) {
                long d = std::atol(v);
                if (d >= 1) gs_basin_div = d;
            }
        }
        if (const char* v = std::getenv("OBELISK_SM2_GS_BASIN")) {
            long d = std::atol(v);
            if (d >= 1) gs_basin_div = final_inv ? d : gs_basin_div;
        }
    }
    multiply_int_scalar_inplace(pctx, summation,
                                static_cast<std::uint64_t>(sum_scale));
    common::modswitch_to_lowest(pctx, summation);
    summation = bts.apply(summation);
    summation.set_scale(canonical_scale);
    // Restore ÷sum_scale AND (goldschmidt path only) pre-divide ÷gs_basin in one
    // (free) const-mult.
    summation = mult_const(
        ctx, summation,
        1.0 / (static_cast<double>(sum_scale) * static_cast<double>(gs_basin_div)),
        canonical_scale);

    // Positive floor — GOLDSCHMIDT PATH ONLY. Near-zero/padding rows carry CKKS
    // noise that can go negative, and goldschmidt_inverse(x) with x ≤ 0 has
    // |1−x|>1 and DIVERGES; the floor gs_eps lifts every slot strictly
    // positive. Per pass and per masked/unmasked: unmasked final needs 0.5
    // (negative padding slots), masked final needs 0.1 (a large floor swamps
    // the smaller masked summation and the path diverges; smaller floors fail
    // to lift the slightly-negative padding slots), non-final 1e-2 (a large
    // floor would drown the small-S spread rows). The floor is exactly why raw
    // goldschmidt cannot normalize sm2's wide range, so it is suppressed on the
    // he_inv path. Tunable: OBELISK_SM2_GS_EPS / OBELISK_SM2_GS_EPS0.
    if (use_goldschmidt_on_sum) {
        double gs_eps = final_inv ? (masked ? 0.1 : 0.5) : 1e-2;
        if (const char* v = std::getenv("OBELISK_SM2_GS_EPS")) {
            double e = std::atof(v);
            if (e > 0.0) gs_eps = final_inv ? e : gs_eps;
        }
        if (!final_inv) {
            if (const char* v = std::getenv("OBELISK_SM2_GS_EPS0")) {
                double e = std::atof(v);
                if (e >= 0.0) gs_eps = e;
            }
        }
        PhantomPlaintext eps_sum_pt = encode_scalar(ctx, gs_eps, summation.chain_index(),
                                                     summation.scale());
        add_plain_inplace(pctx, summation, eps_sum_pt);
        summation.set_scale(canonical_scale);

        // No in-block clamp for exploding sink-row summations: every robust
        // bound needs a wide inverse or a sign the level budget cannot afford;
        // the SOURCE is bounded instead via the exp scale-up c (see sm2_exp_c()).
    }

    // Step 4: 1 / summation — he_inv (THOR, wide dynamic range) or Goldschmidt
    // (row sums already near 1 after BTS; better for outlier heads, no post renorm).
    PhantomCiphertext new_inv_ct;
    double new_delta = 1.0;
    double new_precision = 1.0;

    if (use_goldschmidt_on_sum) {
        const std::size_t L_sum = summation.coeff_modulus_size();
        // Reserve: align+final_mul on partial (~2) + headroom.
        int gs_iters = goldschmidt_iters_for_L(L_sum, 4);
        // Spread rows give a small summation that wants ~8 iters, but the level
        // budget affords ~5 (spread heads under-normalize; the post-final
        // renorm absorbs it). Extra iters need a mid-iteration BTS that is
        // non-deterministically unstable here, so it is OFF by default.
        // Env OBELISK_SM2_UPD_GS_ITERS / OBELISK_SM2_UPD_GS_BTS_AT to experiment.
        int gs_bts_at = 0;
        if (const char* gi = std::getenv("OBELISK_SM2_UPD_GS_ITERS")) {
            gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
        }
        if (const char* gb = std::getenv("OBELISK_SM2_UPD_GS_BTS_AT")) {
            gs_bts_at = static_cast<int>(std::atol(gb));
        }
        new_inv_ct = common::goldschmidt_inverse(
            ctx, summation, gs_iters, relin, canonical_scale,
            gs_bts_at > 0 ? &bts : nullptr, gs_bts_at);
        // summation was pre-divided by gs_basin (free, in the restore above), so
        // Goldschmidt returned gs_basin/S. Compensate ×(1/gs_basin) → 1/S. This
        // ×const costs one level; the subsequent universal row-renorm (which is
        // itself Goldschmidt-based and needs row sums in (0,2)) relies on this so
        // the rows it sees sum to ~1 rather than ~gs_basin (else it diverges too).
        if (gs_basin_div > 1) {
            new_inv_ct = mult_const(ctx, new_inv_ct,
                                    1.0 / static_cast<double>(gs_basin_div),
                                    canonical_scale);
        }
        new_delta = 1.0;
        new_precision = 1.0;
    } else {

        const double epsilon2 = output_precision / 128.0 / 2.0;
        const double inv_alpha = use_goldschmidt_on_sum ? alpha : (alpha / 10.0);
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

double qk_matrix_fold_scale(std::size_t /*layer_id*/, std::size_t head_dim) {
    const double denom = 64.0;  // sm2-only: he_softmax2 scale
    const double qk_prescale =
        1.0 / (std::sqrt(static_cast<double>(head_dim)) * denom);
    return std::sqrt(qk_prescale);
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
            "softmax2_l13: key_mask size=" + std::to_string(key_mask->size()) +
            " != sparse_slots=" + std::to_string(sparse_slots));
    }

    if (target_output_L < 1) {
        throw std::runtime_error(
            "softmax2_l13: target_output_L must be >= 1");
    }

    common::check_inputs(input, cfg, batch, seq_len, sparse_slots);

    const SoftmaxVariant& variant = variant_for_layer(layer_id);
    const double prescale = qk_folded_in_weights ? 1.0 : (1.0 / variant.scale);
    const double shift_offset = -variant.mid / variant.scale;
    const int n_update_total = variant.n_update_loop + 1;

    // MASKED inv_epsilon: inv_epsilon is he_inv's assumed LOWER bound on Σ; set
    // it just below the scaled masked-Σ minimum so every real row sits above it
    // and he_inv computes the true 1/Σ instead of clamping (a floor above the
    // scaled Σ under-normalizes). OBELISK_SM2_INV_EPS_LOG2 still overrides.
    double inv_epsilon_eff = variant.inv_epsilon;
    if (key_mask != nullptr &&
        std::getenv("OBELISK_SM2_INV_EPS_LOG2") == nullptr) {
        inv_epsilon_eff = std::ldexp(1.0, -15);
    }

    const std::size_t NH = cfg.num_heads;
    (void)cfg.head_dim;  // 1/√HD prescale is folded into W_Q/W_K offline

    std::vector<Tensor> out(NH);

    for (std::size_t h = 0; h < NH; ++h) {
        const std::size_t head_id = (NH == 1) ? global_head_index : h;
        // Per-(layer,head) calibrated exp_c (mask-folded, level-free); falls
        // back to the global sm2_exp_c() when no table is installed. The
        // SINK-head override (see sm2_sink_exp_c()) takes precedence over both.
        const double exp_c = (key_mask == nullptr)
            ? 1.0
            : (sm2_head_is_sink(head_id)
                   ? sm2_sink_exp_c(head_id)
                   : obelisk::blocks::softmax_exp_c_for(layer_id, head_id,
                                                        sm2_exp_c()));
        Tensor& exp_h = input[h];
        out[h].resize(seq_len);
        const bool outlier = head_is_outlier(layer_id, head_id);
        const bool use_plain = plain_softmax_enabled();
        const bool sigma_real = (key_mask != nullptr) && sm2_sigma_real() && !use_plain;

        const std::size_t L_in = exp_h[0].coeff_modulus_size();
        // exp path costs ~6 levels from typical L_in=13; need headroom for he_inv.
        const std::size_t kMinInputL = 8;
        (void)target_output_L;  // drain-only cap on outputs; no output BTS
        if (L_in < kMinInputL) {
            throw std::runtime_error(
                "softmax2_l13: input L=" + std::to_string(L_in) +
                " < " + std::to_string(kMinInputL) +
                " (target_output_L=" + std::to_string(target_output_L) + ")");
        }

        // ─── Step 1: exp poly + 1 squaring (n=2) ──────────────────────────
        const bool skip_prescale_mult = std::abs(prescale - 1.0) < 1e-15;
        for (std::size_t i = 0; i < seq_len; ++i) {
            PhantomCiphertext s = skip_prescale_mult
                ? std::move(exp_h[i])
                : mult_const(ctx, exp_h[i], prescale, canonical_scale);
            if (std::abs(shift_offset) > 1e-15) {
                PhantomPlaintext shift_pt = encode_scalar(ctx, shift_offset,
                                                         s.chain_index(), s.scale());
                add_plain_inplace(pctx, s, shift_pt);
            }

            PhantomCiphertext poly_out = eval_exp_poly(ctx, relin, s,
                                                       variant.exp_coeffs,
                                                       variant.n_coeffs,
                                                       canonical_scale);
            square_in_place(pctx, relin, poly_out, canonical_scale);
            // ─── Padding mask: exp_u = where(key_mask, c·exp_u, 0) ─────────
            // Mask rotated per query-offset i; costs 1 rescale, NO BTS (see
            // apply_mask_inplace note). exp_c (=c) rides this rescale for free.
            // With padding zeroed here, the goldschmidt floor (gs_eps) no
            // longer has to absorb negative padding slots.
            if (key_mask != nullptr) {
                apply_mask_inplace(ctx, poly_out, *key_mask, i, batch, seq_len,
                                   canonical_scale, sigma_real ? 0.5 * exp_c : exp_c);
            }
            exp_h[i] = std::move(poly_out);
        }

        // ─── Step 2: row sum ────────────────────────────────────────────
        PhantomCiphertext sigma = exp_h[0];
        for (std::size_t i = 1; i < seq_len; ++i) {
            add_inplace(pctx, sigma, exp_h[i]);
        }
        if (sigma_real) {
            // exp_u carries c/2, so sigma + conj(sigma) = Re(sigma) at c: one key switch, no level.
            PhantomCiphertext sigma_conj = complex_conjugate(pctx, sigma, bts.galois_keys());
            add_inplace(pctx, sigma, sigma_conj);
        }

        // ─── Step 3: he_inv(sigma) ───────────────────────────────────────
        // MASKED-σ note: with the padding mask, σ sums over only the ~real-len
        // keys and the exp poly's tiny constant term can push a real row's σ
        // below he_inv's inv_epsilon floor, which clamps and returns 1/σ too
        // small. A smaller inv_epsilon needs more NR iters (more levels) and the
        // masked empty rows (σ≈0) make it unstable — hence the exp scale-up.

        InvResult inv = he_inv(ctx, bts, relin,
                               /*numerator=*/1.0, std::move(sigma),
                               inv_epsilon_eff, softmax_output_alpha(),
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
            // sm2 inverse-of-summation method = raw goldschmidt (he_inv needs
            // more Goldschmidt-Newton iters than the post-BTS level budget
            // affords and blows up here). OBELISK_SM2_HE_INV=1 forces the
            // he_inv path for A/B (expected to diverge on this preset).
            const bool use_gs_on_sum =
                (std::getenv("OBELISK_SM2_HE_INV") == nullptr);
            upd = update_inv_D(ctx, bts, relin,
                               std::move(exp_work),
                               inv_ct, inv_delta_track, inv_precision,
                               upd_alpha, is_final, batch, seq_len,
                               canonical_scale,
                               /*use_goldschmidt_on_sum=*/use_gs_on_sum,
                               /*masked=*/key_mask != nullptr,
                               /*k_mult=*/(sigma_real && u == 0) ? 2ULL : 1ULL);
            if (!is_final) {
                exp_work = std::move(upd.partial);
                inv_ct = std::move(upd.new_inv);
                inv_delta_track = upd.new_delta;
                inv_precision = upd.new_precision;
            }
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
        const bool use_partial_renorm =
            outlier && partial_renorm_enabled() && !row_renorm_disabled();
        if (use_partial_renorm) {
            renormalize_partials_pre_final(ctx, relin, upd.partial, canonical_scale);
        }

        // Decide the normalization path. With the padding MASK on, a SEPARATE
        // post-final renorm multiply would cost one more output level, so the
        // renorm is FUSED into the final multiply:
        //   out_i = partial_i·new_inv  ⇒  row_sum = new_inv·Σ_j partial_j
        //   ⇒  out_i / row_sum = partial_i / Σ_j partial_j  (new_inv cancels).
        // Σpartial alone is poorly conditioned for Goldschmidt 1/x (its scale
        // varies head-to-head with new_inv's delta), whereas row_sigma :=
        // new_inv·Σpartial sits in the well-behaved range new_inv already
        // produces. The inverse is built from row_sigma, robustly inverted
        // (basin-divide + positive floor bounds the padding rows), combined as
        //   combined = new_inv · (1/row_sigma) = 1/Σpartial
        // entirely on the BTS-headroom inverse cts, and applied to the RAW
        // partials with a SINGLE ct·ct multiply — the output spends only ONE
        // level. Disable with OBELISK_SOFTMAX_NO_ROW_RENORM=1 (plain new_inv,
        // un-renormalized).
        const bool do_row_renorm =
            !row_renorm_disabled() && !use_partial_renorm &&
            head_needs_row_renorm(layer_id, head_id);
        const bool fuse_renorm = (key_mask != nullptr) && do_row_renorm;

        // ─── Step 6: final ct·ct mult (THOR: int(1/(2δ))+1 then × inv) ───
        const double new_inv_delta = upd.new_delta;
        const std::uint64_t k_final = final_int_factor(new_inv_delta, outlier);

        std::uint64_t k_final_eff = k_final;

        if (fuse_renorm) {
            // Apply the THOR int-scalar (0-level) to every partial first so the
            // fused magnitude matches the unmasked final_mul.
            if (k_final_eff > 1) {
                for (std::size_t i = 0; i < seq_len; ++i) {
                    multiply_int_scalar_inplace(pctx, upd.partial[i], k_final_eff);
                }
            }
            renormalize_fused_with_new_inv(ctx, bts, relin, upd.partial,
                                           upd.new_inv, seq_len, canonical_scale);
            for (std::size_t i = 0; i < seq_len; ++i) {
                out[h][i] = std::move(upd.partial[i]);
            }
        } else {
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

            // Post-final ROBUST row renorm (UNMASKED path only). PARTIAL BTS on
            // the row-sum ct + floored Goldschmidt; never a full-tensor 768-ct
            // BTS. Output L−1.
            if (do_row_renorm) {
                renormalize_row_sums_goldschmidt(ctx, bts, relin, out[h], seq_len,
                                                 canonical_scale);
            }
        }
        }  // !use_plain (THOR update path)

        // ─── Re-zero padding on the final softmax (sm = where(mask, sm, 0)) ──
        // Redundant when exp_u is already masked and row-renorm is off (padding
        // softmax is 0 = 0·inv_sum), and it costs a SECOND output level (mask
        // needs a rescale here), so OFF by default. OBELISK_SOFTMAX_MASK_REZERO=1
        // re-enables (exact ref match, −1 level).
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

}  // namespace obelisk::blocks::softmax2_l13

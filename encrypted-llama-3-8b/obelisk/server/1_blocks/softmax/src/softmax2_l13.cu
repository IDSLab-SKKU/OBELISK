// softmax2_l13 — OBELISK softmax, DEG-11-sm2 variant of softmax_l13 (Option A).
// Forked from softmax_l13 to fix the sm2 (layer 2) L_out=2 contract
// violation: softmax_l13's deg-15 sm2 poly leaves the 2nd update_inv_D pass with
// partial@3 → final_mul@2 (< target 3, code warns). This block swaps sm2 to a
// deg-11 exp poly (1 fewer level: exp_poly 13→9 vs 13→8) so sm2 lands at L=3.
// SM2-ONLY block: always runs he_softmax2 (deg-11) regardless of layer_id. The
// sm1 variant stays in softmax_l13. Pair with softmax_l13 in the pipeline (layer 2
// → softmax2_l13, other layers → softmax_l13). One block per variant.
//
// Variant (sm2, all heads):
//   shifted = Score/64, P_EXP2 DEG-11, l=4 → 2× update_inv_D
//
// Input contract: Score = Q·K^T / √HD (1/√HD folded into W_Q/W_K offline).
//
// LEVEL CONTRACT (masked path): the per-slot padding mask (apply_mask_
// inplace) costs exactly ONE level (one rescale) and CANNOT be reclaimed in-block on
// this phantom: the textbook "fuse the mask into the exp-square's rescale" needs a
// mask plaintext at scale q/Δ, but logp == scale_bits == 46 here ⇒ q/Δ = 2^0, and the
// encoder ROUNDS a 2^0-scale mask to ZERO (measured: scale-1 decodes to all zeros;
// faithful 0/1 masking needs scale ≳ 2^20 → an unavoidable 2nd rescale). The mask
// therefore consumes 1 level no matter where in the multiplicative chain it lands. So
// the masked output is L=2 from L=13 input. To keep the L_out=3 contract the block is
// fed at L=14 (UNMASKED path is L=13→3 as before). The +1 input level is an UPSTREAM
// budget cost (QKV/QK^T/entry must deliver L=14 for the layer-2 sm2 ct). Verified
// (--softmax-l2-check, sst2 layer-2, L=14 in): output L=3, cosine(real)=1.0,
// finite/max_prob 1.2.

#include "softmax2_l13.cuh"
#include "softmax_exp_c_table.cuh"  // per-(layer,head) exp_c calibration table
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (Phase 0 primitive)
#include "encode_scalar.cuh"        // primitives::encode_scalar
#include "modswitch.cuh"            // primitives::modswitch_align_inplace / to_match_inplace
#include "npy.cuh"                  // io::save_npy_f64 (SM2_STAGE_LOCALIZE diag)
#include "complex_pairing.cuh"      // primitives::real_project_double_inplace (accuracy correction)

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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ═══════════════════════════════════════════════════════════════════════
//  Private helpers (formerly softmax_common.{cuh,cu}). Inlined here once
//  softmax2_l13 became the sole consumer — separate library/files were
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

// ─── Accuracy corrections (env, default OFF → deployed path unchanged) ───
// OBELISK_SOFTMAX_REAL_PROJECT=1: after each real (unpaired) boot on sm2's inverse
//   path (he_inv an/bn, renorm input row_sigma, the Goldschmidt mid-iteration boot,
//   the new_inv refresh), keep only the real part (ct + conj(ct) = 2·Re). The ×2 is
//   folded into an adjacent constant or into the level dropped before the boot.
// OBELISK_SOFTMAX_IMAG_DIAG=1: decrypt-only probe of the imaginary part there.
inline bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::string(v) != "0";
}
inline bool real_project_enabled() {
    static const bool v = env_flag_on("OBELISK_SOFTMAX_REAL_PROJECT");
    return v;
}
inline bool imag_diag_enabled() {
    static const bool v = env_flag_on("OBELISK_SOFTMAX_IMAG_DIAG");
    return v;
}
inline void diag_imag(CkksContext& ctx, const PhantomCiphertext& ct, const char* tag) {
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
// 2·Re in place (caller absorbs the ×2).
inline void real_project_double(CkksContext& ctx, Bts& bts, PhantomCiphertext& ct,
                                double canonical_scale) {
    obelisk::primitives::real_project_double_inplace(ctx, ct, bts.galois_keys());
    ct.set_scale(canonical_scale);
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
            const bool project = real_project_enabled();
            // Projection folds ×½ into res's existing pre-boot scale and into y's
            // discarded level, so the post-boot 2·Re restores both at no level cost.
            auto scale_pt = encode_scalar(ctx, project ? 0.5 * kBtsScale : kBtsScale,
                                          res.chain_index(), canonical_scale);
            multiply_plain_inplace(pctx, res, scale_pt);
            rescale_to_next_inplace(pctx, res);
            res.set_scale(canonical_scale);
            bool y_halved = false;
            if (project && y.coeff_modulus_size() >= 2) {
                auto half_pt = encode_scalar(ctx, 0.5, y.chain_index(), canonical_scale);
                multiply_plain_inplace(pctx, y, half_pt);
                rescale_to_next_inplace(pctx, y);
                y.set_scale(canonical_scale);
                y_halved = true;
            }

            modswitch_to_lowest(pctx, y);
            modswitch_to_lowest(pctx, res);
            y.set_scale(canonical_scale);
            res.set_scale(canonical_scale);
            y   = bts_engine->apply(y);
            res = bts_engine->apply(res);
            y.set_scale(canonical_scale);
            res.set_scale(canonical_scale);
            if (imag_diag_enabled()) {
                diag_imag(ctx, y, "gs-mid y post-BTS");
                diag_imag(ctx, res, "gs-mid res post-BTS");
            }
            if (project) {
                if (!y_halved) {
                    auto half_pt = encode_scalar(ctx, 0.5, y.chain_index(), canonical_scale);
                    multiply_plain_inplace(pctx, y, half_pt);
                    rescale_to_next_inplace(pctx, y);
                    y.set_scale(canonical_scale);
                }
                real_project_double(ctx, *bts_engine, y, canonical_scale);
                real_project_double(ctx, *bts_engine, res, canonical_scale);
            }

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
// OBELISK sm2 exp poly — DEG-11 (Option A, level-fixed sm2). Refit via
// reference/pytorch_refs/obelisk/fit_sm2_deg11.py ("d11_narrow": Chebyshev LSQ
// on shifted∈[-0.5,0.5], low-to-high). Validated: plaintext synthetic
// worst cos(d11,d15)=0.9998; real 4-task GLUE (sst2/qnli/rte/mrpc n=500) Δ=0.00pp
// vs deg-15 — accuracy-neutral. deg-11 costs 1 fewer HE level (exp_poly 13→9).
//
// EXP SCALE-UP (masked-sm2 floor fix). Softmax is scale-invariant:
// softmax_i = (c·exp_u_i)/(c·Σ) = exp_u_i/Σ for any c>0. With the padding mask on,
// a real row's masked Σ = Σ_realkeys exp_u is tiny (measured over the layer-2 sst2
// fixture: min 2.8e-8, median 3.5e-7, max 3.1e-5) — 99.99% of real rows fall BELOW
// he_inv's inv_epsilon floor (2^-15≈3.0e-5), so the first he_inv clamps and rows
// under-normalize (real-row cosine stuck 0.57-0.68). We scale exp_u UP by c so the
// masked Σ lands inside he_inv's safe window (epsilon, ceiling]. The scale-up is
// FOLDED INTO THE PADDING MASK (apply_mask_inplace, exp_scale=c) so it rides the
// mask's existing rescale → ZERO extra level. The c cancels in update_inv_D
// (partial_i = (k·2·c·exp_u·inv_D)², inv_D≈1/(c·Σ) ⇒ c·exp_u·inv_D = exp_u/Σ), so
// ONLY the first he_inv benefits; everything downstream is unchanged. The chosen c
// (sm2_exp_c() below, default 2048) is bounded by he_inv's UPPER limit: measured in
// HE, when a head's max scaled Σ exceeds ~0.1 (i.e. c≳4096 here), he_inv overshoots
// to NEGATIVE 1/σ on those slots and the downstream goldschmidt diverges. So c=2048
// puts the max masked Σ (3.1e-5)→0.063, below the safe ceiling. Coeffs kept RAW;
// revert the whole scale-up via OBELISK_SM2_EXP_C=1.
//
// ROW-RENORM FIX. The scale-up fixes the FIRST inverse; the 2-pass
// goldschmidt-on-sum new_inv still leaves the masked rows under/over-normalized
// (real-row cosine 0.89, |Σ−1| mean ~0.5). FIXED by a robust FUSED post-final
// row-renorm (renormalize_fused_with_new_inv): out_i / row_sum = partial_i/Σpartial
// cancels new_inv, so we invert Σpartial robustly. Conditioning = new_inv·Σpartial
// (∈[~0,~7], the well-behaved range new_inv produces) → basin-divide D=4 + positive
// floor eps=0.002 (bounds padding Σpartial≈0) + 8-iter Goldschmidt with a mid-BTS
// (refreshes CKKS noise so the low rows converge without a whole head diverging) →
// inv. combined = new_inv·inv = 1/Σpartial, applied to RAW partials in ONE output
// multiply (a single partial BTS refreshes new_inv first), so the masked output
// spends only this one final level. From L=14 input that lands at L=3 (the contract);
// from L=13 it would be L=2 (see LEVEL CONTRACT note above — the mask's 1 level cannot
// be reclaimed in-block on this phantom). RESULT (sst2 layer-2, --softmax-l2-check,
// L=14 in): output L=3, cosine(real)=1.00, real-row
// |Σ−1| mean 0.014, p99 0.072, 99.97% of real rows ≤0.10. RESIDUAL: ~15 extreme
// peaked rows ([CLS]/long-seq, row_sigma near the basin edge) over/under-shoot to
// ~1-1.8 → fail the strict max≤0.10 gate; eliminating them needs a per-row-adaptive
// refinement (the only band Goldschmidt's single (0,2) basin can't span when the
// row-sum range is [0.02, 7]).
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

// c — exp_u scale-up factor folded into the mask. Tunable via OBELISK_SM2_EXP_C.
//
// REAL-DATA BOUND. The fixture-tuned c=2048 OVERFLOWS the
// [CLS]/sink-attention heads (0,9) on the REAL captured layer-2 QK^T: those rows
// are far more peaked than the fixture, so c·exp_u on the dominant key is enormous
// and the final-pass summation = Σ_seq (k·2·c·exp_u·inv_D)² reaches ~3e4 (with
// CKKS-noise slots ~−883). goldschmidt_inverse converges only for x∈(0,2), so on
// those rows new_inv → ±1e44 → row_sigma → ±1e45 → the fused renorm's own
// Goldschmidt diverges → output ±1e31 (cosine ~0). No cheap HE op can clamp the
// 3e4 dynamic range back into basin (he_inv needs N≥14 iters it has no levels for;
// a polynomial cannot saturate; a true min/compare costs ~13 levels). The robust
// lever is to bound the SOURCE: lower c so every head's summation stays in
// Goldschmidt's basin. Measured frontier on the real fixture: c≤768 is finite &
// bounded (prob_range [~0,1], rows sum to ~1, |Σ−1|max≈0.05); c≥896 blows up. We
// pick 512 for margin. Lowering c does NOT cost bulk accuracy: cosine(real, excl
// sink heads) is a flat 0.52 for c∈[256,1536] — the bulk-shape error is an
// independent algorithm ceiling (1-pass goldschmidt-on-sum on real layer-2), NOT a
// scale-up effect. The 2 sink heads end up bounded-but-imperfect (cos ~0.04),
// task-tolerable per the ±80%-CLS perturbation check (≤1.8pp). Restore the old
// fixture value with OBELISK_SM2_EXP_C=2048 (blows up on real data — A/B only).
double sm2_exp_c() {
    if (const char* e = std::getenv("OBELISK_SM2_EXP_C")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return 256.0;  // lowered 512→256: QNLI L2 Σmax 0.109→0.055 <
                   // he_inv ceiling, fixing cross-task divergence; SST-2 L2 (passes
                   // at 512) stays in-window at 256. (2048 overflows sink heads 0/9)
}

// ─── Per-head SINK exp_c override (cross-task SINK-head divergence fix) ──────
// The [CLS]/sink-attention heads (e.g. RTE L2 heads 0,9) have HE-ACCUMULATED-error
// inflated σ: their PLAINTEXT σ is fine (~5.7e-5) but the HE σ carried into the
// first he_inv is so large that he_inv OVERSHOOTS to a NON-FINITE value (±5.9e100),
// poisoning the whole cascade. The bulk heads invert fine at the global c (256).
//
// KEY INSIGHT (the enabler): the softmax output is the RATIO
//   out_i = (exp_u_i·inv_D)² / Σ_j (exp_u_j·inv_D)²,
// so inv_D (= the first he_inv result, =1/σ) CANCELS. inv_D therefore only needs to
// be FINITE and per-row-constant, NOT accurate. The divergence is harmful ONLY
// because it is non-finite (1e100). Giving the sink heads a LOW exp_c drops their
// (HE-inflated) scaled σ = c·σ_raw below he_inv's ceiling (~0.1) → he_inv stays
// FINITE → the renorm cancellation makes the output correct.
//
// exp_c is folded into the existing padding-mask multiply (apply_mask_inplace,
// exp_scale=c), which can carry a FRACTIONAL value <1 for free — so this is
// LEVEL-FREE (it rides the mask's one existing rescale; NO extra BTS/rescale).
//
// Env (default OFF → byte-identical):
//   OBELISK_SM2_SINK_HEADS=0,9       comma list of sink head ids on layer 2
//   OBELISK_SM2_SINK_EXP_C=0.001     scalar exp_c applied to ALL listed heads, OR
//                                    a comma list PARALLEL to SINK_HEADS for a
//                                    PER-HEAD value (e.g. 0.0016,0.0004). Sink heads
//                                    differ in σ dynamic range, so a per-head c lands
//                                    each head's max masked Σ at ~0.7·ceiling without
//                                    pushing its min σ below the he_inv floor (a too-low
//                                    c makes the tiniest σ slot overshoot NEGATIVE in the
//                                    first he_inv → the fused-renorm Goldschmidt then
//                                    diverges; measured: head 9 @c=0.001).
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

// LEVER 2 (sm2 L_out=3): a larger inv_epsilon makes he_inv start its convergence
// (en=epsilon) higher → fewer NR iters → he_inv exits 1 level higher (@8 vs @7).
// Combined with deg-11 (exp_u@8, lever 1) that keeps `partial` 1 level higher, so
// final_mul reaches L=3 instead of 2. sm1 uses 2^-15 and exits @8. Env override
// OBELISK_SM2_INV_EPS_LOG2=<n> sets inv_epsilon = 2^-n (default 18) to sweep.
// CAVEAT: a larger floor may clip very small σ on the wide sm2 domain — accuracy
// must be re-validated (the 2^-18 default was chosen for that reason).
double sm2_inv_epsilon() {
    if (const char* e = std::getenv("OBELISK_SM2_INV_EPS_LOG2")) {
        const long n = std::atol(e);
        if (n > 0) return std::ldexp(1.0, -static_cast<int>(n));
    }
    return kSm2InvEpsilonDefault;
}

// LEVER 3 (sm2 in-block level reclaim, ADOPTED; verified on REAL data):
// sm2 runs ONE update_inv_D pass (n_update_loop=0 → n_update_total=1), the SAME
// structure as sm1. Previously sm2 ran TWO passes (n_update_loop=1) for extra
// "sharpening" (sm ← sm²/Σsm²), but the 2nd pass costs the level that forced masked
// sm2 to L=2 from L=13 input (requiring a +1 upstream L=14 feed). Dropping the 2nd
// pass RECLAIMS that level: masked sm2 now outputs L=3 from L=13 input (no upstream
// bump, partial-BTS only). The 1-pass softmax is mathematically ∝exp_u², a slightly
// softer distribution than the 2-pass ∝exp_u⁴.
//
// REAL-DATA ACCURACY (--sm2-realdata-check on the captured layer-2
// QK^T, after the harness anti-diag-reference fix — see softmax_check.cu step 5):
//   • 1-pass (default): cosine(real)=0.92, sink heads 0/9=1.00, L_out=3, NO extra
//     BTS, ~39 s/12-heads. (Matches the plaintext 1-pass ceiling ~0.91.)
//   • 2-pass (OBELISK_SM2_NUPDATE=1): cosine(real)=1.00, all heads 1.00, but L_out=2
//     from L=13 input (the 2nd-pass square costs the level).
//   • 2-pass + OBELISK_SM2_PARTIAL_BTS=1: cosine(real)=1.00 AND L_out=3 — the head's
//     128 partial ct are partial-BTS-refreshed before the final multiply (head-level
//     partial BTS, never the full 768-ct tensor). This works but costs ~128 boots/
//     head (~10–15× the 1-pass softmax latency), so it is OFF by default.
// The earlier "inv_D not per-row-constant (CV 0.49)" diagnosis was a TRANSPOSED-axis
// artifact of the localizer/harness reference, not a block bug: in the correct
// anti-diag convention inv_D is per-row-constant (CV=0.0000) and the block already
// produces the exact 1-pass softmax. So the operating point is a LEVEL/LATENCY
// tradeoff, not an accuracy bug: 1-pass (L=3, fast, 0.92) is the default; 2-pass
// reaches 1.00 either at L=2 (cheap) or at L=3 via the expensive partial-BTS reclaim
// or a +1 upstream L=14 feed.
// OBELISK_SM2_NUPDATE=<n_loop> (1 → 2-pass) and OBELISK_SM2_PARTIAL_BTS kept for A/B.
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
        kSm2ExpCoeffs, kSm2ExpNumCoeffs, kSm2Mid, kSm2Scale, sm2_inv_epsilon(),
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

// ─── SM2_STAGE_LOCALIZE diag (env OBELISK_SM2_STAGE_LOCALIZE=1) ────────────
// Per-stage SHAPE localization for the sink heads (0,9). Dumps the DECRYPTED
// full-slot values of an intermediate (one ct per key offset i) to a .npy of
// shape [seq_len, sparse_slots] so a python script can compare its per-row
// shape (cosine, per real (b,sq) row) against the exact plaintext of that same
// stage computed from the decrypted real QK^T. Localization only — no fix.
// Output dir: reference/data/<task>/sm2_localize/ (task via OBELISK_SM2_REALDATA_TASK).
bool sm2_stage_localize_enabled() {
    static const bool en =
        (std::getenv("OBELISK_SM2_STAGE_LOCALIZE") != nullptr);
    return en;
}
std::string sm2_localize_dir() {
    std::string task = "sst2";
    if (const char* e = std::getenv("OBELISK_SM2_REALDATA_TASK")) task = e;
    return "reference/data/" + task + "/sm2_localize";
}
// Dump a vector of ciphertexts (one per key offset i) as [seq_len, sparse_slots].
// `meta_scalar` (e.g. he_inv delta) is written alongside as a 1-element .npy so
// the python side can interpret raw inv_D values (delta cancels in ratio/shape
// but is recorded for completeness).
void sm2_dump_stage(CkksContext& ctx, std::size_t head_id, const char* stage,
                    const std::vector<PhantomCiphertext>& cts,
                    double meta_scalar = 1.0) {
    if (!sm2_stage_localize_enabled()) return;
    if (head_id != 0 && head_id != 9) return;
    const std::size_t n = cts.size();
    if (n == 0) return;
    const std::size_t slots = ctx.params().sparse_slots;
    std::vector<double> flat(n * slots, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        PhantomPlaintext pt;
        ctx.secret_key().decrypt(ctx.context(), cts[i], pt);
        std::vector<double> sl;
        ctx.encoder().decode(ctx.context(), pt, sl);
        for (std::size_t s = 0; s < slots && s < sl.size(); ++s) {
            flat[i * slots + s] = sl[s];
        }
    }
    const std::string dir = sm2_localize_dir();
    std::ostringstream name;
    name << dir << "/h" << std::setw(2) << std::setfill('0') << head_id
         << "_" << stage << ".npy";
    obelisk::io::save_npy_f64(name.str(), flat, {n, slots});
    std::ostringstream mname;
    mname << dir << "/h" << std::setw(2) << std::setfill('0') << head_id
          << "_" << stage << "_meta.npy";
    obelisk::io::save_npy_f64(mname.str(), {meta_scalar}, {1});
    std::cout << "  [sm2-localize] dumped head " << head_id << " stage '" << stage
              << "' [" << n << "," << slots << "] L="
              << cts[0].coeff_modulus_size()
              << " meta=" << std::scientific << meta_scalar << std::defaultfloat
              << " -> " << name.str() << "\n";
}
// Single-ct overload (inv_D is one replicated-across-keys ct).
void sm2_dump_stage1(CkksContext& ctx, std::size_t head_id, const char* stage,
                     const PhantomCiphertext& ct, double meta_scalar = 1.0) {
    std::vector<PhantomCiphertext> one;
    one.push_back(ct);
    sm2_dump_stage(ctx, head_id, stage, one, meta_scalar);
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
// See softmax_l13.cu for the rationale + slot layout. The BASE mask is
// key-position layout mask_base[sk·B+b]; for query-offset ct `i` the applied
// mask is rotated applied[sq·B+b] = mask_base[((sq+i)%S)·B+b] (built host-side,
// free), encoded at SCALE 1 and multiplied IN PLACE with NO rescale → 0 levels,
// 0 BTS.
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

// MASK SCALE / LEVEL NOTE (measured, OBELISK_MASK_ENC_DIAG):
//   In this phantom fork the encoder ROUNDS plaintext polynomial coeffs to
//   integers (decompose_array), so a per-slot 0/1 mask encoded at scale 1
//   decodes to ALL ZEROS (and scale 32 → a constant 0.19 — only the DC term
//   survives). A faithful per-slot mask needs scale ≳ 2^20. But exp_u sits at
//   scale Δ=2^46 in a ~2^46–51 prime, so a 2^20-scale mask product (2^66) would
//   overflow the prime unless rescaled. The textbook "scale-1 ⇒ no rescale ⇒
//   level-free" identity therefore does NOT hold here: faithful masking costs
//   exactly ONE rescale (1 level). We encode the mask at canonical_scale and
//   rescale — the cost is reclaimed by turning OFF the now-unnecessary post-final
//   row-renorm (masking fixes the spread-row normalization the renorm existed
//   to patch), keeping the 13→3 output contract. NO BTS is added either way.
// `exp_scale` (= c, the softmax-invariant exp_u scale-up) is FOLDED into the mask
// values here: the plaintext multiply becomes exp_u·(c·mask) instead of exp_u·mask,
// so exp_u is scaled by c riding the EXISTING mask rescale → ZERO extra level (this
// is the level-reclaim fusion). Padding slots stay exactly 0 (c·0=0). Equivalent to
// scaling the exp poly by √c but doesn't touch the coeffs and stays runtime-tunable.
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
                bn = bts.apply(bn);
                bn.set_scale(canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                bn_delta *= kPostBtsScale;

                PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, bn.chain_index(),
                                                        bn.scale());
                PhantomCiphertext one_ct;
                ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
                an = std::move(one_ct);
                an_delta = 1.0;
            } else {
                common::modswitch_to_lowest(pctx, an);
                an = bts.apply(an);
                an.set_scale(canonical_scale);
                common::modswitch_to_lowest(pctx, bn);
                bn = bts.apply(bn);
                bn.set_scale(canonical_scale);
                double post = kPostBtsScale;
                if (common::imag_diag_enabled()) {
                    common::diag_imag(ctx, an, "he_inv an post-BTS");
                    common::diag_imag(ctx, bn, "he_inv bn post-BTS");
                }
                if (common::real_project_enabled()) {
                    common::real_project_double(ctx, bts, an, canonical_scale);
                    common::real_project_double(ctx, bts, bn, canonical_scale);
                    post *= 0.5;   // absorbs the 2·Re
                }
                an = mult_const(ctx, an, post, canonical_scale);
                bn = mult_const(ctx, bn, post, canonical_scale);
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
        an = ct_ct_mult(pctx, relin, std::move(an), std::move(bn_temp_for_an),
                        canonical_scale);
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

    if (std::getenv("OBELISK_SM2_RENORM_DIAG")) {
        PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), row_sigma, pt);
        std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
        std::sort(sl.begin(), sl.end());
        const std::size_t n = sl.size();
        auto pct = [&](double p){ return sl[std::min(n - 1, static_cast<std::size_t>(p * n))]; };
        std::size_t n_neg = 0, n_lt_p1 = 0, n_gt2 = 0;
        for (double v : sl) { if (v < 0) ++n_neg; if (v < 0.1) ++n_lt_p1; if (v > 2.0) ++n_gt2; }
        std::cout << "    [renorm-diag] row_sigma over " << n << " slots: min=" << sl.front()
                  << " p1=" << pct(0.01) << " p10=" << pct(0.10) << " p50=" << pct(0.50)
                  << " p90=" << pct(0.90) << " p99=" << pct(0.99) << " max=" << sl.back()
                  << "  n_neg=" << n_neg << " n<0.1=" << n_lt_p1 << " n>2=" << n_gt2 << "\n";
    }

    // ─── Robust post-final row-renorm (sm2 masked) ──────────────
    // out_i ← out_i / row_sigma so every REAL query row sums to 1; PADDING query
    // rows (row_sigma ≈ 0) must stay BOUNDED (they are discarded downstream).
    //
    // The inverse is a raw Goldschmidt 1/x = Π(1 + (1−x)^(2^k)), which converges
    // ONLY for x ∈ (0,2) (|1−x|<1) and DIVERGES for x ≤ 0 or x ≥ 2. The masked
    // sm2 output row sums entering here span (measured, sst2 layer-2 fixture):
    //   • peaked real rows (heads 0/9, the [CLS]/sink rows): row_sigma up to ~5.3
    //     (~500 slots > 2)  → OUT of the (0,2) basin → would diverge,
    //   • most real rows:   row_sigma ∈ [~0.4, ~1.1]        → 1/x ∈ [~0.9, 2.5] ✓,
    //   • spread real rows + padding: row_sigma ∈ [~0.0, 0.4] (thousands of slots).
    // A SINGLE Goldschmidt cannot span [0, 5.3]; we condition it with two free
    // (folded) transforms so EVERY slot lands in (0,2) and stays bounded:
    //
    //   1. BASIN DIVIDE by D (renorm_div, default 4): g = row_sigma / D maps the
    //      peaked max (5.3) → 1.3 < 2 (in basin). Folded into a single const-mult
    //      on row_sigma (1 level on the SUM ct only, not the outputs).
    //   2. POSITIVE FLOOR (renorm_eps, default 0.02): g += eps/D keeps the (now
    //      ~0, occasionally slightly-negative from CKKS noise) padding/tiny rows
    //      strictly POSITIVE so Goldschmidt never sees x ≤ 0. eps is small in TRUE
    //      row_sigma units so real rows (≥0.4) are essentially unbiased
    //      (0.4/(0.4+0.02)=0.95 worst case; real peaked rows ~unbiased).
    //
    // After Goldschmidt(g) = D/(row_sigma+eps), we compensate the basin with one
    // const-mult ×(1/D) on the INVERSE (not per-output) → inv = 1/(row_sigma+eps),
    // then one ct·ct multiply per output. The iter count is CAPPED (renorm_gs_iters)
    // so tiny/padding rows get a BOUNDED under-estimate of 1/x rather than the
    // many-iter blow-up that poisoned the old additive-only path (max_prob 8e3).
    // This is the FLOOR the spec asks for, realized as basin-divide + positive
    // additive guard: real rows (≥FLOOR≈eps·…) renorm to 1; padding stays finite.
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

    if (std::getenv("OBELISK_SM2_RENORM_DIAG")) {
        PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), inv_sigma, pt);
        std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
        double mn = sl[0], mx = sl[0]; std::size_t n_neg = 0, n_big = 0;
        for (double v : sl) { mn = std::min(mn, v); mx = std::max(mx, v);
            if (v < 0) ++n_neg; if (v > 50.0) ++n_big; }
        std::cout << "    [renorm-diag] inv_sigma=1/(row_sigma+eps) range=[" << mn
                  << ", " << mx << "]  n_neg=" << n_neg << " n>50=" << n_big
                  << "  (D=" << renorm_div << " eps=" << renorm_eps
                  << " gs_iters=" << gs_iters << ")\n";
    }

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
                                    double canonical_scale,
                                    bool diag) {
    const auto& pctx = ctx.context();
    if (partial.empty()) return;
    if (std::getenv("OBELISK_SM2_FUSED_DIAG_ALL")) diag = true;

    // Defaults tuned on the sst2 layer-2 fixture: D=4 is the only
    // basin that keeps the most-peaked rows (row_sigma up to ~7) under 2 without
    // over-shrinking the low rows (D≥5 destabilizes the small-row_sigma slots),
    // and a SMALL eps (0.002) bounds the near-zero rows without biasing the legit
    // low-but-real rows. With these, 99.97% of real rows normalize to mean
    // |Σ−1|≈0.011 (p99≈0.06); a handful of extreme peaked rows sit near the basin
    // edge (residual ceiling).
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
    if (diag) {
        PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), sum_p, pt);
        std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
        std::sort(sl.begin(), sl.end());
        const std::size_t n = sl.size();
        auto pct = [&](double p){ return sl[std::min(n-1, static_cast<std::size_t>(p*n))]; };
        std::cout << "    [fused-diag] Σpartial(raw): min=" << sl.front()
                  << " p10=" << pct(0.10) << " p50=" << pct(0.50) << " p90=" << pct(0.90)
                  << " p99=" << pct(0.99) << " max=" << sl.back()
                  << " new_inv.L=" << new_inv.coeff_modulus_size() << "\n";
    }
    PhantomCiphertext row_sigma = ct_ct_mult(pctx, relin, new_inv, std::move(sum_p),
                                             canonical_scale);

    if (diag) {
        PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), row_sigma, pt);
        std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
        std::sort(sl.begin(), sl.end());
        const std::size_t n = sl.size();
        auto pct = [&](double p){ return sl[std::min(n-1, static_cast<std::size_t>(p*n))]; };
        std::size_t n_neg = 0, n_gt2 = 0;
        for (double v : sl) { if (v < 0) ++n_neg; if (v > 2.0) ++n_gt2; }
        std::cout << "    [fused-diag] row_sigma=new_inv·Σpartial: min=" << sl.front()
                  << " p10=" << pct(0.10) << " p50=" << pct(0.50) << " p90=" << pct(0.90)
                  << " max=" << sl.back() << " n_neg=" << n_neg << " n>2=" << n_gt2 << "\n";
    }

    // 2. BTS + robust floored inverse: inv_sigma = 1/(row_sigma + eps).
    if (common::imag_diag_enabled()) common::diag_imag(ctx, row_sigma, "renorm-in pre-BTS");
    common::modswitch_to_lowest(pctx, row_sigma);
    row_sigma = bts.apply(row_sigma);
    row_sigma.set_scale(canonical_scale);
    if (common::imag_diag_enabled()) common::diag_imag(ctx, row_sigma, "renorm-in post-BTS");
    // Real projection: 2·Re, then eps and ÷D act on the doubled value (2·eps, ÷2D),
    // which gives the same (row_sigma + eps)/D with no extra level.
    const double rp = common::real_project_enabled() ? 2.0 : 1.0;
    if (common::real_project_enabled()) {
        common::real_project_double(ctx, bts, row_sigma, canonical_scale);
    }
    {
        PhantomPlaintext eps_pt = encode_scalar(ctx, rp * renorm_eps,
                                                row_sigma.chain_index(),
                                                row_sigma.scale());
        add_plain_inplace(pctx, row_sigma, eps_pt);
        row_sigma.set_scale(canonical_scale);
    }
    row_sigma = mult_const(ctx, row_sigma, 1.0 / (rp * renorm_div), canonical_scale);

    const std::size_t L_bts = row_sigma.coeff_modulus_size();
    // After the BTS row_sigma sits at L≈15, so afford the ~9 Goldschmidt iters the
    // small-row_sigma rows need to converge (1/x for x≈0.02 wants ~8-9 iters); the
    // basin-divide already keeps x in (0,2). Cap at 9 (more iters amplify CKKS noise
    // on near-zero slots → outliers). Override: OBELISK_SM2_RENORM_GS_ITERS.
    // 8 iters converge the low-but-real rows (row_sigma down to ~0.075 after new_inv
    // under-estimates ⇒ x≈0.02 after ÷D, wanting ~8 iters). A mid-iteration BTS
    // (gs_bts_at=5) REFRESHES the accumulated CKKS noise — WITHOUT it, 8-9 iters
    // intermittently tips a whole head's near-zero slots past the |1−x|<1 boundary
    // and the head diverges (non-deterministic). With it, the run is stable across
    // repeats. Override: OBELISK_SM2_RENORM_GS_ITERS / OBELISK_SM2_RENORM_GS_BTS_AT.
    int gs_iters = 8;
    (void)L_bts;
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
        PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, row_sigma.chain_index(),
                                                row_sigma.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, row_sigma);
        InvResult ir = he_inv(ctx, bts, relin, std::move(one_ct), std::move(row_sigma),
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
    // multiply (→ L=2). new_inv ≈ 1/Σpartial reaches ~50 on near-empty rows (well
    // above BTS boundary_K=25), so scale DOWN by kBtsDown before the BTS and back
    // UP after (×const, 1 level — new_inv is heading to a high level anyway).
    constexpr double kNewInvBtsDown = 1.0 / 16.0;
    new_inv = mult_const(ctx, new_inv, kNewInvBtsDown, canonical_scale);
    common::modswitch_to_lowest(pctx, new_inv);
    new_inv = bts.apply(new_inv);
    new_inv.set_scale(canonical_scale);
    if (common::imag_diag_enabled()) common::diag_imag(ctx, new_inv, "new_inv post-BTS");
    double new_inv_up = 1.0 / kNewInvBtsDown;
    if (common::real_project_enabled()) {
        common::real_project_double(ctx, bts, new_inv, canonical_scale);
        new_inv_up *= 0.5;   // absorbs the 2·Re
    }
    new_inv = mult_const(ctx, new_inv, new_inv_up, canonical_scale);
    PhantomCiphertext combined = ct_ct_mult(pctx, relin, std::move(new_inv),
                                            std::move(inv_sigma), canonical_scale);

    if (diag) {
        PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), combined, pt);
        std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
        double mn = sl[0], mx = sl[0]; std::size_t n_neg = 0;
        for (double v : sl) { mn = std::min(mn, v); mx = std::max(mx, v); if (v < 0) ++n_neg; }
        std::cout << "    [fused-diag] combined=1/Σpartial range=[" << mn << ", " << mx
                  << "] n_neg=" << n_neg << " (D=" << renorm_div << " eps=" << renorm_eps
                  << " gs_iters=" << gs_iters << ")  L: row_sigma_bts=" << L_bts
                  << " inv_sigma=" << inv_sigma.coeff_modulus_size()
                  << " combined=" << combined.coeff_modulus_size()
                  << " partial=" << partial[0].coeff_modulus_size() << "\n";
    }

    // 4. partial[i] ← partial[i] · combined  (single output multiply → L−1).
    // combined comes from the BTS-headroom inverse, so it is at a higher level than
    // the partials (L_pre_final); drop it to each partial's level then multiply.
    //
    // 2-PASS LEVEL RECLAIM (OBELISK_SM2_PARTIAL_BTS). The output level
    // is bounded by the partials' level (the lower multiplicand) minus this one
    // rescale. In 2-pass mode the 2nd update_inv_D square lowers the partials by an
    // extra level so they enter here at L=3 → output L=2 (1-pass enters at L=4 →
    // L=3). To restore L=3 for 2-pass we partial-BTS the head's partial cts (these
    // are the seq_len=128 ct of ONE head — a head-level partial BTS, NEVER the full
    // 768-ct tensor) to refresh them to BTS-headroom L, then the final multiply
    // lands at L=3+ and drains to 3. Gated (off by default): the 1-pass default
    // already lands at L=3 with no BTS. Only the 2-pass path enables it.
    if (std::getenv("OBELISK_SM2_PARTIAL_BTS")) {
        constexpr double kPartialBtsDown = 1.0 / 16.0;  // peaked partials reach ~1;
        // they are well below boundary_K but the BTS noise window prefers small,
        // and the THOR int-scalar (k_final) already inflated them, so scale down
        // before BTS and restore after (the restore rides a level we are about to
        // regain).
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

// BERT layer-0 fixture: heads 3 and 10 have high row-max logits.
bool head_needs_row_renorm(std::size_t layer_id, std::size_t head_index) {
    (void)head_index;
    (void)layer_id;
    // Recalibrated: Goldschmidt-on-sum path leaves all heads with ~30%
    // uniform row-sum bias. Universal post-final row renorm corrects all
    // heads, not just bert_base/layer0's h3/h10.
    //
    // applied to ALL layers (was layer_id==0), mirroring sm1
    // (softmax_l13.cu). The BTS-scaling fix (sum_scale, above) makes spread-out
    // layer-2+ rows numerically stable, but they then sum to ~0.44 not 1.0 —
    // the SAME uniform row-sum bias, previously masked for layers>0 because sm2
    // (the layer-2 path) was never exercised in HE. Disable with
    // OBELISK_SOFTMAX_NO_ROW_RENORM=1.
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
                          bool masked = false) {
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
    //
    // BTS-scaling fix (mirrors softmax_l13.cu sm1). THOR's fixed
    // ×2^6=64 OVERFLOWS for PEAKED attention rows under OBELISK's boundary_K=25:
    // summation = Σ_seq (2·sm_i)² ∈ (4/seq, 4], so a peaked row gives ≈4 and
    // ×64 → 256 ≫ 25 → CKKS minimax mod-reduction diverges, poisoning the whole
    // ct (~1e8). Replace the fixed ×64 with a tunable sum_scale (default 2:
    // peaked 4·2=8 = 0.32·K, safe; spread 0.017·2=0.034 still above BTS noise
    // floor) and a matching ×(1/sum_scale) restore (level cost identical to the
    // old ÷64). This function is the single update_inv_D used by BOTH sm2 passes
    // (n_update_loop=1 → 2 calls), so wrapping here covers both passes.
    // Tunable: OBELISK_SM2_SUMSCALE (falls back to OBELISK_SOFTMAX_SUMSCALE).
    long sum_scale = 2;
    if (const char* v = std::getenv("OBELISK_SM2_SUMSCALE")) {
        long s = std::atol(v);
        if (s >= 1) sum_scale = s;
    } else if (const char* v2 = std::getenv("OBELISK_SOFTMAX_SUMSCALE")) {
        long s = std::atol(v2);
        if (s >= 1) sum_scale = s;
    }
    // Goldschmidt basin fix (sm2-specific). After the BTS we feed
    // `summation` to goldschmidt_inverse, which computes 1/x = Π(1+(1−x)^(2^i))
    // and converges ONLY for x ∈ (0,2) (|1−x|<1). summation = Σ_seq (k·2·sm)²;
    // after the k-normalization its peaked value approaches the per-row max.
    // sm1's single update_inv_D keeps it < ~0.8 (in basin), but sm2 runs TWO
    // passes and the 2nd squares sm again (rows get MORE peaked) → measured
    // pass-1 summation reaches ~2.9–3.6 ≫ 2 on the layer-2 fixture, so
    // Goldschmidt DIVERGES (new_inv ~ −1e20, final out ~1e17). Fix: divide
    // summation by gs_basin so the input lands in (0,1]; the divide is folded
    // into the EXISTING post-BTS restore (÷sum_scale → ÷(sum_scale·gs_basin)),
    // so it costs ZERO extra levels. goldschmidt then returns gs_basin/S; the
    // ×(1/gs_basin) compensation on new_inv (below) restores 1/S.
    // Tunable via OBELISK_SM2_GS_BASIN (divisor, default 4; keep max(S)/d < 2).
    //
    // PER-PASS: the two sm2 update_inv_D passes have very different
    // summation statistics (measured on the layer-2 fixture):
    //   pass 0 (non-final): max≈0.80 (already in basin), neg≈−0.001 (noise-level)
    //   pass 1 (final):     max≈2.92 (out of basin), neg≈−1.33 (empty-row garbage)
    // A floor/basin tuned for the peaked final pass (0.5) would DROWN pass-0's
    // real signal (0.20 ≪ 0.5) → destroys pass-0 normalization → pass-1 pattern
    // garbage (cosine 0.6). So apply the basin-divide + large floor ONLY on the
    // FINAL pass; the non-final pass keeps basin=1 and a tiny floor.
    // gs_basin / gs_eps conditioning is ONLY meaningful for the raw-goldschmidt
    // inverse (it needs its input in (0,2) and strictly positive). he_inv tracks
    // its own delta and converges over the full dynamic range, so for that path
    // we feed the CLEAN summation S (BTS restores only sum_scale) — applying the
    // basin divide / eps floor there would inject the additive scale error that
    // produced the "rows sum ~1/4" symptom (gs_eps/gs_basin in true units).
    // MASKED: the masked summation is smaller (sums over ~real-len keys), so the
    // basin divide must shrink (4→2) or the spread rows get divided into the
    // floor; basin=2 keeps the peaked masked rows (≈4) inside Goldschmidt's (0,2)
    // basin while not over-dividing the spread rows. Measured: basin=4 masked
    // diverges, basin=2 finite.
    //
    // NON-FINAL pass basin (exp-scale-up fix). Before the exp scale-up
    // the first he_inv CLAMPED tiny masked σ (inv/σ≈0.02), which kept the pass-0
    // summation = 4·ΣSM² SMALL (in-basin) even though the TRUE value is large for
    // peaked rows. With the scale-up the first inverse is now CORRECT (inv/σ≈1.0),
    // so the pass-0 summation reaches its true magnitude: measured plaintext max
    // 3.85 (heads 0/9 have peaked rows) → > Goldschmidt's (0,2) basin → diverges.
    // So the masked non-final pass now ALSO needs a basin divide. basin0=6 → 3.85/6
    // =0.64 (in basin) is the measured sweet spot (real-row cosine 0.74→0.89, no
    // blow-up). The ×(1/basin) compensation below restores 1/S either way.
    // CAVEAT: with basin0=6 the SPREAD real rows (pass-0 summation ≈0.115) divide to
    // ≈0.019 — BELOW the post-BTS CKKS noise (~±0.14 measured) — so they cannot be
    // recovered cleanly. This spread/peaked-vs-noise span is the hard ~0.89 ceiling
    // for the goldschmidt-on-sum refinement (a smaller basin recovers spread rows
    // but lets peaked rows escape the (0,2) basin). Tunable: OBELISK_SM2_GS_BASIN0
    // (non-final masked), OBELISK_SM2_GS_BASIN (final).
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

    // Positive-floor fix (sm2) — GOLDSCHMIDT PATH ONLY. Empty / padded
    // / near-zero-attention rows have true summation ≈ 0; after the huge pass-0
    // k-mult (≈8333) and the inverse chain, CKKS noise on those rows reaches ±0.33
    // (measured) — ~1000 of 32768 slots go NEGATIVE. goldschmidt_inverse(x) with
    // x<0 has |1−x|>1 and DIVERGES. A floor gs_eps (default 0.5) forces every slot
    // into (gs_eps, ~1] so Goldschmidt converges. NOTE this floor is exactly why
    // raw goldschmidt cannot normalise sm2's wide range (the floor dominates the
    // small-S spread rows), so it is suppressed on the he_inv path.
    if (use_goldschmidt_on_sum) {
        // MASKED (measured): with the padding-mask applied, the
        // empty/padding KEY slots in exp_u are exactly 0, so summation on those
        // slots is ~0 (CKKS noise only) and NO LONGER GOES NEGATIVE from
        // real-but-spread rows. The large 0.5 floor was forced by those negative
        // padding slots; once masked the SHRUNK floor (0.01) is REQUIRED — at the
        // old 0.5 the masked path DIVERGES (the floor swamps the now-tiny masked
        // summation, which sums over ~real-len keys only). At 0.01 the floor stops
        // dominating the small-S spread real rows so they normalize (real-row
        // cosine 0.5→0.68; max_prob→1, no blow-up) while still keeping the (now
        // ~0) padding rows positive for Goldschmidt. This is the spec's gs_eps
        // payoff. Tunable: OBELISK_SM2_GS_EPS (overrides either default).
        //
        // L=14-INPUT FLOOR (masked-sm2 L_out=3). The in-block mask-fuse
        // reclaim is BLOCKED in this phantom (logp == scale_bits = 46 ⇒ the fuse
        // requires a mask plaintext at scale q/Δ = 2^0, which the encoder rounds to
        // ZERO — measured: scale-1 mask decodes to all zeros, faithful masking needs
        // scale ≳ 2^20 → an unavoidable second rescale). The per-slot mask therefore
        // costs exactly ONE level no matter where in the multiplicative chain it is
        // applied, so the masked output is L=2 from L=13 input. To restore the L=3
        // contract the block is fed at L=14 (+1 upstream level; see report). At L=14
        // the final-pass summation has ~hundreds of slightly-NEGATIVE padding slots
        // (range min ≈ −0.04) that the old 1e-2 floor failed to lift → Goldschmidt
        // on x<0 (|1−x|>1) DIVERGED (max_prob ~4e31). A 0.1 floor lifts every slot
        // strictly positive; verified accuracy-neutral at BOTH L=13 and L=14
        // (cosine(real)=1.0, real-row max|Σ−1| unchanged/slightly better).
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

        // ─── REAL-DATA SUMMATION BOUND ──────────────────────────
        // On the REAL captured layer-2 QK^T the [CLS]/sink-attention heads (0,9)
        // have peaked rows whose summation = Σ_seq (k·2·c·exp_u·inv_D)² EXPLODES to
        // ~3e4 (some CKKS-noise slots ~−883). goldschmidt_inverse converges only for
        // x∈(0,2) → on those rows new_inv → ±1e44 → row_sigma=new_inv·Σpartial →
        // ±1e45 → the fused renorm's own Goldschmidt diverges → output ±1e31. The
        // clean fixture never exercises this (its sink summation maxes ~1.3).
        // A here-in-block clamp/cap was attempted and REJECTED: every robust bound
        // (he_inv of M+s, polynomial saturation, min/compare) needs a WIDE inverse
        // or a sign — and on this preset he_inv cannot invert the 3e4 range (it
        // needs N≥14 iters it has no levels for) and a sign costs ~13 levels. The
        // working lever is to bound the SOURCE: the exp scale-up c (sm2_exp_c) is
        // defaulted to 512 (≤768 keeps every head's summation in-basin; 2048
        // overflows the sink heads). See sm2_exp_c(). No extra
        // HE op is added here.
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
        // sm2 spread (non-peaked) rows give a small summation S≈0.017 (= Σprob²
        // for a near-uniform row); raw goldschmidt 1/x converges as (1−x)^(2^i) so
        // x≈0.017 needs ≈8 iters (the level-budgeted ~5 reaches only ~42% of 1/x,
        // leaving spread heads under-normalised). Extra iters need a mid-iteration
        // BTS to fit the level budget — but that BTS is NON-DETERMINISTICALLY
        // UNSTABLE here (intermittent blow-up on the borderline near-zero slots),
        // so it is OFF by default. Env OBELISK_SM2_UPD_GS_ITERS /
        // OBELISK_SM2_UPD_GS_BTS_AT expose it for experimentation only.
        int gs_bts_at = 0;
        if (const char* gi = std::getenv("OBELISK_SM2_UPD_GS_ITERS")) {
            gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
        }
        if (const char* gb = std::getenv("OBELISK_SM2_UPD_GS_BTS_AT")) {
            gs_bts_at = static_cast<int>(std::atol(gb));
        }
        if (std::getenv("OBELISK_SM2_GS_DIAG")) {
            PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            sk.decrypt(ctx.context(), summation, pt);
            std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
            double mn = sl[0], mx = sl[0];
            std::size_t n_neg = 0, n_gt2 = 0;
            for (double v : sl) {
                mn = std::min(mn, v); mx = std::max(mx, v);
                if (v < 0) ++n_neg;
                if (v > 2.0) ++n_gt2;
            }
            std::cout << "    [gs-diag] summation/gs_basin entering Goldschmidt: range=["
                      << std::scientific << mn << ", " << mx << "]  L=" << L_sum
                      << "  n_neg=" << n_neg << "  n_gt2=" << n_gt2
                      << std::defaultfloat << "\n";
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
        PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, summation.chain_index(),
                                                summation.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, summation);

        const double epsilon2 = output_precision / 128.0 / 2.0;
        const double inv_alpha = use_goldschmidt_on_sum ? alpha : (alpha / 10.0);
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

    // MASKED inv_epsilon: with the mask-folded exp scale-up (c, see sm2_exp_c) the
    // masked Σ lands in [c·2.8e-8, c·3.1e-5]. At the default c=2048 that is
    // [5.8e-5, 0.063]. inv_epsilon is he_inv's assumed LOWER bound on Σ; set it just
    // below the scaled min so every real row sits above it and he_inv computes the
    // true 1/Σ instead of clamping (pre-fix it clamped at 2^-15 above the un-scaled
    // Σ → under-normalization). 2^-15=3.0e-5 < 5.8e-5 ✓. The env
    // OBELISK_SM2_INV_EPS_LOG2 still overrides for sweeps.
    double inv_epsilon_eff = variant.inv_epsilon;
    if (key_mask != nullptr &&
        std::getenv("OBELISK_SM2_INV_EPS_LOG2") == nullptr) {
        inv_epsilon_eff = std::ldexp(1.0, -15);
    }

    // exp_u scale-up factor (softmax-invariant), folded into the mask (free). Only
    // meaningful on the masked path. See kSm2ExpCoeffs note. The actual value is
    // resolved PER HEAD inside the loop (see exp_c below): a per-(layer,head)
    // calibrated table overrides the global sm2_exp_c() when installed; the global
    // remains the fallback for back-compat (no table → original behaviour).

    const std::size_t NH = cfg.num_heads;
    (void)cfg.head_dim;  // 1/√HD prescale is folded into W_Q/W_K offline

    std::vector<Tensor> out(NH);

    const bool diag = common::diag_enabled();
    constexpr std::size_t kDiagB = 0;
    constexpr std::size_t kDiagSq = 0;

    for (std::size_t h = 0; h < NH; ++h) {
        const std::size_t head_id = (NH == 1) ? global_head_index : h;
        // Per-(layer,head) calibrated exp_c (mask-folded, level-free). Falls back
        // to the global sm2_exp_c() when no table is installed (back-compat).
        // SINK-head override (level-free): the [CLS]/sink heads (env
        // OBELISK_SM2_SINK_HEADS) get a LOW fractional exp_c so their HE-inflated σ
        // stays under he_inv's ceiling → finite inv_D → renorm cancellation makes
        // the output correct (see sm2_sink_exp_c() note). Takes precedence over both
        // the table and the global fallback for the listed heads.
        const double exp_c = (key_mask == nullptr)
            ? 1.0
            : (sm2_head_is_sink(head_id)
                   ? sm2_sink_exp_c(head_id)
                   : obelisk::blocks::softmax_exp_c_for(layer_id, head_id,
                                                        sm2_exp_c()));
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
                      << ", sm2"
                      << ", n_update=" << n_update_total
                      << (use_plain ? ", PLAIN u·inv" : "") << ") ===\n";
        }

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
        if (dbg) common::trace("input", L_in, L_in);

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

            const std::size_t L_pre_poly = s.coeff_modulus_size();
            PhantomCiphertext poly_out = eval_exp_poly(ctx, relin, s,
                                                       variant.exp_coeffs,
                                                       variant.n_coeffs,
                                                       canonical_scale);
            if (dbg && i == 0) {
                common::trace("exp_poly", L_pre_poly,
                              poly_out.coeff_modulus_size());
            }
            square_in_place(pctx, relin, poly_out, canonical_scale);
            // ─── Padding mask: exp_u = where(key_mask, c·exp_u, 0) ─────────
            // Mask rotated per query-offset i. Costs 1 rescale (see
            // apply_mask_inplace note — scale-1 is unfaithful in this phantom),
            // NO BTS. exp_c (=c) is the softmax-invariant scale-up folded into the
            // mask values → it rides this rescale for free (see kSm2ExpCoeffs note).
            // With padding zeroed here, the goldschmidt floor (gs_eps) below no
            // longer has to absorb negative padding slots.
            if (key_mask != nullptr) {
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
        // (a) exp_u after poly+square+mask (with exp_c folded). Compare vs
        //     plaintext (poly(s_i)²)·mask·c. exp_c recorded as meta.
        sm2_dump_stage(ctx, head_id, "exp_u", exp_h, exp_c);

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
        // MASKED-σ note (measured). With the padding mask, σ =
        // Σ_realkeys exp_u sums over only the ~real-len keys (sst2 ~25 of 128) AND
        // sm2's exp poly has a tiny constant term (C0≈8.6e-5 ⇒ exp_u≈7e-9 near 0),
        // so a real row's σ can fall to ~1e-7 — below he_inv's inv_epsilon floor
        // (2^-15≈3e-5 with lever-2), which clamps and returns 1/σ too small. The
        // RIGHT lever here is a SMALLER inv_epsilon, but he_inv then needs more NR
        // iters (more levels) and the masked empty rows (σ≈0) make it unstable.
        // This is the dominant residual blocker for masked sm2 normalization (a
        // σ-boost int-scalar was tried and broke he_inv's own delta tracking).
        PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, sigma.chain_index(), sigma.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, sigma);

        const std::size_t L_pre_inv = sigma.coeff_modulus_size();
        // Sink-σ diagnostic: decode the masked row-sum Σ (input to the FIRST
        // he_inv) so the sink exp_c can be calibrated against he_inv's window.
        if (std::getenv("OBELISK_SM2_INV_RANGE_DIAG")) {
            PhantomCiphertext sp = sigma;
            PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            sk.decrypt(ctx.context(), sp, pt);
            std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
            double mn = sl[0], mx = sl[0]; double sumabs = 0.0;
            for (double v : sl) { mn = std::min(mn, v); mx = std::max(mx, v);
                                  sumabs += std::abs(v); }
            std::cout << "    [sigma-in h=" << head_id << "] masked Σ range=["
                      << std::scientific << mn << ", " << mx
                      << "]  mean|Σ|=" << sumabs / static_cast<double>(sl.size())
                      << "  exp_c=" << (sm2_head_is_sink(head_id) ? sm2_sink_exp_c(head_id)
                                       : obelisk::blocks::softmax_exp_c_for(layer_id, head_id, sm2_exp_c()))
                      << std::defaultfloat << "\n";
        }
        InvResult inv = he_inv(ctx, bts, relin,
                               std::move(one_ct), std::move(sigma),
                               inv_epsilon_eff, softmax_output_alpha(),
                               canonical_scale,
                               bts_sigma_only_enabled());
        if (dbg) {
            common::trace("he_inv", L_pre_inv, inv.ct.coeff_modulus_size());
        }
        if (std::getenv("OBELISK_SM2_INV_RANGE_DIAG")) {
            PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            sk.decrypt(ctx.context(), inv.ct, pt);
            std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
            double mn = sl[0], mx = sl[0]; std::size_t n_big = 0;
            for (double v : sl) { mn = std::min(mn, v); mx = std::max(mx, v);
                if (std::abs(v) > 10.0 * inv.delta * 4096.0) ++n_big; }
            std::cout << "    [inv-range h=" << head_id << "] raw inv.ct range=["
                      << std::scientific << mn << ", " << mx << "]  delta=" << inv.delta
                      << "  eff 1/σ range=[" << mn/inv.delta << ", " << mx/inv.delta
                      << "]" << std::defaultfloat << "\n";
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
        // (b) inv_D = he_inv output. inv.delta recorded as meta; effective
        //     1/σ = decoded / delta. Within-row per-key spread checked in python.
        sm2_dump_stage1(ctx, head_id, "inv_D", inv.ct, inv.delta);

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
            // sm2 inverse-of-summation method = raw goldschmidt (he_inv blows up
            // here — it needs N≥14 Goldschmidt-Newton iters but OBELISK's post-BTS
            // level budget caps it, see project_moai_softmax_he_rejected). Env
            // OBELISK_SM2_HE_INV=1 forces the he_inv path for A/B (expected to
            // diverge on this preset).
            const bool use_gs_on_sum =
                (std::getenv("OBELISK_SM2_HE_INV") == nullptr);
            upd = update_inv_D(ctx, bts, relin,
                               std::move(exp_work),
                               inv_ct, inv_delta_track, inv_precision,
                               upd_alpha, is_final, batch, seq_len,
                               canonical_scale,
                               /*use_goldschmidt_on_sum=*/use_gs_on_sum,
                               /*masked=*/key_mask != nullptr);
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
        // (c) partial_i after the final update_inv_D pass = (k·2·exp_u·inv_D)².
        //     Also dump new_inv (≈1/Σpartial) for completeness.
        sm2_dump_stage(ctx, head_id, "partial", upd.partial, upd.new_delta);
        sm2_dump_stage1(ctx, head_id, "new_inv", upd.new_inv, upd.new_delta);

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
            if (diag_h) {
                std::cout << "  [diag] pre-final Goldschmidt partial renorm\n";
            }
            renormalize_partials_pre_final(ctx, relin, upd.partial, canonical_scale);
        }

        // Decide the normalization path. With the padding MASK on, the masked
        // output already sits at L=2 (the mask rescale spent the lever-2 level),
        // so a SEPARATE post-final renorm multiply would push it to L=1 (below the
        // L=2 floor). We therefore FUSE the renorm INTO the final multiply.
        //
        // The post-final renorm divides out_i by its row sum, and since
        //   out_i = partial_i·new_inv  ⇒  row_sum = new_inv·Σ_j partial_j
        //   ⇒  out_i / row_sum = partial_i / Σ_j partial_j
        // the new_inv cancels — the normalized softmax is exactly partial_i/Σpartial.
        // But Σpartial alone is poorly conditioned for Goldschmidt 1/x (its scale
        // varies head-to-head with new_inv's delta, ranging 1e-3…3), whereas
        //   row_sigma := new_inv·Σpartial  ∈ [~0, ~5]  (the well-behaved range new_inv
        // already produces). So we build the inverse from row_sigma (good range),
        // robustly invert it (basin-divide + positive floor → bounds padding rows
        // where Σpartial≈0), then form the COMBINED per-row factor
        //   combined = new_inv · (1/row_sigma) = new_inv/(new_inv·Σpartial) = 1/Σpartial
        // entirely on the (BTS-headroom) inverse ciphertexts, and apply it to the
        // RAW partials with a SINGLE ct·ct multiply. Output spends only ONE level
        // → L=2. Disable with OBELISK_SOFTMAX_NO_ROW_RENORM=1 (plain new_inv, L=2,
        // un-renormalized — the old masked behavior).
        const bool do_row_renorm =
            !row_renorm_disabled() && !use_partial_renorm &&
            head_needs_row_renorm(layer_id, head_id);
        const bool fuse_renorm = (key_mask != nullptr) && do_row_renorm;

        // ─── Step 6: final ct·ct mult (THOR: int(1/(2δ))+1 then × inv) ───
        const std::size_t L_pre_final = upd.partial[0].coeff_modulus_size();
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
            if (diag_h) {
                std::cout << "  [diag] FUSED renorm: combined=new_inv/(new_inv·Σpartial)"
                          << "=1/Σpartial, single output multiply (L→" << (L_pre_final - 1)
                          << ")\n";
            }
            renormalize_fused_with_new_inv(ctx, bts, relin, upd.partial,
                                           upd.new_inv, seq_len, canonical_scale,
                                           diag_h);
            for (std::size_t i = 0; i < seq_len; ++i) {
                out[h][i] = std::move(upd.partial[i]);
            }
            if (dbg) common::trace("final_fused_renorm", L_pre_final,
                                   out[h][0].coeff_modulus_size());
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
                if (dbg && i == 0) {
                    common::trace("final_mul", L_pre_final,
                                  out[h][i].coeff_modulus_size());
                }
                if (diag_h && i == 0) {
                    std::cout << "  [diag] new_inv_delta=" << std::scientific
                              << new_inv_delta
                              << "  k_final=int(1/δ)=" << k_final
                              << std::defaultfloat << "\n";
                    diag_print_slot(ctx, "out[0] final", out[h][i],
                                    kDiagB, kDiagSq, batch);
                }
            }

            // Post-final ROBUST row renorm (UNMASKED path only — the original
            // spread-row fix on top of new_inv). PARTIAL BTS on the row-sum ct +
            // floored Goldschmidt; never a full-tensor 768-ct BTS. Output L−1.
            if (do_row_renorm) {
                if (diag_h) {
                    std::cout << "  [diag] post-final ROBUST Goldschmidt row renorm "
                                 "(post, unmasked)\n";
                }
                renormalize_row_sums_goldschmidt(ctx, bts, relin, out[h], seq_len,
                                                 canonical_scale);
            }
        }
        }  // !use_plain (THOR update path)

        // (d) final out_i = softmax output. Compare vs plaintext
        //     exp_u_i²/Σ_j exp_u_j² (the deployed-algorithm exact softmax).
        sm2_dump_stage(ctx, head_id, "out", out[h], 1.0);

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

}  // namespace obelisk::blocks::softmax2_l13

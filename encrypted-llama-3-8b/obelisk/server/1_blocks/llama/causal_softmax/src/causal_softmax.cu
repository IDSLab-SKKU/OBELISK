// causal_softmax — OBELISK per-head CAUSAL attention softmax (LLaMA decoder).
//
// Causal sibling of softmax2_l13 (SM2 deg-11) under the one-block-per-variant
// rule; the BERT blocks are NOT modified. The numerically-critical CKKS helpers
// (eval_exp_poly, he_inv, goldschmidt_inverse, ct-level plumbing) are ports of
// softmax2_l13's, adapted for the causal v1 operating point:
//
//   * CAUSAL FOLD MASK (build_causal_fold_mask / apply_causal_mask_inplace):
//     per-offset plaintext realizing causality (valid(i,sq) ⇔ i==0 || sq≥S−i)
//     × the length fold k(sq)=C/len(sq) × exp_c[l,h] × key-pad. One rescale
//     (the same the BERT padding mask pays), zero BTS, zero new keys.
//   * SCALE = 32 folded upstream + ONE update_inv_D pass  ⇒  out ∝ exp_u² ≈
//     e^{Score} — temperature-1 (softmax2_l13's scale-64/2-pass is temperature-2
//     on causal data; NOT used here). L_in=13 → L_out=3.
//   * update_inv_D uses raw goldschmidt-on-sum with basin=1 + tiny floor (NOT
//     the BERT masked basin=2/eps=0.1): the causal summation Σ softmax1² ∈
//     (~0.01, 1] has no padding/near-zero rows (filled packing), so a large
//     floor would only bias the spread rows — measured cos 0.87 (BERT tuning)
//     vs 0.997 (basin=1, eps≈0).
//   * he_inv uses force_sigma_bts_only (1 boot/head on the row-sum ct).
//

#include "causal_softmax.cuh"
#include "causal_softmax_exp_c_table.cuh"
#include "evaluate_int_scalar.cuh"   // multiply_int_scalar_inplace (phantom-patch)
#include "encode_scalar.cuh"         // primitives::encode_scalar
#include "modswitch.cuh"             // primitives::modswitch_align/to_match_inplace
#include "complex_pairing.cuh"       // primitives::real_project_double_inplace (renorm boot)

#include "phantom.h"
#include <cuda_runtime.h>            // cudaDeviceSynchronize (renorm boot race guard)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::blocks::causal_softmax {

namespace {

// ─── Deployed sm2 deg-11 exp poly (kSm2ExpCoeffs), monomial low→high ─────────
// P11(t) ≈ c0·e^{8t} on the fit core t ∈ [−0.5, 0.5].
constexpr int    kExpNumCoeffs = 12;   // deg-11
constexpr double kExpCoeffs[kExpNumCoeffs] = {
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

// he_inv's assumed LOWER bound on σ''. CRITICAL for HE stability: it sets the
// he_inv NR iteration count (en starts at epsilon, converges to ~1). With
// epsilon far below the actual σ''_min the schedule over-runs by many iters
// after fast-converging (large-σ'') slots have settled — their bn_temp→0 goes
// noise-dominated and HE noise amplifies to divergence. So set epsilon ≈ the
// bulk σ''_min: 2^-10 ≈ 9.77e-4 (7 NR iters). Accurate for σ'' ≥ ~2.3e-3
// (31/32 heads); head 31's tiny σ'' (1.26e-4) clamps on the safe under-normalize
// side (cancels in update_inv_D). Override: OBELISK_CAUSAL_SM_INV_EPS_LOG2.
double inv_epsilon() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_INV_EPS_LOG2")) {
        const long n = std::atol(e);
        if (n > 0) return std::ldexp(1.0, -static_cast<int>(n));
    }
    return std::ldexp(1.0, -7);    // ≈ 7.8e-3 (near σ''_max/8 → ≤~1.5 over-run
                                   // iters for the fastest slots of ANY head;
                                   // slots below clamp on the safe side)
}

// he_inv stop-early alpha (loop runs while en < 1−alpha). Smaller = more NR iters
// (fuller convergence, mild under-normalize); larger = fewer iters but the NR
// stops before full convergence → OVER-normalize. 0.01 is the accurate operating
// point (matches the BERT sm2 output-alpha). Override: OBELISK_CAUSAL_SM_ALPHA.
double output_alpha() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_ALPHA")) {
        const double v = std::atof(e);
        if (v > 0.0 && v < 1.0) return v;
    }
    return 0.01;
}

// σ'-floor (OBELISK_CAUSAL_SM_SIGMA_FLOOR) — the divergence fix. Added to the
// masked row-sum σ' BEFORE he_inv (0-level add_plain). Effects:
//   1. Strictly positive: kills the tiny-negative CKKS-noise slots that make
//      he_inv diverge (he_inv on σ'<0 or on an edge value blows up).
//   2. RANGE COLLAPSE: σ'+floor ∈ [floor, σ'_max+floor]. The causal σ' spans
//      ~2.7 decades (row lengths 1..128) and OVER-RUNS he_inv's ~1-decade NR
//      basin — the measured cause of per-head divergence. The floor lifts the
//      min so the whole ct lands in <1 decade → the NR converges uniformly, no
//      over-run. Default 0.02 → σ'+floor ∈ [0.02, 0.085] ⊂ accuracy band
//      [8.8e-3, 0.093].
//   3. CANCELS EXACTLY in update_inv_D: inv_D = 1/(σ'+floor) is per-ROW-constant,
//      so out_i = partial_i/Σpartial = exp_u_i²/Σexp_u² — the floor vanishes from
//      the shape; only the row-sum shrinks a little (safe under-normalize side).
double sigma_floor() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_SIGMA_FLOOR")) {
        const double v = std::atof(e);
        if (v >= 0.0) return v;
    }
    return 0.005;   // measured knee: divergence returns below ~0.003 (keygen-
                    // dependent); 0.005 = robust 0-diverged margin. cos ≈ 0.97
                    // (0.003 gives ≈0.983 but sits on the divergence knee).
}

// Global exp_c fallback when no per-(layer,head) table entry is installed.
double exp_c_fallback() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_EXP_C")) {
        const double v = std::atof(e);
        if (v > 0.0) return v;
    }
    return 1.0;   // benign identity — a real table is expected in practice
}

// Goldschmidt-on-sum positive floor (BTS-noise safety). The causal filled
// summation ∈ (~0.01, 1] never truly hits 0, so this only lifts stray
// negative-noise slots strictly positive; kept tiny so it does not bias the
// spread rows. Override: OBELISK_CAUSAL_SM_GS_EPS.
double gs_eps() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_GS_EPS")) {
        const double v = std::atof(e);
        if (v >= 0.0) return v;
    }
    return 1e-3;
}

// Operating-point selector (OBELISK_CAUSAL_SM_CONFIG):
//   "v1"       — SCALE=32 upstream + 1 update pass. Temperature-1 at L_in=13 →
//                L_out=3 (deficit 1). Cheaper; MARGINAL: aggregate cos ~0.98-0.996,
//                row-0/short rows under-normalize (he_inv clamps the small-σ'' rows
//                and 1 goldschmidt pass cannot re-normalize them).
//   "fallback" — SCALE=64 upstream + 2 update passes (DEFAULT). out ∝ exp_u⁴ ≈
//                e^{Score}, temperature-1. The 2nd pass re-normalizes the
//                under-normalized rows (each pass drives the row-sum toward 1 and
//                lands its summation in goldschmidt's good range). Costs the
//                2nd-pass square level → L_in=14 → L_out=3 (deficit 2). Plaintext
//                ceiling (calibrate_causal_exp_c.py): cos 0.999999, 31/32 heads.
// SCALE (32/64) and L_in (13/14) are gate-side; this block owns the pass count.
// OBELISK_CAUSAL_SM_NUPDATE overrides the pass count explicitly.
std::string config_name() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_CONFIG")) return std::string(e);
    return "v1";   // DEFAULT: honest best at L_out=3. fallback (scale-64/2-pass)
                   // DIVERGES in HE at L_out=3 (measured) — selectable for the record.
}
int n_update_total() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_NUPDATE")) {
        const long n = std::atol(e);
        if (n >= 1) return static_cast<int>(n);
    }
    return (config_name() == "v1") ? 1 : 2;
}

bool trace_enabled() {
    static const bool en = (std::getenv("OBELISK_SOFTMAX_TRACE") != nullptr);
    return en;
}
bool diag_enabled() {
    static const bool en = (std::getenv("OBELISK_CAUSAL_SM_DIAG") != nullptr);
    return en;
}
// he_inv BTS mode: default FALSE (bootstrap BOTH an,bn — preserves the an/bn
// Goldschmidt invariant across the refresh, the BERT-validated masked path).
// OBELISK_CAUSAL_SM_BTS_SIGMA_ONLY=1 opts into the cheaper σ-only refresh.
bool bts_sigma_only() {
    static const bool en = (std::getenv("OBELISK_CAUSAL_SM_BTS_SIGMA_ONLY") != nullptr);
    return en;
}

// ─── Diagnostic decode (env OBELISK_CAUSAL_SM_DIAG) ─────────────────────────
void diag_range(CkksContext& ctx, const char* label, const PhantomCiphertext& ct,
                double scale_out = 1.0) {
    if (!diag_enabled()) return;
    PhantomPlaintext pt;
    auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct, pt);
    std::vector<double> sl;
    ctx.encoder().decode(ctx.context(), pt, sl);
    double mn = sl[0], mx = sl[0];
    std::size_t n_neg = 0, n_gt2 = 0;
    for (double v : sl) {
        const double w = v / scale_out;
        mn = std::min(mn, w); mx = std::max(mx, w);
        if (w < 0.0) ++n_neg;
        if (w > 2.0) ++n_gt2;
    }
    std::cout << "    [diag] " << label << " range=[" << std::scientific << mn
              << ", " << mx << "]  L=" << ct.coeff_modulus_size()
              << "  n_neg=" << n_neg << "  n_gt2=" << n_gt2 << "\n"
              << std::defaultfloat;
}

// ─── CKKS helpers ───────────────────────────────────────────────────────────
PhantomPlaintext encode_scalar(CkksContext& ctx, double value,
                               std::size_t chain_index, double scale) {
    return obelisk::primitives::encode_scalar(ctx, value, chain_index, scale);
}

void modswitch_to_lowest(const PhantomContext& pctx, PhantomCiphertext& ct) {
    while (ct.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, ct);
}
void modswitch_down_to(const PhantomContext& pctx, PhantomCiphertext& ct,
                       std::size_t target_coeff_size) {
    while (ct.coeff_modulus_size() > target_coeff_size)
        mod_switch_to_next_inplace(pctx, ct);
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

void align_levels(const PhantomContext& pctx,
                  PhantomCiphertext& a, PhantomCiphertext& b) {
    obelisk::primitives::modswitch_align_inplace(pctx, a, b);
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

void drain_ct_to_target_L(const PhantomContext& pctx, PhantomCiphertext& ct,
                          std::size_t target_L) {
    if (ct.coeff_modulus_size() > target_L) modswitch_down_to(pctx, ct, target_L);
}

// ─── Goldschmidt 1/x, x ∈ (0,2), optional mid-iteration BTS ─────────────────
PhantomCiphertext goldschmidt_inverse(CkksContext& ctx,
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
            auto scale_pt = encode_scalar(ctx, kBtsScale, res.chain_index(), canonical_scale);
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
            auto unscale_pt = encode_scalar(ctx, 1.0 / kBtsScale, res.chain_index(), canonical_scale);
            multiply_plain_inplace(pctx, res, unscale_pt);
            rescale_to_next_inplace(pctx, res);
            res.set_scale(canonical_scale);
        }
        multiply_inplace(pctx, y, y);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);
        auto one_pt = encode_scalar(ctx, 1.0, y.chain_index(), canonical_scale);
        tmp = add_plain(pctx, y, one_pt);
        obelisk::primitives::modswitch_align_inplace(pctx, res, tmp);
        multiply_inplace(pctx, res, tmp);
        relinearize_inplace(pctx, res, relin);
        rescale_to_next_inplace(pctx, res);
        res.set_scale(canonical_scale);
    }
    return res;
}

int goldschmidt_iters_for_L(std::size_t L, std::size_t reserve_levels) {
    if (L <= reserve_levels + 1) return 1;
    const int budget = static_cast<int>(L - reserve_levels);
    return std::max(1, budget / 2);
}

// ─── Oblivious score soft-clamp (graceful saturation, point (a)) ─────────────
// GATE/PROTOTYPE knob OBELISK_CAUSAL_SM_CLAMP_COEFFS = "c1,c3,c5,…" installs an
// ODD polynomial p(t) = Σ c_{2k+1} t^{2k+1} applied to the score t BEFORE the exp
// poly, to squash HE-noise-drifted scores back toward the exp fit window so
// exp_u=P11(t)² stays bounded (σ'' never leaves the he_inv band → no divergence).
// Odd ⇒ sign-free (handles both tails). Evaluated as p = t·Q(t²), Q Horner on u=t²
// (cost = deg/2 + 1 levels). Empty/unset ⇒ no clamp (identity). This is a research
// prototype surface for the Tier-1 synthetic gate; a shipped clamp bakes the
// chosen coeffs in with a proper level ledger.
const std::vector<double>& clamp_coeffs() {
    static const std::vector<double> coeffs = [] {
        std::vector<double> c;
        if (const char* e = std::getenv("OBELISK_CAUSAL_SM_CLAMP_COEFFS")) {
            std::string s(e);
            std::size_t pos = 0;
            while (pos < s.size()) {
                std::size_t comma = s.find(',', pos);
                std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) c.push_back(std::atof(tok.c_str()));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        return c;
    }();
    return coeffs;
}

// Env override of the exp-poly coeffs (OBELISK_CAUSAL_SM_EXP_COEFFS = 12 (deg-11)
// or 16 (deg-15) comma-sep monomial coeffs low→high). This is the RECOMMENDED
// graceful-saturation surface: a drop-in refit of the exp poly to a BOUNDED
// saturating surrogate (matches c0·e^{8t} on the legit window, soft-caps beyond),
// so exp_u=P² stays bounded on drifted scores → σ'' never leaves the he_inv band.
// ZERO extra levels (same eval_exp_poly), no legit distortion (matches exp there),
// no catastrophic cancellation when fit in a stable basis. Empty/invalid-length →
// the deployed kExpCoeffs (identity behavior).
const std::vector<double>& exp_coeffs_override() {
    static const std::vector<double> coeffs = [] {
        std::vector<double> c;
        if (const char* e = std::getenv("OBELISK_CAUSAL_SM_EXP_COEFFS")) {
            std::string s(e); std::size_t pos = 0;
            while (pos < s.size()) {
                std::size_t comma = s.find(',', pos);
                std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) c.push_back(std::atof(tok.c_str()));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        if (c.size() != 8 && c.size() != 12 && c.size() != 16) c.clear();   // eval_exp_poly: 8/12/16
        return c;
    }();
    return coeffs;
}

// ─── Rational input soft-clamp t_c = t/(1+a·t²) (graceful saturation) ────────
// The one mechanism that resolves the capacity-vs-cancellation tradeoff: it keeps
// |t| SMALL at the exp-poly input (t=0.6→~0.59 identity; drift t=10,16 fold back
// toward 0), so the ACCURATE deg-11 exp is used unchanged on clean input (cos ~1)
// yet never forms large powers on drift (spikes bounded). Sign-free (t² even,
// t·recip odd). The reciprocal 1/(1+a·t²) over the MODEST range [1, 1+a·t²max]
// (unlike σ''=e24) is a stable Goldschmidt; its levels are refunded by an internal
// BTS (goldschmidt_inverse's bts_at_iter). Gated by OBELISK_CAUSAL_SM_RCLAMP_A>0.
double rclamp_a() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_A")) {
        const double v = std::atof(e); if (v > 0.0) return v;
    }
    return 0.0;   // OFF
}
double rclamp_K() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_K")) {
        const double v = std::atof(e); if (v > 0.0) return v;
    }
    return 16.0;  // range-reduction: (1+a·t²)/K ∈ (0,2) for Goldschmidt
}
int rclamp_iters() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_ITERS")) {
        const long v = std::atol(e); if (v >= 1) return static_cast<int>(v);
    }
    return 4;   // K=16 range-reduction converges in 4 iters (in-band accurate,
                // drift bounded); fits from L_in=13 with NO internal boot → 1
                // boot/score-ct (2× vs the 6-iter/2-boot config). Tier-1 PASS.
}
int rclamp_bts_at() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_BTS_AT")) {
        const long v = std::atol(e); if (v >= 0) return static_cast<int>(v);
    }
    return 99;  // internal mid-Goldschmidt BTS OFF by default (4 iters fit without
                // it). Set a small value to re-enable if using more iters.
}
// FLB-pair the clamp's t_c-refresh boots (2 score cts/boot → half the boots,
// 128→64/head). Validated: identical quality (clean 0.9919, all spikes bounded),
// 45→30 s/head. Default ON when the clamp is active (pure win); disable with
// OBELISK_CAUSAL_SM_RCLAMP_PAIR=0.
bool rclamp_pair_enabled() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_PAIR"))
        return !(e[0] == '0' && e[1] == '\0');
    return true;
}
// Layer-selective graceful saturation (OBELISK_CAUSAL_SM_RCLAMP_FROM, default 0):
// first layer_id the clamp AND the exp surrogate apply to. Uniform application
// distorts clean layers too (t_c ≈ t(1−a·t²) + surrogate error) and the per-layer
// loss compounds — the 32L cascade diverged at L2 with FROM=0. Gate BOTH components
// together so layers below FROM stay pristine (surrogate-only is NOT pristine).
int rclamp_from() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RCLAMP_FROM")) {
        const long v = std::atol(e); if (v >= 0) return static_cast<int>(v);
    }
    return 0;   // default: apply from layer 0 (prior uniform behavior)
}

// forward decl (goldschmidt_inverse defined below)
PhantomCiphertext goldschmidt_inverse(CkksContext&, const PhantomCiphertext&, int,
                                      const PhantomRelinKey&, double, Bts*, int);

// do_boot=true: full clamp incl. the t_c-refresh boot (single-ct path).
// do_boot=false: compute t_c but SKIP the boot, leaving it at the low level so the
// caller can FLB-pair the boot across two score cts (2× fewer boots).
void apply_rational_clamp_inplace(CkksContext& ctx, Bts& bts,
                                  const PhantomRelinKey& relin,
                                  PhantomCiphertext& s, double canonical_scale,
                                  bool do_boot = true) {
    const double a = rclamp_a();
    if (a <= 0.0) return;                 // OFF
    const auto& pctx = ctx.context();
    const double K = rclamp_K();
    const PhantomCiphertext t = s;        // keep t

    PhantomCiphertext u = s;              // u = t²
    square_in_place(pctx, relin, u, canonical_scale);
    // w = (1 + a·t²)/K  = a/K·u + 1/K   (one mult_const + add_plain)
    PhantomCiphertext y = mult_const(ctx, u, a / K, canonical_scale);
    { PhantomPlaintext ic = encode_scalar(ctx, 1.0 / K, y.chain_index(), canonical_scale);
      add_plain_inplace(pctx, y, ic); }
    // recip_y ≈ 1/y = K/(1+a·t²)  (Goldschmidt, internal BTS refund)
    PhantomCiphertext recip = goldschmidt_inverse(ctx, y, rclamp_iters(), relin,
                                                  canonical_scale, &bts, rclamp_bts_at());
    // 1/(1+a·t²) = recip / K
    recip = mult_const(ctx, recip, 1.0 / K, canonical_scale);
    // t_c = t · 1/(1+a·t²)
    PhantomCiphertext t_al = t;
    obelisk::primitives::modswitch_align_inplace(pctx, recip, t_al);
    multiply_inplace(pctx, recip, t_al);
    relinearize_inplace(pctx, recip, relin);
    rescale_to_next_inplace(pctx, recip);
    recip.set_scale(canonical_scale);
    // Refresh t_c to the top working level so the exp poly runs with a full level
    // budget (net-zero clamp cost). t_c ∈ [−1/(2√a), …] is small ⇒ boot-safe.
    // do_boot=false leaves t_c at its low level for the caller to FLB-pair.
    if (do_boot) {
        modswitch_to_lowest(pctx, recip);
        recip = bts.apply(recip);
        recip.set_scale(canonical_scale);
    } else {
        modswitch_to_lowest(pctx, recip);   // to L1 so pack_pair inputs share level
        recip.set_scale(canonical_scale);
    }
    s = std::move(recip);
}

// (FLB pairing is done pair-by-pair inline in softmax()'s Step 1 to bound peak
// memory on the cascade's ~73 GiB resident hidden state — see there.)

// In-place p(t) = t·Q(t²), Q(u) = Σ_{m=0}^{M} coeffs[m]·u^m (coeffs = odd-power
// coeffs c1,c3,…). Cost = M+2 levels (u=t², seed mult, M−1 Horner, final ·t).
void apply_score_clamp_inplace(CkksContext& ctx, const PhantomRelinKey& relin,
                               PhantomCiphertext& s, double canonical_scale) {
    const auto& coeffs = clamp_coeffs();
    if (coeffs.empty()) return;                       // identity (no clamp)
    const auto& pctx = ctx.context();
    const std::size_t M = coeffs.size() - 1;          // degree of Q in u
    const PhantomCiphertext t = s;                    // keep t for the final ·t

    PhantomCiphertext Q;
    if (M == 0) {
        Q = mult_const(ctx, t, coeffs[0], canonical_scale);   // linear clamp p = c1·t
        s = std::move(Q);
        return;
    }
    PhantomCiphertext u = s;                           // u = t²
    square_in_place(pctx, relin, u, canonical_scale);
    // Seed: Q = coeffs[M]·u + coeffs[M-1].
    Q = mult_const(ctx, u, coeffs[M], canonical_scale);
    { PhantomPlaintext c = encode_scalar(ctx, coeffs[M - 1], Q.chain_index(), canonical_scale);
      add_plain_inplace(pctx, Q, c); }
    // Horner: Q = Q·u + coeffs[m], m = M-2 … 0.
    for (int m = static_cast<int>(M) - 2; m >= 0; --m) {
        PhantomCiphertext u_al = u;
        obelisk::primitives::modswitch_align_inplace(pctx, Q, u_al);
        multiply_inplace(pctx, Q, u_al);
        relinearize_inplace(pctx, Q, relin);
        rescale_to_next_inplace(pctx, Q);
        Q.set_scale(canonical_scale);
        PhantomPlaintext c = encode_scalar(ctx, coeffs[m], Q.chain_index(), canonical_scale);
        add_plain_inplace(pctx, Q, c);
    }
    // p = t·Q(t²).
    PhantomCiphertext t_al = t;
    obelisk::primitives::modswitch_align_inplace(pctx, Q, t_al);
    multiply_inplace(pctx, Q, t_al);
    relinearize_inplace(pctx, Q, relin);
    rescale_to_next_inplace(pctx, Q);
    Q.set_scale(canonical_scale);
    s = std::move(Q);
}

// ─── PS evaluator (deg-11: result = chunk0 + x⁴·chunk1 + x⁸·chunk2) ─────────
PhantomCiphertext eval_exp_poly(CkksContext& ctx,
                                const PhantomRelinKey& relin,
                                PhantomCiphertext s,
                                const double* coeffs,
                                int n_coeffs,
                                double canonical_scale) {
    const auto& pctx = ctx.context();
    const double* C = coeffs;
    if (n_coeffs != 8 && n_coeffs != 12 && n_coeffs != 16) {
        throw std::runtime_error("eval_exp_poly: only deg-7 (8) / deg-11 (12) / deg-15 (16)");
    }
    const int n_chunks = n_coeffs / 4;   // 2 (deg-7), 3 (deg-11), 4 (deg-15)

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
    PhantomCiphertext x8;                       // only for n_chunks ≥ 3
    if (n_chunks >= 3) { x8 = x4; square_in_place(pctx, relin, x8, canonical_scale); }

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
    auto gs1_eval = [&](PhantomCiphertext low_chunk, PhantomCiphertext high_chunk,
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
    PhantomCiphertext gs1_0 = gs1_eval(chunk0, chunk1, x4);

    // deg-7: result = chunk0 + x⁴·chunk1 — max intermediate power x⁴ (no x⁸), so
    // far less catastrophic cancellation at large |t| than deg-11/15 (x⁸). Also
    // one level cheaper (no x8 square). The graceful-saturation surrogate.
    if (n_chunks == 2) return gs1_0;

    PhantomCiphertext chunk2 = eval_chunk(2);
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

// ─── he_inv (THOR port; real-only packing) ──────────────────────────────────
struct InvResult { PhantomCiphertext ct; double delta; double output_precision; };

// Cap THOR scale_adjust when bn_delta is tiny (avoids 1/(δ·d) blow-up).
std::uint64_t capped_scale_adjust(double bn_delta, double divisor, std::uint64_t cap) {
    const std::uint64_t adj = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(1.0 / (bn_delta * divisor)), 1ULL);
    return std::min(adj, cap);
}
// he_inv pre-boot multiplier (OBELISK_CAUSAL_SM_HEINV_PREBOOT, default 1). THOR multiplies an and bn by 16 right before
// each mid-iteration bootstrap (post-boot ×1/(16·1.2)). With bn pre-scaled to ~1/4 that puts the boot input near 4 for
// fast-converging large-σ'' slots, past the bootstrap's input range: measured on the decoder preset (HE sweep,
// x = σ''+floor), 1/x·x drifts to 0.51 at x=0.11 and turns negative at x=0.17 with ×16, while ×1 keeps it in
// [0.965, 1.0] for x ∈ [0.0014, 0.86]. Such a wrap makes a layer diverge (e.g. σ'' = 0.137). =16 gives THOR's factor.
std::uint64_t heinv_preboot() {
    static const std::uint64_t v = [] {
        const char* e = std::getenv("OBELISK_CAUSAL_SM_HEINV_PREBOOT");
        const long long n = e ? std::atoll(e) : 1LL;
        return static_cast<std::uint64_t>(n >= 1 ? n : 1);
    }();
    return v;
}

// bts_trigger adaptive: max(4, bn_initial_L − 2) (preserves ~3 NR iters/BTS).
// OBELISK_CAUSAL_SM_HEINV_MARGIN overrides the margin (default 2). SMALLER margin
// = boot earlier (higher trigger level) → the NR never enters the low, noisy
// band where he_inv stochastically over-runs (the L12 divergence). margin ≤ −1
// makes the trigger exceed bn_input_L, forcing an ENTRY boot that lifts a
// low-entering row-sum (e.g. L6 at L_in=12) to the boot ceiling BEFORE any NR
// iteration — cheap (per-head single ct) refresh in place of a hidden-wide BOOT#1.
std::size_t he_inv_bts_min_L(std::size_t bn_input_L) {
    long margin = 2;
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_HEINV_MARGIN"))
        margin = std::atol(e);
    const long trig = static_cast<long>(bn_input_L) - margin;
    return trig >= 1 ? static_cast<std::size_t>(trig) : 1;
}

InvResult he_inv(CkksContext& ctx, Bts& bts, const PhantomRelinKey& relin,
                 PhantomCiphertext an_init, PhantomCiphertext bn_init,
                 double epsilon, double alpha, double canonical_scale,
                 bool force_sigma_bts_only) {
    const auto& pctx = ctx.context();
    PhantomCiphertext an = std::move(an_init);
    PhantomCiphertext bn = std::move(bn_init);
    double an_delta = 1.0, bn_delta = 1.0, en = epsilon;
    int iter = 0;
    const std::size_t bn_initial_L = bn.coeff_modulus_size();
    const std::size_t bts_trigger_L = he_inv_bts_min_L(bn_initial_L);

    while (en < 1.0 - alpha && iter < 30) {
        if (an.coeff_modulus_size() < bts_trigger_L) {
            const std::uint64_t scale_adjust = capped_scale_adjust(bn_delta, 4.0, 4096ULL);
            if (scale_adjust > 1) {
                multiply_int_scalar_inplace(pctx, bn, scale_adjust);
                bn_delta *= static_cast<double>(scale_adjust);
            }
            align_levels(pctx, an, bn);
            const std::uint64_t pre = heinv_preboot();
            if (pre > 1) {
                multiply_int_scalar_inplace(pctx, an, pre); an_delta *= static_cast<double>(pre);
                multiply_int_scalar_inplace(pctx, bn, pre); bn_delta *= static_cast<double>(pre);
            }
            const double kPostBtsScale = 1.0 / (static_cast<double>(pre) * 1.2);

            if (force_sigma_bts_only) {
                modswitch_to_lowest(pctx, bn);
                bn = bts.apply(bn);
                bn.set_scale(canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                bn_delta *= kPostBtsScale;
                PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, bn.chain_index(), bn.scale());
                PhantomCiphertext one_ct;
                ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
                an = std::move(one_ct);
                an_delta = 1.0;
            } else if (std::getenv("OBELISK_LLAMA_HEINV_PAIR") &&
                       std::string(std::getenv("OBELISK_LLAMA_HEINV_PAIR")) == "1") {
                // DIAG: BERT's he_inv pairing (softmax_l13.cu HEINV_PAIR). an and bn
                // go through one complex boot; the unpack's z + conj(z) also removes the imaginary
                // residual a real bootstrap leaves, which the Newton steps below would square.
                // Same levels as the two-boot path: the unpack's x2 folds into the x0.5 of mult_const.
                modswitch_to_lowest(pctx, an); modswitch_to_lowest(pctx, bn);
                an.set_scale(canonical_scale); bn.set_scale(canonical_scale);
                PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, an, bn);
                z.set_scale(canonical_scale);
                z = bts.apply(z);
                z.set_scale(canonical_scale);
                obelisk::primitives::unpack_pair(ctx, z, bts.galois_keys(), an, bn);
                an.set_scale(canonical_scale); bn.set_scale(canonical_scale);
                an = mult_const(ctx, an, kPostBtsScale * 0.5, canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale * 0.5, canonical_scale);
                an_delta *= kPostBtsScale; bn_delta *= kPostBtsScale;
            } else {
                modswitch_to_lowest(pctx, an); an = bts.apply(an); an.set_scale(canonical_scale);
                modswitch_to_lowest(pctx, bn); bn = bts.apply(bn); bn.set_scale(canonical_scale);
                an = mult_const(ctx, an, kPostBtsScale, canonical_scale);
                bn = mult_const(ctx, bn, kPostBtsScale, canonical_scale);
                an_delta *= kPostBtsScale; bn_delta *= kPostBtsScale;
            }
        }
        ++iter;
        const double kn = 2.0 / (en + 1.0);
        const double shift_val = -2.0 / kn * bn_delta;   // = −(en+1)·bn_delta

        PhantomCiphertext bn_temp = bn;
        PhantomPlaintext shift_pt = encode_scalar(ctx, shift_val, bn_temp.chain_index(), bn_temp.scale());
        add_plain_inplace(pctx, bn_temp, shift_pt);
        negate_inplace(pctx, bn_temp);
        const double bn_temp_delta = bn_delta;

        PhantomCiphertext bn_temp_for_an = bn_temp;
        an = ct_ct_mult(pctx, relin, std::move(an), std::move(bn_temp_for_an), canonical_scale);
        an_delta = an_delta * bn_temp_delta / (kn * kn);
        bn = ct_ct_mult(pctx, relin, std::move(bn), std::move(bn_temp), canonical_scale);
        bn_delta = bn_delta * bn_temp_delta / (kn * kn);
        en = kn * en * (2.0 - kn * en);

        const std::uint64_t scale_adjust = capped_scale_adjust(bn_delta, 256.0, 4096ULL);
        if (scale_adjust > 1) {
            multiply_int_scalar_inplace(pctx, bn, scale_adjust); bn_delta *= static_cast<double>(scale_adjust);
            multiply_int_scalar_inplace(pctx, an, scale_adjust); an_delta *= static_cast<double>(scale_adjust);
        }
    }
    return InvResult{std::move(an), an_delta, en};
}

// ─── Causal fold mask (per offset i) ────────────────────────────────────────
// applied[sq·B+b] = valid(i,sq) && pad[sk·B+b]  ?  exp_c · C / len(sq,b)  :  0
//   valid(i,sq) ⇔ (i==0) || (sq ≥ S−i)   (anti-diag causal predicate)
//   sk = (sq+i) mod S
//   len(sq,b) = # real keys with position ≤ sq for batch b
//               (filled packing / pad==nullptr → sq+1)
// The whole factor (causality × k(sq)=C/len × exp_c × pad) rides ONE rescale.
std::vector<double> build_causal_fold_mask(std::size_t i, std::size_t batch,
                                           std::size_t seq_len, double C,
                                           double exp_c,
                                           const std::vector<double>* pad,
                                           const std::vector<double>& len_by_row) {
    std::vector<double> applied(batch * seq_len, 0.0);
    for (std::size_t sq = 0; sq < seq_len; ++sq) {
        const bool valid = (i == 0) || (sq >= seq_len - i);
        if (!valid) continue;
        const std::size_t sk = (sq + i) % seq_len;
        const std::size_t dst = sq * batch;
        const std::size_t src = sk * batch;
        for (std::size_t b = 0; b < batch; ++b) {
            const double pad_v = pad ? (*pad)[src + b] : 1.0;
            if (pad_v == 0.0) continue;   // padding key contributes 0
            const double len = len_by_row[dst + b];
            const double k_row = (len > 0.0) ? (C / len) : C;
            applied[dst + b] = exp_c * k_row * pad_v;
        }
    }
    return applied;
}

void apply_causal_mask_inplace(CkksContext& ctx, PhantomCiphertext& ct,
                               std::size_t i, std::size_t batch, std::size_t seq_len,
                               double C, double exp_c,
                               const std::vector<double>* pad,
                               const std::vector<double>& len_by_row,
                               double canonical_scale) {
    const auto& pctx = ctx.context();
    std::vector<double> applied =
        build_causal_fold_mask(i, batch, seq_len, C, exp_c, pad, len_by_row);
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), applied, canonical_scale, pt, ct.chain_index());
    multiply_plain_inplace(pctx, ct, pt);   // scale → Δ²
    rescale_to_next_inplace(pctx, ct);       // back to ~Δ (costs 1 level)
    ct.set_scale(canonical_scale);
}

// len(sq,b) = prefix count of real keys ≤ sq (pad==nullptr → sq+1). Precomputed
// once per head (i-independent).
std::vector<double> build_len_by_row(std::size_t batch, std::size_t seq_len,
                                     const std::vector<double>* pad) {
    std::vector<double> len(batch * seq_len, 0.0);
    if (pad == nullptr) {
        for (std::size_t sq = 0; sq < seq_len; ++sq)
            for (std::size_t b = 0; b < batch; ++b)
                len[sq * batch + b] = static_cast<double>(sq + 1);
        return len;
    }
    // Prefix-sum pad over key position for each batch lane.
    std::vector<double> run(batch, 0.0);
    for (std::size_t sk = 0; sk < seq_len; ++sk) {
        for (std::size_t b = 0; b < batch; ++b) {
            run[b] += ((*pad)[sk * batch + b] != 0.0) ? 1.0 : 0.0;
            len[sk * batch + b] = run[b];
        }
    }
    return len;
}

// ─── update_inv_D (THOR port; goldschmidt-on-sum, auto basin, tiny floor) ────
// partial_i = (k·2·exp_u_i·inv_D)² = (k·2·D_delta)²·softmax_i², so
// summation = (k·2·D_delta)²·Σsoftmax².  The 1st pass has D_delta≪1 → k absorbs
// the THOR ×2 → basin_factor ≈ 1 → summation ≤ 1.  A LATER pass whose incoming
// delta ≈ 1 (goldschmidt returns delta 1) has k=1 → the ×2 survives →
// basin_factor = (2·D_delta)² ≈ 4 → summation ≤ 4, OUT of goldschmidt's (0,2)
// basin.  We divide summation by basin_factor (feed Σsoftmax² ∈ (0,1] to
// goldschmidt) and compensate new_inv ×(1/basin_factor) → new_inv = 1/summation
// exactly.  Auto-adapts to any pass; OBELISK_CAUSAL_SM_GS_BASIN forces it.
struct UpdateResult {
    std::vector<PhantomCiphertext> partial;   // (k·2·exp_u·inv_D)²
    PhantomCiphertext new_inv;
    double new_delta;
};

UpdateResult update_inv_D(CkksContext& ctx, Bts& bts, const PhantomRelinKey& relin,
                          std::vector<PhantomCiphertext> exp_u,
                          PhantomCiphertext inv_D, double D_delta,
                          double canonical_scale) {
    const auto& pctx = ctx.context();
    const std::size_t n_keys = exp_u.size();
    const std::uint64_t k = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(1.0 / D_delta / 2.0), 1ULL);

    std::vector<PhantomCiphertext> partial(n_keys);
    for (std::size_t i = 0; i < n_keys; ++i) {
        PhantomCiphertext two_exp = exp_u[i];
        add_inplace(pctx, two_exp, exp_u[i]);                 // 2·exp_u
        PhantomCiphertext sm = ct_ct_mult(pctx, relin, std::move(two_exp), inv_D, canonical_scale);
        if (k > 1) multiply_int_scalar_inplace(pctx, sm, k);  // → ≈ softmax
        square_in_place(pctx, relin, sm, canonical_scale);    // partial ≈ softmax²·basin_factor
        partial[i] = std::move(sm);
    }
    PhantomCiphertext summation = partial[0];
    for (std::size_t i = 1; i < n_keys; ++i) add_inplace(pctx, summation, partial[i]);

    // basin_factor = (k·2·D_delta)² — pull summation into goldschmidt's (0,1].
    double basin_factor = std::pow(static_cast<double>(k) * 2.0 * D_delta, 2.0);
    if (basin_factor < 1.0) basin_factor = 1.0;   // never up-scale the input
    if (const char* b = std::getenv("OBELISK_CAUSAL_SM_GS_BASIN")) {
        const double v = std::atof(b);
        if (v >= 1.0) basin_factor = v;
    }
    if (diag_enabled())
        std::cout << "    [diag] update: k=" << k << " D_delta=" << std::scientific
                  << D_delta << " basin_factor=" << basin_factor << std::defaultfloat << "\n";

    // Scale-up (avoids BTS underflow), BTS, restore ÷(sum_scale·basin_factor).
    constexpr std::uint64_t kSumScale = 2ULL;
    multiply_int_scalar_inplace(pctx, summation, kSumScale);
    modswitch_to_lowest(pctx, summation);
    summation = bts.apply(summation);
    summation.set_scale(canonical_scale);
    summation = mult_const(ctx, summation,
                           1.0 / (static_cast<double>(kSumScale) * basin_factor),
                           canonical_scale);

    // Positive floor (BTS-noise safety) — tiny so spread rows are unbiased.
    const double eps = gs_eps();
    if (eps > 0.0) {
        PhantomPlaintext eps_pt = encode_scalar(ctx, eps, summation.chain_index(), summation.scale());
        add_plain_inplace(pctx, summation, eps_pt);
        summation.set_scale(canonical_scale);
    }

    diag_range(ctx, "summation/basin→goldschmidt", summation);
    const std::size_t L_sum = summation.coeff_modulus_size();
    int gs_iters = goldschmidt_iters_for_L(L_sum, 4);
    if (const char* gi = std::getenv("OBELISK_CAUSAL_SM_GS_ITERS"))
        gs_iters = std::max(1, static_cast<int>(std::atol(gi)));
    PhantomCiphertext new_inv =
        goldschmidt_inverse(ctx, summation, gs_iters, relin, canonical_scale, nullptr, 0);
    // Compensate the basin pre-divide → new_inv = 1/summation.
    if (basin_factor > 1.0)
        new_inv = mult_const(ctx, new_inv, 1.0 / basin_factor, canonical_scale);

    return UpdateResult{std::move(partial), std::move(new_inv), 1.0};
}

// ─── L_out=2 row-renorm (OBELISK_CAUSAL_SM_RENORM) — plain-boot fix ──────────
// Divides every row by its own row_sigma so it sums to 1 (fixes row-0 anchor +
// row-sum, and lifts cosine to the shape ceiling since the σ'-floor left the
// SHAPE right but the rows under-normalized). Costs ONE level (L_out=3→2).
//
// The earlier blocker — bts.apply(row_sigma) returning HALF-SLOT CONJUGATE
// CORRUPTION (n_neg≈16384) — is fixed per the rmsnorm plain-boot finding: a
// single REAL ct boots cleanly ONLY on the plain unpaired path with a clean
// imaginary lane. row_sigma = Σ of the ct·ct final-multiply outputs carries
// imaginary noise from those products, which the boot's coeff↔slot transform
// reads as a second (conjugate) channel → half-slot corruption. FIX: strip the
// imaginary lane with a real-projection (row_sigma ← row_sigma + conj(row_sigma)
// = 2·Re) BEFORE the plain boot (mirrors rmsnorm: drain→apply→set_scale, NO
// pairing, NO ×16). The ×2 from the projection is absorbed by a 0.5 pre-scale.
// DEFAULT ON (the winning L_out=2 config: 0 diverged, aggregate cos 0.99994,
// row-sum mean 0.0045). OBELISK_CAUSAL_SM_RENORM=0 selects the L_out=3 no-renorm
// path (marginal — cos ~0.98, rows under-normalized).
int renorm_enabled() {
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RENORM"))
        return !(e[0] == '0' && e[1] == '\0');
    return 1;
}

void renormalize_rows(CkksContext& ctx, Bts& bts, const PhantomRelinKey& relin,
                      std::vector<PhantomCiphertext>& outs, std::size_t seq_len,
                      double canonical_scale) {
    const auto& pctx = ctx.context();
    if (outs.empty()) return;
    PhantomCiphertext row_sigma = outs[0];
    for (std::size_t i = 1; i < seq_len; ++i) {
        obelisk::primitives::modswitch_align_inplace(pctx, outs[i], row_sigma);
        add_inplace(pctx, row_sigma, outs[i]);
    }
    // Real-projection: row_sigma ← row_sigma + conj(row_sigma) = 2·Re (strips
    // the imaginary-lane residue from the ct·ct products), then absorb the ×2.
    // cudaDeviceSynchronize serializes the galois + boot kernels — the
    // intermittent half-slot corruption under full load is an async-stream race
    // (the "ct_io race" pattern), not a value problem.
    cudaDeviceSynchronize();
    obelisk::primitives::real_project_double_inplace(ctx, row_sigma, bts.galois_keys());
    cudaDeviceSynchronize();
    row_sigma.set_scale(canonical_scale);
    row_sigma = mult_const(ctx, row_sigma, 0.5, canonical_scale);   // 2·Re → Re
    // Plain unpaired real boot (mirror rmsnorm: drain→apply→set_scale, NO ×16).
    modswitch_to_lowest(pctx, row_sigma);
    cudaDeviceSynchronize();
    row_sigma = bts.apply(row_sigma);
    cudaDeviceSynchronize();
    row_sigma.set_scale(canonical_scale);
    diag_range(ctx, "row_sigma (post real-proj+boot)→goldschmidt", row_sigma);
    // 1/row_sigma via raw goldschmidt (row_sigma ∈ (0,~1.2] ⊂ (0,2), stable).
    int gs_iters = goldschmidt_iters_for_L(row_sigma.coeff_modulus_size(), 4);
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_RENORM_GS_ITERS")) {
        const int v = std::atoi(e);
        if (v >= 1) gs_iters = v;
    }
    PhantomCiphertext inv = goldschmidt_inverse(ctx, row_sigma, gs_iters, relin,
                                                canonical_scale, nullptr, 0);
    for (std::size_t i = 0; i < seq_len; ++i) {
        obelisk::primitives::modswitch_align_inplace(pctx, outs[i], inv);
        multiply_inplace(pctx, outs[i], inv);
        relinearize_inplace(pctx, outs[i], relin);
        rescale_to_next_inplace(pctx, outs[i]);
        outs[i].set_scale(canonical_scale);
    }
}

void check_inputs(const std::vector<Tensor>& input, const AttentionConfig& cfg,
                  std::size_t batch, std::size_t seq_len, std::size_t sparse_slots) {
    if (input.size() != cfg.num_heads)
        throw std::runtime_error("causal_softmax: input.size() != cfg.num_heads");
    for (std::size_t h = 0; h < input.size(); ++h)
        if (input[h].size() != seq_len)
            throw std::runtime_error("causal_softmax: input[h].size() != seq_len");
    if (batch * seq_len != sparse_slots)
        throw std::runtime_error("causal_softmax: batch*seq_len != sparse_slots");
}

}  // namespace

std::vector<Tensor>
softmax(CkksContext& ctx, Bts& bts, std::vector<Tensor> input,
        const AttentionConfig& cfg, std::size_t batch, std::size_t seq_len,
        std::size_t layer_id, double C, bool qk_folded_in_weights,
        std::size_t target_output_L, std::size_t global_head_index,
        const std::vector<double>* key_pad_mask) {
    const auto&  pctx            = ctx.context();
    const auto&  relin           = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const std::size_t sparse_slots = ctx.params().sparse_slots;

    if (key_pad_mask != nullptr && key_pad_mask->size() != sparse_slots)
        throw std::runtime_error("causal_softmax: key_pad_mask size != sparse_slots");
    if (target_output_L < 1)
        throw std::runtime_error("causal_softmax: target_output_L must be >= 1");
    check_inputs(input, cfg, batch, seq_len, sparse_slots);

    // C: argument, overridden by env (pure conditioning; cancels).
    if (const char* e = std::getenv("OBELISK_CAUSAL_SM_C")) {
        const double v = std::atof(e);
        if (v > 0.0) C = v;
    }

    // Exp poly: deployed kExpCoeffs, or a bounded saturating surrogate via env.
    // The surrogate is layer-gated together with the rational clamp (rclamp_from):
    // layers below FROM must use the TRUE exp poly to stay pristine.
    const bool use_gracesat = (layer_id >= static_cast<std::size_t>(rclamp_from()));
    const std::vector<double>& exp_ovr = exp_coeffs_override();
    const bool have_ovr = use_gracesat && !exp_ovr.empty();
    const double* exp_coeffs_ptr = have_ovr ? exp_ovr.data() : kExpCoeffs;
    const int     exp_coeffs_n   = have_ovr ? static_cast<int>(exp_ovr.size()) : kExpNumCoeffs;

    const double prescale = qk_folded_in_weights ? 1.0 : (1.0 / 32.0);
    const bool skip_prescale = std::abs(prescale - 1.0) < 1e-15;
    const double inv_eps = inv_epsilon();
    const int n_upd = n_update_total();
    const std::size_t NH = cfg.num_heads;
    constexpr std::size_t kMinInputL = 8;

    // len(sq,b) is head-independent (depends only on the key-pad mask).
    const std::vector<double> len_by_row = build_len_by_row(batch, seq_len, key_pad_mask);
    const std::vector<double> ones_len(batch * seq_len, 1.0);   // prescription: mask = kappa

    std::vector<Tensor> out(NH);

    for (std::size_t h = 0; h < NH; ++h) {
        const std::size_t head_id = (NH == 1) ? global_head_index : h;
        const double exp_c = causal_exp_c_for(layer_id, head_id, exp_c_fallback());
        Tensor& exp_h = input[h];
        out[h].resize(seq_len);

        const std::size_t L_in = exp_h[0].coeff_modulus_size();
        if (L_in < kMinInputL)
            throw std::runtime_error("causal_softmax: input L=" + std::to_string(L_in) +
                                     " < " + std::to_string(kMinInputL));

        // Shifted-softmax prescription (causal_rx_for): own-key reference, offset,
        // per-head polynomial, mask value kappa with no C/len factor.
        const CausalRx* rx = causal_rx_for(layer_id, head_id);
        const double* coef_h = rx ? rx->mono.data() : exp_coeffs_ptr;
        const int     coef_n = rx ? static_cast<int>(rx->mono.size()) : exp_coeffs_n;
        const double  mask_C = rx ? 1.0 : C;
        const double  mask_e = rx ? rx->kappa : exp_c;
        const std::vector<double>& mask_len = rx ? ones_len : len_by_row;
        if (rx != nullptr && rx->ref == 1) {
            const PhantomCiphertext self = exp_h[0];       // score(sq, sq), anti-diagonal 0
            for (std::size_t i = 0; i < seq_len; ++i) sub_inplace(pctx, exp_h[i], self);
        }

        // DIAG: pre-clamp score range in clamp-input units (v·prescale) + counts
        // beyond the Goldschmidt domains t=17.6 (K=16) / 35.6 (K=64) — measures
        // whether real drifted scores exceed the rational clamp's valid domain.
        if (diag_enabled()) {
            double mn = 0, mx = 0; bool first = true;
            std::size_t n_gt_k16 = 0, n_gt_k64 = 0;
            for (std::size_t i = 0; i < seq_len; ++i) {
                PhantomPlaintext pt;
                auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
                sk.decrypt(ctx.context(), exp_h[i], pt);
                std::vector<double> sl;
                ctx.encoder().decode(ctx.context(), pt, sl);
                for (double v : sl) {
                    const double w = v * prescale;
                    if (first) { mn = mx = w; first = false; }
                    mn = std::min(mn, w); mx = std::max(mx, w);
                    if (std::abs(w) > 17.6) ++n_gt_k16;
                    if (std::abs(w) > 35.6) ++n_gt_k64;
                }
            }
            std::cout << "    [diag] head " << head_id << " PRE-CLAMP score L_in=" << L_in
                      << " range=[" << std::scientific << mn << ", " << mx
                      << "]  n>|17.6|=" << n_gt_k16 << "  n>|35.6|=" << n_gt_k64
                      << "\n" << std::defaultfloat << std::flush;
        }
        double tc_mn = 0, tc_mx = 0; bool tc_first = true;   // DIAG: post-clamp t_c range

        // ── Step 1: (rational clamp) → exp poly → square → causal-fold mask ──
        // Graceful saturation (point a): rational input soft-clamp keeps |t| small
        // (accurate exp on clean, drift folds back → spikes bounded); no-op unless
        // OBELISK_CAUSAL_SM_RCLAMP_A>0. When pairing is on, the clamp's t_c-refresh
        // boots are FLB-paired (2 score cts/boot) → half the boots.
        const bool rclamp_on = (rclamp_a() > 0.0) && use_gracesat;
        const bool pair_boot = rclamp_on && rclamp_pair_enabled() && (seq_len % 2 == 0);

        auto finish_ct = [&](PhantomCiphertext s, std::size_t i) {
            if (diag_enabled()) {   // post-clamp t_c range (what the exp poly sees)
                PhantomPlaintext pt;
                auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
                sk.decrypt(ctx.context(), s, pt);
                std::vector<double> sl;
                ctx.encoder().decode(ctx.context(), pt, sl);
                for (double v : sl) {
                    if (tc_first) { tc_mn = tc_mx = v; tc_first = false; }
                    tc_mn = std::min(tc_mn, v); tc_mx = std::max(tc_mx, v);
                }
            }
            if (rx != nullptr) {                                         // u = d/half − mid/half
                PhantomPlaintext o = encode_scalar(ctx, rx->off, s.chain_index(), s.scale());
                add_plain_inplace(pctx, s, o);
            }
            apply_score_clamp_inplace(ctx, relin, s, canonical_scale);   // odd-poly (usually off)
            PhantomCiphertext poly = eval_exp_poly(ctx, relin, s, coef_h,
                                                   coef_n, canonical_scale);
            square_in_place(pctx, relin, poly, canonical_scale);         // exp_u = P²
            apply_causal_mask_inplace(ctx, poly, i, batch, seq_len, mask_C, mask_e,
                                      key_pad_mask, mask_len, canonical_scale);
            exp_h[i] = std::move(poly);
        };

        if (pair_boot) {
            // Pair-by-pair (memory-bounded): clamp→pack→boot→unpack→finish for each
            // pair before the next, so only 2 cts sit at the post-boot top level at
            // once (holding all seq_len booted cts OOMs on the cascade's ~73 GiB
            // resident hidden state). Keeps FLB (1 boot / 2 score cts).
            const auto& pctx2 = ctx.context();
            auto preclamp = [&](std::size_t i) {
                PhantomCiphertext s = skip_prescale
                    ? std::move(exp_h[i]) : mult_const(ctx, exp_h[i], prescale, canonical_scale);
                apply_rational_clamp_inplace(ctx, bts, relin, s, canonical_scale, /*do_boot=*/false);
                return s;   // clamped t_c @ L1
            };
            std::size_t i = 0;
            for (; i + 1 < seq_len; i += 2) {
                PhantomCiphertext a = preclamp(i), b = preclamp(i + 1);
                PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, a, b);
                z.set_scale(canonical_scale);
                z = bts.apply(z);
                z.set_scale(canonical_scale);
                obelisk::primitives::unpack_pair(ctx, z, bts.galois_keys(), a, b);
                a = mult_const(ctx, a, 0.5, canonical_scale);   // undo unpack ×2
                b = mult_const(ctx, b, 0.5, canonical_scale);
                finish_ct(std::move(a), i);
                finish_ct(std::move(b), i + 1);
            }
            if (i < seq_len) {                              // odd tail → single boot
                PhantomCiphertext a = preclamp(i);
                modswitch_to_lowest(pctx2, a);
                a = bts.apply(a); a.set_scale(canonical_scale);
                finish_ct(std::move(a), i);
            }
        } else {
            for (std::size_t i = 0; i < seq_len; ++i) {
                PhantomCiphertext s = skip_prescale
                    ? std::move(exp_h[i]) : mult_const(ctx, exp_h[i], prescale, canonical_scale);
                // rclamp_on (not just the fn's internal rclamp_a() gate): layers below
                // rclamp_from() must skip the clamp even when RCLAMP_A is set globally.
                if (rclamp_on)
                    apply_rational_clamp_inplace(ctx, bts, relin, s, canonical_scale, /*do_boot=*/true);
                finish_ct(std::move(s), i);
            }
        }

        if (diag_enabled() && !tc_first)
            std::cout << "    [diag] head " << head_id << " POST-CLAMP t_c range=["
                      << std::scientific << tc_mn << ", " << tc_mx << "]\n"
                      << std::defaultfloat << std::flush;

        // ── Step 2: row sum σ'' = Σ_i exp_u_i (masked) ───────────────────────
        PhantomCiphertext sigma = exp_h[0];
        for (std::size_t i = 1; i < seq_len; ++i) add_inplace(pctx, sigma, exp_h[i]);

        // σ'-floor (0-level add_plain): strictly positive + <1-decade range so
        // he_inv's NR never over-runs → no per-head divergence; cancels exactly
        // in update_inv_D (see sigma_floor()).
        const double sig_floor = sigma_floor();
        if (sig_floor > 0.0) {
            PhantomPlaintext fl = encode_scalar(ctx, sig_floor, sigma.chain_index(), sigma.scale());
            add_plain_inplace(pctx, sigma, fl);
            sigma.set_scale(canonical_scale);
        }

        // ── Step 3: he_inv(1, σ'' + floor) ───────────────────────────────────
        diag_range(ctx, "sigma''+floor →he_inv", sigma);
        PhantomPlaintext one_pt = encode_scalar(ctx, 1.0, sigma.chain_index(), sigma.scale());
        PhantomCiphertext one_ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), one_pt, one_ct);
        obelisk::primitives::modswitch_to_match_inplace(pctx, one_ct, sigma);
        InvResult inv = he_inv(ctx, bts, relin, std::move(one_ct), std::move(sigma),
                               inv_eps, output_alpha(), canonical_scale,
                               /*force_sigma_bts_only=*/bts_sigma_only());
        PhantomCiphertext inv_ct = std::move(inv.ct);
        double inv_delta = inv.delta;
        diag_range(ctx, "inv_D (eff 1/sigma'')", inv_ct, inv_delta);

        // ── Step 4: update_inv_D × n_upd (v1: 1 pass → temperature-1) ────────
        std::vector<PhantomCiphertext> exp_work = std::move(exp_h);
        UpdateResult upd;
        for (int u = 0; u < n_upd; ++u) {
            upd = update_inv_D(ctx, bts, relin, std::move(exp_work),
                               inv_ct, inv_delta, canonical_scale);
            if (u < n_upd - 1) {
                exp_work = std::move(upd.partial);
                inv_ct = std::move(upd.new_inv);
                inv_delta = upd.new_delta;
            }
        }

        // ── Step 5: align new_inv with partial ───────────────────────────────
        if (upd.new_inv.chain_index() < upd.partial[0].chain_index()) {
            obelisk::primitives::modswitch_to_match_inplace(pctx, upd.new_inv, upd.partial[0]);
        } else if (upd.new_inv.chain_index() > upd.partial[0].chain_index()) {
            for (std::size_t i = 0; i < seq_len; ++i)
                obelisk::primitives::modswitch_to_match_inplace(pctx, upd.partial[i], upd.new_inv);
        }

        // ── Step 6: final ct·ct mul  out_i = partial_i · new_inv ─────────────
        const std::uint64_t k_final =
            std::max<std::uint64_t>(static_cast<std::uint64_t>(1.0 / upd.new_delta), 1ULL);
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (k_final > 1) multiply_int_scalar_inplace(pctx, upd.partial[i], k_final);
            multiply_inplace(pctx, upd.partial[i], upd.new_inv);
            relinearize_inplace(pctx, upd.partial[i], relin);
            rescale_to_next_inplace(pctx, upd.partial[i]);
            upd.partial[i].set_scale(canonical_scale);
            out[h][i] = std::move(upd.partial[i]);
        }

        // ── Optional L_out=2 row-renorm (fixes row-0 / row-sum, costs 1 level) ─
        if (renorm_enabled())
            renormalize_rows(ctx, bts, relin, out[h], seq_len, canonical_scale);

        // ── Drain to target_output_L (no BTS) ────────────────────────────────
        for (std::size_t i = 0; i < seq_len; ++i)
            drain_ct_to_target_L(pctx, out[h][i], target_output_L);

        if (trace_enabled() && h == 0) {
            std::cout << "  [causal_softmax] head 0: L_in=" << L_in
                      << " → L_out=" << out[h][0].coeff_modulus_size()
                      << " (target " << target_output_L << ")\n";
        }
        input[h].clear();
        input[h].shrink_to_fit();
    }
    return out;
}

}  // namespace obelisk::blocks::causal_softmax

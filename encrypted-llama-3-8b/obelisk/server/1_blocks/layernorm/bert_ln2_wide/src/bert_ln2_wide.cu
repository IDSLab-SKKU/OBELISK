#include "bert_ln2_wide.cuh"
#include "ln_common.cuh"

#include "phantom.h"
#include "modswitch.cuh"            // primitives::modswitch_align_inplace / to_match_inplace
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (patch)
#include "complex_pairing.cuh"      // primitives::pack_pair / unpack_pair / bts_paired_enabled
#include <cuda_runtime.h>           // cudaMemPoolTrimTo (per-pair BTS churn release)

#include <vector>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <iomanip>

namespace obelisk::blocks::bert_ln2_wide {

namespace common = obelisk::blocks::ln_common;

// Measurement-only opcount hooks (defined in the phantom patch); mirror bert_ln2_l2
// so the WIDE LN2 emits the same [table3] pre/BTS#2/post rows under OBELISK_TABLE3=1.
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hmul();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_galois();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hconj();

namespace {

// LN2 segment profiler (device-synced): splits WIDE LN2 into pre / BTS#2 / post to
// match Table 3, printing a [table3] row per segment. OBELISK_TABLE3=1 only.
struct LnSeg {
    bool enabled = false;
    std::chrono::steady_clock::time_point t0;
    unsigned long long h0 = 0, g0 = 0, c0 = 0;
    LnSeg() {
        const char* v = std::getenv("OBELISK_TABLE3");
        enabled = v && *v && std::string(v) != "0";
    }
    void begin() {
        if (!enabled) return;
        cudaDeviceSynchronize();
        cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long zero = 0;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
        h0 = obelisk_opcount_hmul();
        g0 = obelisk_opcount_galois();
        c0 = obelisk_opcount_hconj();
        t0 = std::chrono::steady_clock::now();
    }
    void end(const char* name) {
        if (!enabled) return;
        cudaDeviceSynchronize();
        const double dt = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        const unsigned long long dh = obelisk_opcount_hmul()   - h0;
        const unsigned long long dg = obelisk_opcount_galois() - g0;
        const unsigned long long dc = obelisk_opcount_hconj()  - c0; (void)dc;
        cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long uh = 0, rc = 0;
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,        &uh);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &rc);
        std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
        const double G = 1024.0 * 1024.0 * 1024.0;
        const double dev_used = (t - f) / G;
        const double live     = (dev_used - rc / G) + uh / G;
        std::cout << "[table3] " << std::left << std::setw(12) << name
                  << std::right << std::setw(5) << 1
                  << std::fixed << std::setprecision(2)
                  << std::setw(9) << dt << std::setw(9) << dt
                  << std::setw(10) << live << std::setw(10) << dev_used
                  << std::setw(11) << dh << std::setw(11) << dg
                  << std::defaultfloat << "\n" << std::flush;
    }
};

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_LN2WIDE_TRACE");
    return v && std::string(v) == "1";
}
void trace(const char* tag, std::size_t L_before, std::size_t L_after) {
    if (trace_enabled()) {
        std::cout << "  [bert_ln2_wide] " << tag << "  L: " << L_before
                  << " -> " << L_after << "\n";
    }
}
void trace1(const char* tag, std::size_t L) {
    if (trace_enabled()) {
        std::cout << "  [bert_ln2_wide] " << tag << "  L=" << L << "\n";
    }
}

// ── WIDE invsqrt Chebyshev-basis init coeffs ───────────────────────────────
//   Committed in reference/data/bert_base/layer0/weights/invsqrt_cheb_basis.npz
//   (keys: coef[7] low→high, mid, half). Maps var∈[0.5,2600]→y∈[−1,1] via
//   y=(var−mid)/half, then Σ_{k=0..6} coef[k]·T_k(y). Evaluated by Clenshaw
//   (NOT monomial Horner) for CKKS conditioning safety.
constexpr double kChebCoef[7] = {
    0.05604519, -0.05911886, 0.0452585, -0.0316806,
    0.02723511, -0.01673919, 0.01495114
};
constexpr double kChebMid  = 1300.25;
constexpr double kChebHalf = 1299.75;

// ── WIDER basin [0.5, 3500] (env OBELISK_LN2WIDE_HI3500=1) ──────────────────
//   The [0.5,2600] basin is exceeded at RTE layer 9: per-token LN2 variance
//   reaches ~2928 (measured, decrypted), so y=(var−mid)/half>1 for ~0.10% of
//   tokens — OUTSIDE the deg-6 Chebyshev fit window, where the polynomial
//   extrapolates explosively → garbage 1/√var seed → Newton/Goldschmidt amplify
//   it → LN2 output blows to ~1e6 (the L9 cascade collapse). Re-fitting the SAME
//   deg-6 Clenshaw init over the wider window [0.5,3500] covers the real var
//   envelope with ~555 margin at NO extra level cost (same degree, same Clenshaw
//   path, same vscale=128 — BTS input max 2928/128=22.9 < boundary_K=25). The
//   mid-range fit is unchanged (rel-err 1e-14 over [50,1400]); the bulk of tokens
//   (var~40) sit deep inside both basins, so lower layers are unaffected.
//   Default OFF (constants above) so existing behavior is bit-identical; the
//   12-layer cascade enables it via the env flag.
constexpr double kChebCoefWide[7] = {
    0.04853647, -0.05135215, 0.03944726, -0.02765347,
    0.02384804, -0.01467331, 0.01314638
};
constexpr double kChebMidWide  = 1750.25;
constexpr double kChebHalfWide = 1749.75;

bool wide_basin_enabled() {
    const char* v = std::getenv("OBELISK_LN2WIDE_HI3500");
    return v && *v && std::string(v) != "0";
}

}  // namespace

LnDual bert_ln_wide_dual(CkksContext&               ctx,
                         Bts&                       bts,
                         Tensor                     input,
                         const std::vector<double>& gamma,
                         const std::vector<double>& beta,
                         double                     eps,
                         bool                       need_n,
                         std::size_t                out_n_target_L,
                         std::size_t                out_a_target_L,
                         bool                       need_a) {
    if (input.empty()) throw std::runtime_error("bert_ln2_wide: empty input");
    const std::size_t H = input.size();
    if (gamma.size() != H || beta.size() != H) {
        throw std::runtime_error("bert_ln2_wide: gamma/beta size != hidden");
    }

    const auto& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const double inv_H = 1.0 / static_cast<double>(H);

    const std::size_t L_in = input[0].coeff_modulus_size();
    if (L_in != 2) {
        std::cerr << "[bert_ln2_wide] WARN: expected input L=2, got L=" << L_in << "\n";
    }

    // Clenshaw init basin selection (level-free): default [0.5,2600], or the
    // wider [0.5,3500] re-fit when OBELISK_LN2WIDE_HI3500=1 (covers the L9 var
    // envelope ~2928 that overflows the narrower window). Same deg-6 / Clenshaw
    // / vscale path — only the coefficients + map (mid,half) change.
    const bool   use_wide   = wide_basin_enabled();
    const double cheb_mid    = use_wide ? kChebMidWide  : kChebMid;
    const double cheb_half   = use_wide ? kChebHalfWide : kChebHalf;
    const double* cheb_coef  = use_wide ? kChebCoefWide : kChebCoef;
    if (trace_enabled()) {
        std::cout << "  [bert_ln2_wide] basin = ["
                  << (cheb_mid - cheb_half) << "," << (cheb_mid + cheb_half)
                  << "]" << (use_wide ? " (WIDE/HI3500)" : " (default)") << "\n";
    }

    LnSeg seg; seg.begin();   // LN2-pre (mean + u)  [OBELISK_TABLE3 only]
    // ─── Step 1: S = Σ_h x_h  (free adds) ──────────────────────────────
    PhantomCiphertext S = input[0];
    for (std::size_t h = 1; h < H; ++h) add_inplace(pctx, S, input[h]);
    trace("S = Σ x", L_in, S.coeff_modulus_size());

    // u-BTS input scaling (identical to bert_ln2_l2): scale u by 1/uscale before
    // the BTS to keep |u| within the BTS boundary_K, ×uscale after (0-level).
    long uscale = 6;
    if (const char* v = std::getenv("OBELISK_LN2_USCALE")) {
        long s = std::atol(v); if (s >= 1) uscale = s;
    }
    const double inv_S = 1.0 / static_cast<double>(uscale);

    // PER-DIM uscale (identical idiom to bert_ln2_l2): u is column-packed, so
    // uscale[d] is a per-ct integer constant. Outlier dims need a larger divisor
    // than quiet dims; a scalar leaves per-dim BTS cubic-error bias. Table from
    // OBELISK_LN2_USCALE_TABLE ([768] int). Absent → scalar fallback (unchanged).
    std::vector<long> us_tab;
    // Per-layer table (OBELISK_LN2_USCALE_LAYER_TABLE) first, then the all-layer
    // table; both unset → scalar path (deployed default).
    const bool per_dim = common::ln2_uscale_layer_table(us_tab)
                         || common::ln2_uscale_table(us_tab);
    auto us_of = [&](std::size_t h) -> long {
        return per_dim ? us_tab[h] : uscale;
    };

    // ─── Step 2: ave = (1/H)·S  (true mean @ L=1 for per-dim; mean/uscale else)
    PhantomCiphertext ave = S;
    {
        const double mean_c = per_dim ? inv_H : (inv_H * inv_S);
        auto pt = common::encode_scalar(ctx, mean_c, ave.chain_index(),
                                        canonical_scale);
        multiply_plain_inplace(pctx, ave, pt);
        rescale_to_next_inplace(pctx, ave);
        ave.set_scale(canonical_scale);
    }
    trace(per_dim ? "ave = S/H (true mean)" : "ave = S/(H·uscale)",
          L_in, ave.coeff_modulus_size());

    // ─── Step 3: u_h = (x_h − mean)/uscale_h   768 ct @ L=1 ────────────
    Tensor u(H);
    for (std::size_t h = 0; h < H; ++h) {
        if (per_dim) {
            const double inv_h = 1.0 / static_cast<double>(us_tab[h]);
            u[h] = std::move(input[h]);
            {
                auto pt = common::encode_scalar(ctx, inv_h, u[h].chain_index(),
                                                canonical_scale);
                multiply_plain_inplace(pctx, u[h], pt);
                rescale_to_next_inplace(pctx, u[h]);
                u[h].set_scale(canonical_scale);
            }
            PhantomCiphertext ave_h = S;
            {
                auto pt = common::encode_scalar(ctx, inv_H * inv_h,
                                                ave_h.chain_index(), canonical_scale);
                multiply_plain_inplace(pctx, ave_h, pt);
                rescale_to_next_inplace(pctx, ave_h);
                ave_h.set_scale(canonical_scale);
            }
            sub_inplace(pctx, u[h], ave_h);
        } else {
            u[h] = std::move(input[h]);
            if (uscale > 1) {
                auto pt = common::encode_scalar(ctx, inv_S, u[h].chain_index(),
                                                canonical_scale);
                multiply_plain_inplace(pctx, u[h], pt);
                rescale_to_next_inplace(pctx, u[h]);
                u[h].set_scale(canonical_scale);
            } else {
                obelisk::primitives::modswitch_to_match_inplace(pctx, u[h], ave);
            }
            sub_inplace(pctx, u[h], ave);
        }
    }
    input.clear(); input.shrink_to_fit();   // input dead after u built — free it
    trace(per_dim ? "u = (x - mean)/uscale_h" : "u = x/uscale - ave_s",
          L_in, u[0].coeff_modulus_size());

    seg.end("LN2-pre");
    seg.begin();   // BTS#2 (the paired u-boot — the second per-layer bootstrap)
    {
        std::vector<long> us_all(H);
        for (std::size_t h = 0; h < H; ++h) us_all[h] = us_of(h);
        common::ln2_dc_subtract(ctx, u, us_all);   // OBELISK_LN2_DC_TABLE (inert if unset)
        if (common::ln2_bts2_diag_enabled())       // decrypt-only probe (OBELISK_LN2_BTS2_DIAG)
            common::ln2_bts2_diag_pre(ctx, u, us_all);
    }
    // ─── Step 4: BTS u_h (1 → 16), then unscale ×uscale_h (int-scalar, 0-level)
    if ((obelisk::primitives::bts_paired_enabled() && !(std::getenv("OBELISK_BTS_PAIRED_LN2") && std::string(std::getenv("OBELISK_BTS_PAIRED_LN2")) == "0"))  /* per-site FLB toggle (mechanism A/B 2026-07-05) */) {
        // Paired u-BTS: 768 → 384 boots (identical to bert_ln2_l2). u[h] enter at L=1.
        // The unpack ×2 is absorbed by ×(us_h/2), so us_h must be even>1 (default 6;
        // OBELISK_LN2_USCALE=10 in the deployed config). Level-free integer multiply.
        const std::size_t nPairs = H / 2;
        // OBELISK_BTS_PAIRED_STREAM=1 → one pair at a time (pack→boot→unpack→free);
        // OBELISK_BTS_PAIR_TRIM=1 → release the per-pair boot working set (churn)
        // after each pair. Identical result to the batched path (pairs independent).
        static const bool stream_pairs = [] {
            const char* v = std::getenv("OBELISK_BTS_PAIRED_STREAM");
            return v == nullptr || std::string(v) != "0";   // DEFAULT ON (deployed); =0 disables
        }();
        static const bool pair_trim = [] {
            const char* v = std::getenv("OBELISK_BTS_PAIR_TRIM");
            return v == nullptr || std::string(v) != "0";   // DEFAULT ON (deployed); =0 disables
        }();
        if (stream_pairs) {
            for (std::size_t p = 0; p < nPairs; ++p) {
                PhantomCiphertext z =
                    obelisk::primitives::pack_pair(ctx, u[2*p], u[2*p+1]);
                z.set_scale(canonical_scale);
                z = bts.apply(z);
                z.set_scale(canonical_scale);
                obelisk::primitives::unpack_pair(ctx, z, bts.galois_keys(),
                                                 u[2*p], u[2*p+1]);
                if (pair_trim) {
                    cudaDeviceSynchronize();
                    cudaMemPool_t pool;
                    cudaDeviceGetDefaultMemPool(&pool, 0);
                    cudaMemPoolTrimTo(pool, 0);
                }
            }
        } else {
            std::vector<PhantomCiphertext> Z(nPairs);
            for (std::size_t p = 0; p < nPairs; ++p)
                Z[p] = obelisk::primitives::pack_pair(ctx, u[2*p], u[2*p+1]);
            for (auto& z : Z) {
                z.set_scale(canonical_scale);
                z = bts.apply(z);
                z.set_scale(canonical_scale);
            }
            for (std::size_t p = 0; p < nPairs; ++p)
                obelisk::primitives::unpack_pair(ctx, Z[p], bts.galois_keys(),
                                                 u[2*p], u[2*p+1]);
        }
        for (std::size_t h = 0; h < H; ++h) {
            u[h].set_scale(canonical_scale);
            const long us_h = us_of(h);
            if (us_h <= 1 || (us_h % 2) != 0) {
                throw std::runtime_error(
                    "bert_ln2_wide paired u-BTS needs even OBELISK_LN2_USCALE>1 (got us_h="
                    + std::to_string(us_h) + ")");
            }
            multiply_int_scalar_inplace(pctx, u[h], static_cast<std::uint64_t>(us_h / 2));
        }
    } else {
        const bool project_u = obelisk::primitives::bts_real_project_enabled();
        for (std::size_t h = 0; h < H; ++h) {
            u[h] = bts.apply(u[h]);
            u[h].set_scale(canonical_scale);
            const long us_h = us_of(h);
            if (project_u && us_h > 1 && (us_h % 2) == 0) {
                // r + conj(r) = 2*Re(r); *2 absorbed by *(us/2) (paired-unpack arithmetic
                // without pairing — imaginary-seed strip, mechanism verification)
                obelisk::primitives::real_project_double_inplace(ctx, u[h], bts.galois_keys());
                multiply_int_scalar_inplace(pctx, u[h], static_cast<std::uint64_t>(us_h / 2));
            } else if (us_h > 1) {
                multiply_int_scalar_inplace(pctx, u[h], static_cast<std::uint64_t>(us_h));
            }
        }
    }
    trace("BTS u (×uscale_h)", 1, u[0].coeff_modulus_size());

    if (common::ln2_bts2_diag_enabled()) common::ln2_bts2_diag_post(ctx, u);
    common::ln2_dc_restore(ctx, u);
    seg.end("BTS#2");
    seg.begin();   // LN2-post (variance → invsqrt → dual final)
    // ─── Steps 5-7: variance.  Square COPIES of u at L=3, w = Σ u²,
    //     ct_var = w·(1/H) + ε. ───────────────────────────────────────
    const std::size_t L_var = 3;
    PhantomCiphertext w;
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext uh = u[h];
        while (uh.coeff_modulus_size() > L_var) mod_switch_to_next_inplace(pctx, uh);
        PhantomCiphertext sq = uh;
        PhantomCiphertext op = uh;
        multiply_inplace(pctx, sq, op);
        relinearize_inplace(pctx, sq, relin);
        rescale_to_next_inplace(pctx, sq);
        sq.set_scale(canonical_scale);
        if (h == 0) w = std::move(sq);
        else        add_inplace(pctx, w, sq);
    }
    trace("w = Σ u²", L_var, w.coeff_modulus_size());

    // var-BTS input scaling. UNLIKE the narrow block (var ≤ 6.79 < boundary_K),
    // the WIDE block targets high-var layers where per-token variance reaches
    // ~1358 — FAR outside the BTS boundary_K=25. BTSing raw var aliases through
    // the modular-reduction window and returns garbage (decrypts NEGATIVE for
    // small-var tokens → Newton x<0 → 1.5r+0.5|x|r³ diverges, the observed bug).
    // Fix mirrors the u-BTS scaling idiom: scale var by 1/vscale BEFORE the BTS
    // (folded into the 1/H multiply — level-neutral) so it sits inside boundary_K,
    // then ×vscale via int-scalar (0-level) AFTER to restore true var @ L=16.
    // var_max≈1358 ⇒ vscale=128 puts the BTS input at ≤~10.6 (≈0.42·K, same sweet
    // spot the u-BTS uses). OBELISK_LN2WIDE_VSCALE overrides.
    long vscale = 128;
    if (const char* v = std::getenv("OBELISK_LN2WIDE_VSCALE")) {
        long s = std::atol(v); if (s >= 1) vscale = s;
    }
    const double inv_V = 1.0 / static_cast<double>(vscale);

    PhantomCiphertext ct_var = w;
    {
        // ct_var = (Σu²)/(H·vscale)   (1/vscale folded into the 1/H multiply)
        auto inv_H_pt = common::encode_scalar(ctx, inv_H * inv_V, ct_var.chain_index(),
                                              canonical_scale);
        multiply_plain_inplace(pctx, ct_var, inv_H_pt);
        rescale_to_next_inplace(pctx, ct_var);
        ct_var.set_scale(canonical_scale);
    }
    trace("ct_var = w/(H·vscale)", w.coeff_modulus_size(), ct_var.coeff_modulus_size());

    // ─── Step 8: Partial BTS (scaled var)  (1 → 16), then ×vscale + ε ───
    while (ct_var.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, ct_var);
    ct_var = bts.apply(ct_var);
    ct_var.set_scale(canonical_scale);
    // restore true var: ×vscale (int-scalar, 0-level), then + ε.
    multiply_int_scalar_inplace(pctx, ct_var, static_cast<std::uint64_t>(vscale));
    {
        auto eps_pt = common::encode_scalar(ctx, eps, ct_var.chain_index(),
                                            canonical_scale);
        add_plain_inplace(pctx, ct_var, eps_pt);
    }
    trace("Partial BTS (var) + ×vscale", 1, ct_var.coeff_modulus_size());
    PhantomCiphertext ct_saved = ct_var;   // pristine var @ L=16 for Newton/Goldschmidt

    // ─── Step 9: r = WIDE invsqrt(ct_var) ──────────────────────────────
    //   9a. Clenshaw deg-6 Chebyshev init (conditioning-safe).
    //   9b. 4 Newton iters (1.5r − 0.5·var·r³, 3 lvls each).
    //   9c. 2 Goldschmidt refinement iters.
    //   A mid-invsqrt partial BTS is inserted between Newton iters to absorb the
    //   extra level cost of the deg-6 init (vs the affine init in the narrow block).

    // 9a. y = (var − mid)·(1/half)   (one pt-mult + add_plain, 1 level)
    PhantomCiphertext y = ct_var;
    {
        auto inv_half_pt = common::encode_scalar(ctx, 1.0 / cheb_half,
                                                 y.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, y, inv_half_pt);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);
        // − mid/half  (plain add at y's level)
        auto neg_mid_pt = common::encode_scalar(ctx, -cheb_mid / cheb_half,
                                                y.chain_index(), canonical_scale);
        add_plain_inplace(pctx, y, neg_mid_pt);
    }
    trace1("y = (var-mid)/half", y.coeff_modulus_size());

    // 9a. Clenshaw:  b_k = c_k + 2y·b_{k+1} − b_{k+2}  (k = 6..1), then
    //     result = c_0 + y·b_1 − b_2.   Each 2y·b_{k+1} is a ct·ct mult (1 lvl);
    //     b lives one level below y after each step so we keep a level-tracked y.
    PhantomCiphertext r;
    {
        const int deg = 6;
        // b_{k+1}, b_{k+2}; start b_{deg+1}=b_{deg+2}=0 (represented as "absent").
        PhantomCiphertext b_kp1;   // b_{k+1}
        PhantomCiphertext b_kp2;   // b_{k+2}
        bool have_kp1 = false, have_kp2 = false;

        for (int k = deg; k >= 1; --k) {
            // term = 2y · b_{k+1}  (ct·ct, 1 level) — only if b_{k+1} exists.
            PhantomCiphertext b_k;
            if (have_kp1) {
                // align a copy of y to b_{k+1}'s level
                PhantomCiphertext y_aligned = y;
                obelisk::primitives::modswitch_to_match_inplace(pctx, y_aligned, b_kp1);
                PhantomCiphertext term = b_kp1;
                multiply_inplace(pctx, term, y_aligned);
                relinearize_inplace(pctx, term, relin);
                rescale_to_next_inplace(pctx, term);
                term.set_scale(canonical_scale);
                // term *= 2  (int scalar, 0-level)
                multiply_int_scalar_inplace(pctx, term, static_cast<std::uint64_t>(2));
                // b_k = c_k + term
                b_k = term;
                auto ck_pt = common::encode_scalar(ctx, cheb_coef[k],
                                                   b_k.chain_index(), canonical_scale);
                add_plain_inplace(pctx, b_k, ck_pt);
                // b_k −= b_{k+2}  (align down to b_k's level)
                if (have_kp2) {
                    PhantomCiphertext bk2 = b_kp2;
                    obelisk::primitives::modswitch_to_match_inplace(pctx, bk2, b_k);
                    sub_inplace(pctx, b_k, bk2);
                }
            } else {
                // b_{k+1} absent ⇒ b_k = c_k (a fresh ciphertext at y's level).
                // Materialize as a constant ct by encrypting c_k into a copy of y
                // scaled to 0 then +c_k is not available cheaply; instead carry
                // the constant forward symbolically: represent b_k = c_k · (1)
                // by adding c_k to a zeroed copy of y. Simpler: at the top of the
                // recurrence (k=deg) b_{deg}=c_deg is a plain constant; defer it
                // into the next step's add. We emulate by creating a ct at y's
                // level holding c_deg via (y − y) + c_deg.
                PhantomCiphertext zero = y;
                sub_inplace(pctx, zero, y);           // zero ct at y's level
                auto ck_pt = common::encode_scalar(ctx, cheb_coef[k],
                                                   zero.chain_index(), canonical_scale);
                add_plain_inplace(pctx, zero, ck_pt);
                b_k = std::move(zero);
            }
            // shift: b_{k+2} ← b_{k+1}, b_{k+1} ← b_k
            b_kp2 = std::move(b_kp1); have_kp2 = have_kp1;
            b_kp1 = std::move(b_k);  have_kp1 = true;
        }
        // result = c_0 + y·b_1 − b_2
        PhantomCiphertext y_aligned = y;
        obelisk::primitives::modswitch_to_match_inplace(pctx, y_aligned, b_kp1);
        PhantomCiphertext term = b_kp1;            // b_1
        multiply_inplace(pctx, term, y_aligned);
        relinearize_inplace(pctx, term, relin);
        rescale_to_next_inplace(pctx, term);
        term.set_scale(canonical_scale);
        auto c0_pt = common::encode_scalar(ctx, cheb_coef[0],
                                           term.chain_index(), canonical_scale);
        add_plain_inplace(pctx, term, c0_pt);
        if (have_kp2) {
            PhantomCiphertext b2 = b_kp2;          // b_2
            obelisk::primitives::modswitch_to_match_inplace(pctx, b2, term);
            sub_inplace(pctx, term, b2);
        }
        r = std::move(term);
    }
    trace1("Clenshaw init r0", r.coeff_modulus_size());

    // 9b. Newton iters. Each costs 3 levels. Insert a mid-invsqrt BTS once the
    //     budget would drop r below ~4 (so the next iter + final mul/BTS-prep fits).
    auto align_x = [&](const PhantomCiphertext& src) {
        PhantomCiphertext x = src;
        obelisk::primitives::modswitch_align_inplace(pctx, x, r);
        return x;
    };
    for (int n = 0; n < 4; ++n) {
        // Mid-invsqrt partial BTS: if r is too low to absorb a 3-level Newton
        // iter (need ≥4 levels of headroom), bootstrap r back to L=16. r=1/√var
        // ∈ [0.027, 1.41] is small ⇒ safely within BTS boundary_K=25.
        if (r.coeff_modulus_size() < 4) {
            while (r.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, r);
            r = bts.apply(r);
            r.set_scale(canonical_scale);
            trace1("MID-INVSQRT Partial BTS (r)", r.coeff_modulus_size());
            // refresh pristine var to L=16 too (it stays at 16; ct_saved already there)
            ct_saved = ct_var;
        }
        PhantomCiphertext x_aligned = align_x(ct_saved);
        r = common::newton_iter(ctx, relin, std::move(r),
                                std::move(x_aligned), canonical_scale);
        if (trace_enabled())
            std::cout << "  [bert_ln2_wide N" << (n + 1) << "] r.L="
                      << r.coeff_modulus_size() << "\n";
    }
    trace1("after 4 Newton", r.coeff_modulus_size());

    // 9c. 2 Goldschmidt refinement iters (mirror eval_he_faithful._invsqrt_wide):
    //     yv=r; xv=var·yv; hh=0.5·yv;
    //     for 2: rr = 0.5 − xv·hh;  xv += xv·rr;  hh += hh·rr;   r = 2·hh.
    //   Per iter: rr costs 2 levels (ct·ct then pt-mult −1); the xv/hh updates
    //   cost 1 level each (parallel). ⇒ ~3 levels per iter. We BTS-restore r to
    //   L=16 first so 2 iters (~6 levels) + the final mul fit comfortably.
    {
        if (r.coeff_modulus_size() < 8) {
            while (r.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, r);
            r = bts.apply(r);
            r.set_scale(canonical_scale);
            trace1("PRE-GOLDSCHMIDT Partial BTS (r)", r.coeff_modulus_size());
            ct_saved = ct_var;
        }
        PhantomCiphertext yv = r;

        // xv = var · yv
        PhantomCiphertext xv;
        {
            PhantomCiphertext var_a = ct_saved;
            obelisk::primitives::modswitch_align_inplace(pctx, var_a, yv);
            PhantomCiphertext yv_a = yv;
            obelisk::primitives::modswitch_to_match_inplace(pctx, yv_a, var_a);
            xv = var_a;
            multiply_inplace(pctx, xv, yv_a);
            relinearize_inplace(pctx, xv, relin);
            rescale_to_next_inplace(pctx, xv);
            xv.set_scale(canonical_scale);
        }
        // hh = 0.5 · yv  (pt-mult, 1 level)
        PhantomCiphertext hh = yv;
        {
            auto half_pt = common::encode_scalar(ctx, 0.5, hh.chain_index(),
                                                 canonical_scale);
            multiply_plain_inplace(pctx, hh, half_pt);
            rescale_to_next_inplace(pctx, hh);
            hh.set_scale(canonical_scale);
        }

        for (int g = 0; g < 2; ++g) {
            // align xv & hh to the same (lower) level
            obelisk::primitives::modswitch_align_inplace(pctx, xv, hh);
            obelisk::primitives::modswitch_align_inplace(pctx, hh, xv);

            // rr = 0.5 − xv·hh    (ct·ct → 1 lvl, then ·(−1)+0.5 → 1 lvl)
            PhantomCiphertext rr = xv;
            {
                PhantomCiphertext hh_a = hh;
                obelisk::primitives::modswitch_to_match_inplace(pctx, hh_a, rr);
                multiply_inplace(pctx, rr, hh_a);
                relinearize_inplace(pctx, rr, relin);
                rescale_to_next_inplace(pctx, rr);
                rr.set_scale(canonical_scale);
                auto neg1 = common::encode_scalar(ctx, -1.0, rr.chain_index(),
                                                  canonical_scale);
                multiply_plain_inplace(pctx, rr, neg1);
                rescale_to_next_inplace(pctx, rr);
                rr.set_scale(canonical_scale);
                auto half = common::encode_scalar(ctx, 0.5, rr.chain_index(),
                                                  canonical_scale);
                add_plain_inplace(pctx, rr, half);
            }

            // xv = xv + xv·rr  (dxv = xv·rr is one level below; align xv down)
            {
                PhantomCiphertext xv_a = xv;
                PhantomCiphertext rr_a = rr;
                obelisk::primitives::modswitch_to_match_inplace(pctx, xv_a, rr_a);
                PhantomCiphertext dxv = xv_a;
                multiply_inplace(pctx, dxv, rr_a);
                relinearize_inplace(pctx, dxv, relin);
                rescale_to_next_inplace(pctx, dxv);
                dxv.set_scale(canonical_scale);
                obelisk::primitives::modswitch_to_match_inplace(pctx, xv_a, dxv);
                add_inplace(pctx, xv_a, dxv);
                xv = std::move(xv_a);
            }
            // hh = hh + hh·rr  (dh = hh·rr is one level below; align hh down)
            {
                PhantomCiphertext hh_a = hh;
                PhantomCiphertext rr_a = rr;
                obelisk::primitives::modswitch_to_match_inplace(pctx, hh_a, rr_a);
                PhantomCiphertext dh = hh_a;
                multiply_inplace(pctx, dh, rr_a);
                relinearize_inplace(pctx, dh, relin);
                rescale_to_next_inplace(pctx, dh);
                dh.set_scale(canonical_scale);
                obelisk::primitives::modswitch_to_match_inplace(pctx, hh_a, dh);
                add_inplace(pctx, hh_a, dh);
                hh = std::move(hh_a);
            }
            if (trace_enabled())
                std::cout << "  [bert_ln2_wide G" << (g + 1) << "] hh.L="
                          << hh.coeff_modulus_size() << "\n";
        }
        // r = (2/P)·hh   →  emits r/P  (see BTS(r) PRESCALE note below).
        //
        // BTS(r) PRESCALE (rbts_prescale): the Step-10 partial BTS produces the
        // FINAL r — no refinement follows it to self-correct the bootstrap's
        // value error. The FHE-MP-CNN modular-reduction approximation injects a
        // value bias that grows super-linearly (≈ cubic) with message magnitude
        // (measured ≈ −0.004 on the wide r≈0.44 message; the same mechanism that
        // gave LN1's r≈1.4 a −0.038 offset, fixed in bert_ln_l16 commit 3141eee).
        // Left uncorrected it surfaces downstream as a clean constant scale on
        // the LN output. We emit r/P just before BTS(r) by folding ×1/P into the
        // Goldschmidt output multiply (the existing ×2 becomes ×(2/P)); this is
        // effectively level-free because the drain below throws r down to L=1
        // before the BTS regardless. The magnitude is restored with a level-free
        // integer ×P after the BTS. Residual bias scales ~1/P².
        //
        // Wide basin r∈[~0.017 (var 3500), ~1.4 (var 0.5)] ⇒ max|r/P| ≈ 1.4/16 ≈
        // 0.088 ≲ 0.1. (The smallest r already carries negligible cubic bias, so
        // the ÷P there only risks the additive BTS floor — empirically P=16 keeps
        // the gate clean, matching the LN1 finding.) OBELISK_LN2_RBTS_PRESCALE
        // overrides (1 = off, → plain ×2 restored).
        std::uint64_t rbts_prescale = 16;
        if (const char* v = std::getenv("OBELISK_LN2_RBTS_PRESCALE")) {
            long s = std::atol(v); if (s >= 1) rbts_prescale = static_cast<std::uint64_t>(s);
        }
        r = hh;
        if (rbts_prescale > 1) {
            // r = (2/P)·hh  (plain mult, 1 level — free: drained away before BTS)
            auto sc_pt = common::encode_scalar(
                ctx, 2.0 / static_cast<double>(rbts_prescale),
                r.chain_index(), canonical_scale);
            multiply_plain_inplace(pctx, r, sc_pt);
            rescale_to_next_inplace(pctx, r);
            r.set_scale(canonical_scale);
        } else {
            multiply_int_scalar_inplace(pctx, r, static_cast<std::uint64_t>(2));
        }

        while (r.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, r);

        // ─── Step 10: Partial BTS (r/P)  (1 → 16), then ×P restore ─────
        r = bts.apply(r);
        r.set_scale(canonical_scale);
        // Restore magnitude: r ← r·P (level-free integer multiply). r is now the
        // unbiased 1/√(var) at L=16, consumed ONCE by BOTH n and a below.
        // ln_r_post_boot: optional real projection (restore becomes P/2) / imag probe.
        {
            const std::uint64_t restore = common::ln_r_post_boot(
                ctx, bts.galois_keys(), r, rbts_prescale, canonical_scale,
                "LN2w r post-BTS");
            if (restore > 1) {
                multiply_int_scalar_inplace(pctx, r, restore);
                r.set_scale(canonical_scale);
            }
        }
        trace("Partial BTS (r) + ×P restore", 1, r.coeff_modulus_size());
    }
    trace1("after 2 Goldschmidt (r final)", r.coeff_modulus_size());

    // ─── Step 11: dual final ────────────────────────────────────────────
    //   n_h = u_h · r            (normalized → L=15)
    //   a_h = u_h · (γ_h·r) + β_h (affine     → L=14)
    LnDual out;
    if (need_n) out.n.resize(H);
    if (need_a) out.a.resize(H);
    for (std::size_t h = 0; h < H; ++h) {
        // n_h = u_h · r  (normalized → L=15) — only if requested.
        if (need_n) {
            PhantomCiphertext u_n = u[h];
            PhantomCiphertext r_n = r;
            obelisk::primitives::modswitch_align_inplace(pctx, u_n, r_n);
            PhantomCiphertext n_h = u_n;
            multiply_inplace(pctx, n_h, r_n);
            relinearize_inplace(pctx, n_h, relin);
            rescale_to_next_inplace(pctx, n_h);
            n_h.set_scale(canonical_scale);
            while (out_n_target_L > 0 && n_h.coeff_modulus_size() > out_n_target_L)
                mod_switch_to_next_inplace(pctx, n_h);
            out.n[h] = std::move(n_h);
        }

        // n-only path (next-layer re-derive): skip the affine a — the next layer
        // re-derives a = γ⊙n + β from n after its attention, so this a is dead.
        if (!need_a) { u[h] = PhantomCiphertext(); continue; }  // free u[h] (the skipped
        // a-block's std::move released it; else u stays full-width alongside n → +peak)

        // a_h = u_h · (γ_h·r) + β_h  (affine → L=14)
        PhantomCiphertext r_h = r;
        auto gamma_pt = common::encode_scalar(ctx, gamma[h], r_h.chain_index(),
                                              canonical_scale);
        multiply_plain_inplace(pctx, r_h, gamma_pt);
        rescale_to_next_inplace(pctx, r_h);
        r_h.set_scale(canonical_scale);

        // MOVE u[h] in (last use) → frees the L=16 u tensor progressively.
        PhantomCiphertext uh = std::move(u[h]);
        obelisk::primitives::modswitch_align_inplace(pctx, uh, r_h);
        PhantomCiphertext yv = uh;
        multiply_inplace(pctx, yv, r_h);
        relinearize_inplace(pctx, yv, relin);
        rescale_to_next_inplace(pctx, yv);
        yv.set_scale(canonical_scale);
        auto beta_pt = common::encode_scalar(ctx, beta[h], yv.chain_index(),
                                             canonical_scale);
        add_plain_inplace(pctx, yv, beta_pt);
        while (out_a_target_L > 0 && yv.coeff_modulus_size() > out_a_target_L)
            mod_switch_to_next_inplace(pctx, yv);
        out.a[h] = std::move(yv);
    }
    u.clear(); u.shrink_to_fit();
    trace("y_h final", r.coeff_modulus_size(),
          need_a ? out.a[0].coeff_modulus_size() : out.n[0].coeff_modulus_size());

    seg.end("LN2-post");
    return out;
}

Tensor bert_ln_wide(CkksContext&               ctx,
                    Bts&                       bts,
                    const Tensor&              input,
                    const std::vector<double>& gamma,
                    const std::vector<double>& beta,
                    double                     eps,
                    bool                       fuse_affine) {
    LnDual d = bert_ln_wide_dual(ctx, bts, input, gamma, beta, eps,
                                 /*need_n=*/!fuse_affine);
    return fuse_affine ? std::move(d.a) : std::move(d.n);
}

}  // namespace obelisk::blocks::bert_ln2_wide

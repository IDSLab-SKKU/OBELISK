#include "bert_ln2_l2.cuh"
#include "ln_common.cuh"

#include "phantom.h"
#include "modswitch.cuh"   // primitives::modswitch_align_inplace / to_match_inplace
#include "evaluate_int_scalar.cuh"   // multiply_int_scalar_inplace (patch)
#include "complex_pairing.cuh"
#include <cuda_runtime.h>            // cudaMemPoolTrimTo (per-pair BTS churn release)

#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::blocks::bert_ln2_l2 {

namespace common = obelisk::blocks::ln_common;

// OBELISK Table-3 op-count accessors (defined in phantom-fhe-patch/evaluate.cu).
// Default visibility on the decl: this block compiles -fvisibility=hidden, and ld
// won't resolve a hidden undefined ref against the libPhantom.so definition.
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hmul();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_galois();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hconj();

namespace {

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_LN2L2_TRACE");
    return v && std::string(v) == "1";
}
void trace(const char* tag, std::size_t L_before, std::size_t L_after) {
    if (trace_enabled()) {
        std::cout << "  [bert_ln2_l2] " << tag << "  L: " << L_before
                  << " -> " << L_after << "\n";
    }
}

// LN2 segment profiler (device-synced): splits LN2 into pre / BTS#2 / post to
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
        const double dev_used = (t - f) / G;                // incl. reclaimable reservation
        const double live     = (dev_used - rc / G) + uh / G;   // LIVE footprint (fit metric)
        std::cout << "[table3] " << std::left << std::setw(12) << name
                  << std::right << std::setw(5) << 1
                  << std::fixed << std::setprecision(2)
                  << std::setw(9) << dt << std::setw(9) << dt
                  << std::setw(10) << live << std::setw(10) << dev_used
                  << std::setw(11) << dh << std::setw(11) << dg   /* galois_apply (incl. conj) */
                  << std::defaultfloat << "\n" << std::flush;
    }
};

}  // namespace

LnDual bert_ln_l2_dual(CkksContext&               ctx,
                       Bts&                       bts,
                       Tensor                     input,
                       const std::vector<double>& gamma,
                       const std::vector<double>& beta,
                       double                     eps,
                       bool                       need_n,
                       std::size_t                out_n_target_L,
                       std::size_t                out_a_target_L,
                       bool                       need_a) {
    if (input.empty()) throw std::runtime_error("bert_ln2_l2: empty input");
    const std::size_t H = input.size();
    if (gamma.size() != H || beta.size() != H) {
        throw std::runtime_error("bert_ln2_l2: gamma/beta size != hidden");
    }

    const auto& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const double canonical_scale = ctx.params().scale;
    const double inv_H = 1.0 / static_cast<double>(H);

    const std::size_t L_in = input[0].coeff_modulus_size();
    if (L_in != 2) {
        std::cerr << "[bert_ln2_l2] WARN: expected input L=2, got L=" << L_in << "\n";
    }

    LnSeg seg; seg.begin();   // LN2-pre (mean + u)
    // ─── Step 1: S = Σ_h x_h  (free adds) ──────────────────────────────
    PhantomCiphertext S = input[0];
    for (std::size_t h = 1; h < H; ++h) {
        add_inplace(pctx, S, input[h]);
    }
    trace("S = Σ x", L_in, S.coeff_modulus_size());

    // u-BTS input scaling. BERT outlier dims push |u| up to ~66, exceeding the
    // BTS boundary_K=25 → garbage for those slots. Scale u by 1/S BEFORE the BTS
    // (fold 1/S into the mean-centering — no extra level), bootstrap u/S (within
    // boundary), then ×S back via multiply_int_scalar (0-level) after. Level-neutral.
    // Default S=6: |u|/6 ≤ ~11 sits at 0.44·K (ample sin/cos margin) while the
    // ×6 noise stays small — measured sweet spot (sst2 cos 0.9753→0.99985, max
    // 2.47→0.31; S=3 too close to K, S=4 still max>0.5). OBELISK_LN2_USCALE
    // overrides (1 = off, for clean low-|u| inputs).
    long uscale = 6;
    if (const char* v = std::getenv("OBELISK_LN2_USCALE")) {
        long s = std::atol(v); if (s >= 1) uscale = s;
    }
    const double inv_S = 1.0 / static_cast<double>(uscale);

    // PER-DIM uscale (column packing → uscale[d] is a per-ct integer constant).
    // A scalar can't fit every dim: BERT outlier dims push |u| to ~62 while quiet
    // dims sit near 1, so a single divisor either underflows quiet dims' SNR or
    // leaves outlier dims in the BTS cubic-error zone → per-dim constant bias on
    // the output. The table (OBELISK_LN2_USCALE_TABLE → [768] int) is built so
    // |u_d|/uscale[d] ≤ ~4. Block math UNCHANGED; only per-ct BTS-transit
    // magnitude changes. Restore is the same int-scalar mult (per-ct constant).
    std::vector<long> us_tab;
    // Per-layer table (OBELISK_LN2_USCALE_LAYER_TABLE) first, then the all-layer
    // table; both unset → scalar path (deployed default).
    const bool per_dim = common::ln2_uscale_layer_table(us_tab)
                         || common::ln2_uscale_table(us_tab);
    auto us_of = [&](std::size_t h) -> long {
        return per_dim ? us_tab[h] : uscale;
    };

    // ─── Step 2: ave = (1/H)·S   (true mean @ L=1) ─────────────────────
    // Per-dim path keeps the TRUE mean here (no uscale folded in) and applies
    // the per-dim 1/uscale[d] inside the Step-3 loop (mean term scaled per ct).
    // Scalar path folds 1/uscale into the mean (ave = mean/uscale) as before.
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
            // u_h = x_h·(1/us_h) − mean·(1/us_h) = (x_h − mean)/us_h.
            // mean (ave) is at L=1; scale a copy down per dim via int divide ↛
            // instead encode 1/us_h and multiply (mean·1/us_h costs one rescale
            // L=1→L=0). To keep u at L=1 we form ave_h = S·(inv_H/us_h) directly
            // from S @ L=2 (one rescale → L=1), matching u_h's level.
            const double inv_h = 1.0 / static_cast<double>(us_tab[h]);
            // u_h = x_h / us_h  (L=2 → L=1)
            u[h] = std::move(input[h]);
            {
                auto pt = common::encode_scalar(ctx, inv_h, u[h].chain_index(),
                                                canonical_scale);
                multiply_plain_inplace(pctx, u[h], pt);
                rescale_to_next_inplace(pctx, u[h]);
                u[h].set_scale(canonical_scale);
            }
            // ave_h = S · (inv_H / us_h)  (L=2 → L=1), then u_h -= ave_h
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
        // Paired u-BTS: 768 → 384 boots. u[h] enter at L=1 (uniform), same as the
        // plain path's bts.apply input. The unpack ×2 is absorbed by ×(us_h/2),
        // so us_h must be even > 1 (standard OBELISK_LN2_USCALE=10).
        const std::size_t nPairs = H / 2;
        // OBELISK_BTS_PAIRED_STREAM=1 → one pair at a time (pack→boot→unpack→free),
        // so only ONE paired ct is resident instead of all nPairs at L16. Pairs are
        // independent ⇒ byte-identical. Matches the bts_attn paired streaming path.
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
                    "bert_ln2_l2 paired u-BTS needs even OBELISK_LN2_USCALE>1 (got us_h="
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
    // ─── Steps 5-7: variance.  Square COPIES of u at L=3 (keep u@16 for the
    //     final mul), w = Σ u², ct_var = w·(1/H) + ε. ───────────────────
    const std::size_t L_var = 3;
    PhantomCiphertext w;
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext uh = u[h];
        while (uh.coeff_modulus_size() > L_var) {
            mod_switch_to_next_inplace(pctx, uh);
        }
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

    // OBELISK_LN2_VAR_PRESCALE=P (accuracy correction, default 1 = off). The
    // var boot below has no prescale, so its input DC (the slot mean of var, ~5 at
    // layer 0) is shrunk by K·DC³ (K = (2π/32)²/6) on every token: −0.8 at layer 0,
    // i.e. r ~9% too large. Booting var/P cuts that to K·DC³/P². 1/P folds into the
    // existing 1/H and ε constants; the ×P restore is an integer multiply (no level).
    static const long var_prescale = [] {
        const char* v = std::getenv("OBELISK_LN2_VAR_PRESCALE");
        const long p = v ? std::atol(v) : 1;
        return p >= 1 ? p : 1L;
    }();
    const double inv_vp = 1.0 / static_cast<double>(var_prescale);
    PhantomCiphertext ct_var = w;
    {
        auto inv_H_pt = common::encode_scalar(ctx, inv_H * inv_vp, ct_var.chain_index(),
                                              canonical_scale);
        multiply_plain_inplace(pctx, ct_var, inv_H_pt);
        rescale_to_next_inplace(pctx, ct_var);
        ct_var.set_scale(canonical_scale);
        auto eps_pt = common::encode_scalar(ctx, eps * inv_vp, ct_var.chain_index(),
                                            canonical_scale);
        add_plain_inplace(pctx, ct_var, eps_pt);
    }
    trace("ct_var = w/H + ε", w.coeff_modulus_size(), ct_var.coeff_modulus_size());

    // ─── Step 8: Partial BTS (var)  (1 → 16) ───────────────────────────
    while (ct_var.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, ct_var);
    }
    ct_var = bts.apply(ct_var);
    ct_var.set_scale(canonical_scale);
    if (var_prescale > 1) {
        multiply_int_scalar_inplace(pctx, ct_var, static_cast<std::uint64_t>(var_prescale));
        ct_var.set_scale(canonical_scale);
    }
    trace("Partial BTS (var)", 1, ct_var.coeff_modulus_size());
    const PhantomCiphertext ct_saved = ct_var;

    // ─── Step 9: r = invsqrt(ct_var)  affine init + 4 Newton  (16 → 1) ──
    PhantomCiphertext r;
    {
        // Affine invsqrt init r₀ ≈ a·var + b over the LN2 per-token variance
        // range [0.96, 6.79] (measured, bert_base/layer0). MINIMAX fit (minimizes
        // worst-case init |err| → 0.143 vs the LSQ 0.206) for the best max|e|.
        // NOTE: in plaintext 4 Newton converges to ~1e-9 from either fit, so the
        // init mainly guards the convergence basin; the residual HE max|e| is
        // dominated by BTS + low-level (L=3) variance noise, not the init.
        const double a = -7.92773395e-02;
        const double b =  9.54062532e-01;
        r = ct_var;
        auto a_pt = common::encode_scalar(ctx, a, r.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, r, a_pt);
        rescale_to_next_inplace(pctx, r);
        r.set_scale(canonical_scale);
        auto b_pt = common::encode_scalar(ctx, b, r.chain_index(), canonical_scale);
        add_plain_inplace(pctx, r, b_pt);
    }
    trace("init r₀", ct_saved.coeff_modulus_size(), r.coeff_modulus_size());

    // BTS(r) PRESCALE (kRbtsPrescale): the Step-10 partial BTS produces the
    // FINAL r — no Newton follows it to self-correct the bootstrap's value
    // error. The FHE-MP-CNN modular-reduction approximation injects a value
    // bias that grows super-linearly (≈ cubic) with message magnitude; left
    // uncorrected it surfaces downstream as a clean constant multiplicative
    // scale on the LN output (the same mechanism fixed for LN1 in bert_ln_l16,
    // commit 3141eee). To remove it we emit r/P just before BTS(r) — the ×1/P
    // is folded into the LAST Newton's two constants (out_scale=1/P, zero extra
    // level) so the bootstrap sees a P× smaller message (cubic error ↓ ~P³);
    // the magnitude is restored with a level-free integer ×P after the BTS.
    // Residual bias scales ~1/P². Narrow basin r∈[~0.29,1.02] (var∈[0.96,12]),
    // so max|r/P| ≈ 1.02/16 ≈ 0.064 ≲ 0.1 — comfortably inside the BTS noise
    // floor. OBELISK_LN2_RBTS_PRESCALE overrides (1 = off).
    std::uint64_t rbts_prescale = 16;
    if (const char* v = std::getenv("OBELISK_LN2_RBTS_PRESCALE")) {
        long s = std::atol(v); if (s >= 1) rbts_prescale = static_cast<std::uint64_t>(s);
    }
    for (int n = 0; n < 4; ++n) {
        PhantomCiphertext x_aligned = ct_saved;
        obelisk::primitives::modswitch_align_inplace(pctx, x_aligned, r);
        const double out_scale =
            (n == 3) ? (1.0 / static_cast<double>(rbts_prescale)) : 1.0;
        r = common::newton_iter(ctx, relin, std::move(r),
                                std::move(x_aligned), canonical_scale, out_scale);
        if (trace_enabled()) {
            std::cout << "  [bert_ln2_l2 N" << (n + 1) << "] r.L = "
                      << r.coeff_modulus_size() << "\n";
        }
    }
    trace("invsqrt (init+4N, last ×1/P)", 16, r.coeff_modulus_size());

    while (r.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, r);
    }

    // ─── Step 10: Partial BTS (r/P)  (1 → 16), then ×P restore ─────────
    r = bts.apply(r);
    r.set_scale(canonical_scale);
    // Restore magnitude: r ← r·P (level-free integer multiply). r is now the
    // unbiased 1/√(var) at L=16, consumed ONCE here by BOTH n and a below.
    // ln_r_post_boot: optional real projection (restore becomes P/2) / imag probe.
    {
        const std::uint64_t restore = common::ln_r_post_boot(
            ctx, bts.galois_keys(), r, rbts_prescale, canonical_scale, "LN2 r post-BTS");
        if (restore > 1) {
            multiply_int_scalar_inplace(pctx, r, restore);
            r.set_scale(canonical_scale);
        }
    }
    trace("Partial BTS (r) + ×P restore", 1, r.coeff_modulus_size());

    // ─── Step 11: dual final ────────────────────────────────────────────
    //   n_h = u_h · r            (normalized, one  mult: 16 → 15)
    //   a_h = u_h · (γ_h·r) + β_h (affine,     two mults: 16 → 14)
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

        // n-only cascade path: skip the affine a entirely (the residual add
        // re-derives a = γ⊙n + β from n). This is the "no dual output" mode.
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

        PhantomCiphertext y = uh;
        multiply_inplace(pctx, y, r_h);
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(canonical_scale);

        auto beta_pt = common::encode_scalar(ctx, beta[h], y.chain_index(),
                                             canonical_scale);
        add_plain_inplace(pctx, y, beta_pt);
        while (out_a_target_L > 0 && y.coeff_modulus_size() > out_a_target_L)
            mod_switch_to_next_inplace(pctx, y);
        out.a[h] = std::move(y);
    }
    u.clear(); u.shrink_to_fit();
    trace("y_h final", r.coeff_modulus_size(),
          need_a ? out.a[0].coeff_modulus_size() : out.n[0].coeff_modulus_size());
    seg.end("LN2-post");

    return out;
}

Tensor bert_ln_l2(CkksContext&               ctx,
                  Bts&                       bts,
                  Tensor                     input,
                  const std::vector<double>& gamma,
                  const std::vector<double>& beta,
                  double                     eps,
                  bool                       fuse_affine) {
    // Only the requested output is built: fuse_affine→.a (skip .n), else→.n.
    LnDual d = bert_ln_l2_dual(ctx, bts, std::move(input), gamma, beta, eps,
                               /*need_n=*/!fuse_affine);
    return fuse_affine ? std::move(d.a) : std::move(d.n);
}

}  // namespace obelisk::blocks::bert_ln2_l2

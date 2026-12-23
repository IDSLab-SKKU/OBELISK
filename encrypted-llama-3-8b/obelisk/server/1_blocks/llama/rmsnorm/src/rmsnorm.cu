// rmsnorm — LLaMA-3 RMSNorm (prescaled invsqrt; gamma + √S folded downstream).
//
//   meansq (square + cross-hidden ct-sum, 1/H·prescale folded into the meansq
//   pt-mult) → eps-shifted prescaled invsqrt (deg-6 Chebyshev-basis Clenshaw
//   init + Goldschmidt refinement, NO internal BTS in v1) → in-place transform
//   out_h = x_h · r_pre.
//
// The invsqrt is evaluated in the PRESCALED domain S·m and fits the EPS-SHIFTED
// target 1/sqrt(t + S·eps) (t = S·m), so the poly input stays in the Chebyshev
// basin while the value approximated is eps-inclusive; the Goldschmidt operand
// ct_x = ct_m + S·eps converges to 1/sqrt(S·(m+eps)) exactly. Constants:
// c_pre = S/H, √S = 256.
//
// CONSUMING input contract: `input` is taken by value. x_h is used (a) once via
// a transient copy for the square and (b) moved into the final multiply, so the
// tensor is never duplicated at high level and is destroyed by the call.

#include "rmsnorm.cuh"

#include "phantom.h"
#include "bts.cuh"                  // obelisk::Bts (optional norm-internal BTS)
#include "encode_scalar.cuh"        // primitives::encode_scalar
#include "leveled_arith.cuh"        // primitives::square_with_relin
#include "modswitch.cuh"            // primitives::modswitch_{align,to_match}_inplace
#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (0-level ×2)
#include "npy.cuh"                  // io::load_npy_f64_1d

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::blocks::rmsnorm {

namespace {

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_RMSNORM_TRACE");
    return v && std::string(v) == "1";
}

// OBELISK_RMSNORM_DIAG=1 → decrypt the invsqrt input ct_m (=S·m) and report its
// bulk range vs the calibrated basin [mid−half, mid+half], plus the worst
// (sq,b) slot. Pinpoints which norm call (rmsnorm1 entry vs rmsnorm2 mid-layer)
// sees an out-of-basin value in the HE cascade — the L25 divergence hunt.
bool diag_enabled() {
    const char* v = std::getenv("OBELISK_RMSNORM_DIAG");
    return v && *v && std::string(v) != "0";
}
void diag_meansq(CkksContext& ctx, const char* label, const PhantomCiphertext& ct_m,
                 double mid, double half, std::size_t batch) {
    if (!diag_enabled()) return;
    PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct_m, pt);
    std::vector<double> sl; ctx.encoder().decode(ctx.context(), pt, sl);
    const std::size_t B = (batch > 0 ? batch : 0);
    const double lo = mid - half, hi = mid + half;
    double bmn = 0, bmx = 0, smn = 0, smx = 0, worst = 0; std::size_t wslot = 0;
    bool fb = true, fs = true; std::size_t n_over = 0, n_under = 0;
    for (std::size_t s = 0; s < sl.size(); ++s) {
        const double v = sl[s];
        if (s < B) { if (fs){smn=smx=v;fs=false;} smn=std::min(smn,v); smx=std::max(smx,v); }
        else {
            if (fb){bmn=bmx=v;fb=false;} bmn=std::min(bmn,v); bmx=std::max(bmx,v);
            if (v > hi) ++n_over;  if (v < lo) ++n_under;
            if (std::abs(v) > worst) { worst = std::abs(v); wslot = s; }
        }
    }
    std::cout << "  [rmsnorm-DIAG] " << label << "  basin=[" << lo << "," << hi << "]"
              << "  bulk S·m=[" << std::scientific << std::setprecision(3) << bmn
              << "," << bmx << "]  over_hi=" << n_over << " under_lo=" << n_under
              << "  worst|S·m|=" << worst << " (=" << std::fixed << std::setprecision(2)
              << (worst / hi) << "× hi) @ sq=" << (B ? wslot / B : 0)
              << " b=" << (B ? wslot % B : 0)
              << "  sink S·m=[" << std::scientific << smn << "," << smx << "]"
              << std::defaultfloat << "\n" << std::flush;
}

bool internal_bts_enabled() {
    const char* v = std::getenv("OBELISK_RMSNORM_INTERNAL_BTS");
    return v && *v && std::string(v) != "0";
}
// Low-entry mode (OBELISK_RMSNORM_LOWENTRY=1, default OFF): accept L_in as low as
// 12 by inserting a single-ct partial BTS MID-invsqrt (after the Clenshaw init,
// before Goldschmidt). Mirrors internal_bts_enabled()'s env-parse style.
bool lowentry_enabled() {
    const char* v = std::getenv("OBELISK_RMSNORM_LOWENTRY");
    return v && *v && std::string(v) != "0";
}
// Front-boot mode (OBELISK_RMSNORM_FRONT_BOOT=1, default OFF): boot the SINGLE
// ct_m (= S·m, prescaled mean-square) right after Step 3, BEFORE the Clenshaw
// invsqrt, so the WHOLE invsqrt (Clenshaw + Goldschmidt) runs at the ceiling and
// L_in can drop to the square+prescale floor (=3). x is never lifted → L_out =
// L_in − 1 (final ×r only). Auto-scoped: engages only when L_in is below the
// default level_cost floor, so the SAME env is safe to set globally (a deep-fed
// rmsnorm2 ignores it). Sibling of lowentry (which boots r0 MID-invsqrt); the two
// are mutually exclusive — front-boot lifts the operand, lowentry lifts the init.
bool front_boot_enabled() {
    const char* v = std::getenv("OBELISK_RMSNORM_FRONT_BOOT");
    return v && *v && std::string(v) != "0";
}
// Attention-sink clamp (OBELISK_RMSNORM_SINK_CLAMP=1, default OFF). The massive-
// activation sink token (seq position 0) has mean(x²) far above the invsqrt basin,
// so the deg-6 poly explodes there. Position 0 is a KNOWN slot range [0,batch), so
// force its prescaled meansq S·m to the basin edge `hi=mid+half` via a plaintext
// mask (fold (1−m0) into the Step-3 prescale, then add hi·m0) — level-free, no
// value comparison. batch from OBELISK_RMSNORM_SINK_BATCH (seq-0 slots = [0,batch)).
bool sink_clamp_enabled() {
    const char* v = std::getenv("OBELISK_RMSNORM_SINK_CLAMP");
    return v && *v && std::string(v) != "0";
}
std::size_t sink_clamp_batch() {
    const char* v = std::getenv("OBELISK_RMSNORM_SINK_BATCH");
    return (v && *v) ? static_cast<std::size_t>(std::atol(v)) : 0;
}
// Per-position prescale for the sink (OBELISK_RMSNORM_SINK_S0, per-layer). At seq-0
// slots use prescale S_0 (small) instead of the bulk S, so S_0·mean_sink lands IN
// the invsqrt basin → CORRECT r (not the clamp's over-scaled edge value). The √S
// downstream fold then over-scales pos0 by √(S/S_0), undone by a ×√(S_0/S) mask on
// r post-BTS. S_0=0 (unset) → the clamp block is a no-op (uniform prescale).
double sink_s0() {
    const char* v = std::getenv("OBELISK_RMSNORM_SINK_S0");
    return (v && *v) ? std::atof(v) : 0.0;
}
void trace(const char* tag, std::size_t L) {
    if (trace_enabled())
        std::cout << "  [rmsnorm] " << tag << "  L=" << L << "\n";
}

}  // namespace

RmsnormCoeffs load_rmsnorm_coeffs(const std::string& path) {
    std::vector<double> d;
    try {
        d = obelisk::io::load_npy_f64_1d(path);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("rmsnorm: cannot load coeffs from ") +
                                 path + ": " + e.what());
    }
    // Layout: [prescale, eps, mid, half, coef_0 ... coef_deg].
    if (d.size() < 5) {
        throw std::runtime_error(
            "rmsnorm: coeff file too short (" + std::to_string(d.size()) +
            " < 5; need [prescale, eps, mid, half, coef...])");
    }
    RmsnormCoeffs c;
    c.prescale = d[0];
    c.eps      = d[1];
    c.mid      = d[2];
    c.half     = d[3];
    c.coef.assign(d.begin() + 4, d.end());
    if (c.prescale <= 0.0 || c.half == 0.0) {
        throw std::runtime_error("rmsnorm: invalid coeff metadata (prescale<=0 or half==0)");
    }
    return c;
}

RmsnormCoeffs load_rmsnorm_coeffs() {
    const char* env = std::getenv("OBELISK_RMSNORM_COEFFS");
    return load_rmsnorm_coeffs(std::string((env && *env) ? env : kRmsnormCoeffsPath));
}

Tensor rmsnorm(CkksContext&         ctx,
               Tensor               input,
               const RmsnormCoeffs& coeffs,
               int                  gs_iters,
               Bts*                 bts) {
    if (input.empty()) throw std::runtime_error("rmsnorm: empty input");

    // Env override for the Goldschmidt refinement count (spec knob).
    if (const char* v = std::getenv("OBELISK_RMSNORM_GS_ITERS")) {
        int g = std::atoi(v);
        if (g >= 1) gs_iters = g;
    }
    if (gs_iters < 1) gs_iters = 1;

    const std::size_t H = input.size();
    const auto&  pctx  = ctx.context();
    const auto&  relin = ctx.relin_key();
    const double cscale = ctx.params().scale;

    const double S      = coeffs.prescale;
    const double eps    = coeffs.eps;
    const double S_eps  = S * eps;
    const double c_pre  = S / static_cast<double>(H);   // (1/H)·S composite constant
    const double mid    = coeffs.mid;
    const double half   = coeffs.half;
    if (coeffs.coef.size() < 2) throw std::runtime_error("rmsnorm: need ≥2 coeffs");
    const int deg = static_cast<int>(coeffs.coef.size()) - 1;

    // Low-entry mode (default OFF): single-ct partial BTS mid-invsqrt refunds the
    // Clenshaw levels so the whole invsqrt fits from a much lower L_in (=12).
    const bool lowentry = lowentry_enabled();

    // ── Level budget check (no silent underflow) ────────────────────────────
    // Default (gs_iters=1) consumes 14 levels; each extra GS iter costs 3 more.
    const std::size_t L_in = input[0].coeff_modulus_size();
    for (std::size_t h = 1; h < H; ++h) {
        if (input[h].coeff_modulus_size() != L_in) {
            throw std::runtime_error(
                "rmsnorm: input ct level mismatch at h=" + std::to_string(h) +
                " (" + std::to_string(input[h].coeff_modulus_size()) +
                " vs " + std::to_string(L_in) + ")");
        }
    }
    // Front-boot auto-scope: engage only when L_in is below the lowentry/default
    // floor (4 + deg), so the SAME env is a no-op at normal entry (a rmsnorm2 fed
    // high by BOOT#3 ignores it). Mutually exclusive with lowentry (front-boot
    // lifts the operand ct_m; lowentry lifts the Clenshaw init r0).
    const bool front_boot =
        front_boot_enabled() && L_in < static_cast<std::size_t>(4 + deg);
    const bool lowentry_eff = lowentry && !front_boot;
    if (front_boot) {
        if (bts == nullptr)
            throw std::runtime_error(
                "rmsnorm: OBELISK_RMSNORM_FRONT_BOOT=1 but no Bts engine passed "
                "(the ct_m front-boot needs a constructed Bts; pass &bts)");
        // Floor: square (L_in→L_in−1) + Step-3 prescale rescale (→L_in−2) must
        // leave ct_m at ≥1 prime to feed the single-ct partial BTS → L_in ≥ 3.
        if (L_in < 3)
            throw std::runtime_error(
                "rmsnorm: FRONT_BOOT needs L_in ≥ 3 (got " + std::to_string(L_in) + ")");
    }
    // Boot-range guard for the ct_m front-boot: ct_m = S·m spans the invsqrt basin
    // [lo, hi] (hi = mid + half). The bootstrap input magnitude must stay ≤
    // boundary_K (default_preset = 25), else the mod-poly approximation diverges
    // (verified: layer-1 basin hi = 39.2 > 25 blew up to |max| 2.7e45). So pre-scale
    // ct_m by 1/D (D = smallest pow-2 with hi/D ≤ K) BEFORE the boot — folded FREE
    // into Step-3's prescale (no extra level) — then ×D AFTER the boot (at the
    // ceiling, integer scalar, no level) to recover S·m. D = 1 (no-op) for the many
    // layers whose basin already fits. K overridable via OBELISK_RMSNORM_FRONT_BOOT_K.
    double fb_D = 1.0;
    if (front_boot) {
        // Target boot input K: the bootstrap is only ACCURATE for inputs well below
        // its boundary_K (=25) — verified on layer-1 (basin hi 39.2): booting ct_m/D
        // at ≤17 gives cos 0.645 (garbage that the cascade amplifies to 1e45), while
        // ≤4.9 gives 0.9998 and ≤2.45 gives 0.99999. So target ≤~4 (not the 25 hard
        // limit): D = smallest pow-2 with hi/D ≤ 4. Overridable via
        // OBELISK_RMSNORM_FRONT_BOOT_K. (This was the FRONT_BOOT cascade divergence.)
        double K = 4.0;
        if (const char* v = std::getenv("OBELISK_RMSNORM_FRONT_BOOT_K")) {
            double kv = std::atof(v); if (kv > 0.0) K = kv;
        }
        const double hi = mid + half;   // basin high edge in the prescaled (S·m) domain
        while (hi / fb_D > K) fb_D *= 2.0;
        if (trace_enabled() || front_boot)
            std::cout << "  [rmsnorm] front-boot range guard: basin hi=" << hi
                      << " K=" << K << " → D=" << fb_D
                      << " (ct_m/D ≤ K before boot, ×D after)\n";
    }
    const std::size_t level_cost =
        kRmsnormLevelCost + 3u * static_cast<std::size_t>(gs_iters - 1);
    if (lowentry_eff) {
        // Low-entry level ledger. The mid-invsqrt BTS boosts the Clenshaw init r0
        // back to stream-top, so the single-ct invsqrt underflows ONLY if either
        //   (a) the pre-BTS chain [square 1 + ct_m pt-mult 1 + y pt-mult 1 +
        //       Clenshaw deg] cannot leave r0 at ≥1 prime to feed the boot, or
        //   (b) the post-BTS Goldschmidt (which then runs at ct_x's level L_in−2:
        //       setup 1 + 3·gs_iters) cannot leave r at ≥1 prime for the final
        //       norm-internal r-boot.
        // The H-wide tensor still pays only the final multiply (L_out = L_in−1),
        // exactly like the norm-internal-BTS path. The mid-BTS needs a Bts engine.
        if (bts == nullptr) {
            throw std::runtime_error(
                "rmsnorm: OBELISK_RMSNORM_LOWENTRY=1 but no Bts engine passed "
                "(the mid-invsqrt partial BTS needs a constructed Bts; pass &bts)");
        }
        const std::size_t pre_bts_req  = 3u + static_cast<std::size_t>(deg) + 1u;  // r0 ≥1
        const std::size_t post_bts_req = 2u + 1u +
            3u * static_cast<std::size_t>(gs_iters) + 1u;                          // r ≥1
        const std::size_t lowentry_req =
            (pre_bts_req > post_bts_req) ? pre_bts_req : post_bts_req;
        if (L_in < lowentry_req) {
            throw std::runtime_error(
                "rmsnorm: OBELISK_RMSNORM_LOWENTRY L_in=" + std::to_string(L_in) +
                " below reduced requirement " + std::to_string(lowentry_req) +
                " (mid-invsqrt BTS refunds the Clenshaw levels but the single-ct "
                "invsqrt still needs L_in ≥ " + std::to_string(lowentry_req) +
                " for deg=" + std::to_string(deg) + ", gs_iters=" +
                std::to_string(gs_iters) + ")");
        }
    } else if (!front_boot && L_in < level_cost + 1) {
        throw std::runtime_error(
            "rmsnorm: L_in=" + std::to_string(L_in) + " cannot fund " +
            std::to_string(level_cost) + " levels + 1 output prime for gs_iters=" +
            std::to_string(gs_iters) + " (need L_in ≥ " +
            std::to_string(level_cost + 1) + ")");
    }
    if (trace_enabled()) {
        std::cout << "  [rmsnorm] H=" << H << " L_in=" << L_in
                  << " S=" << S << " eps=" << eps << " c_pre=" << c_pre
                  << " deg=" << deg << " gs_iters=" << gs_iters
                  << " level_cost=" << level_cost
                  << " lowentry=" << (lowentry_eff ? 1 : 0)
                  << " front_boot=" << (front_boot ? 1 : 0) << "\n";
    }

    // ── Step 1: w = Σ_h x_h²  (transient square of a COPY; x_h kept at L_in) ─
    // Column packing → each hidden dim is its own ct, so the cross-hidden mean
    // square is a plain ct-sum over the H squared cts (no rotation).
    PhantomCiphertext w;
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext sq = input[h];                 // copy @ L_in
        obelisk::primitives::square_with_relin(pctx, relin, sq, cscale);  // L_in-1
        if (h == 0) w = std::move(sq);
        else        add_inplace(pctx, w, sq);
    }
    trace("w = Σ x²", w.coeff_modulus_size());

    // ── Step 3: ct_m = c_pre · w  (= S·m; folds 1/H mean + S prescale) ──────
    PhantomCiphertext ct_m = std::move(w);
    if (sink_clamp_enabled() && sink_clamp_batch() > 0 && sink_s0() > 0.0) {
        // Per-position prescale: bulk uses c_pre=S/H; seq-0 slots [0,batch) use
        // c_pre·(S_0/S)=S_0/H so S_0·mean_sink lands IN the invsqrt basin (correct r,
        // not the clamp's over-scaled edge). The √S over-scale is undone on r post-BTS.
        const std::size_t batch = sink_clamp_batch();
        const std::size_t slots = ctx.params().sparse_slots;
        // Front-boot range guard: fold 1/D into the prescale so ct_m = (S/D)·m ≤ K
        // before the boot (FREE — same multiply_plain+rescale). Recovered by ×D after.
        const double      fbg = 1.0 / fb_D;
        const double      c_pre_sink = fbg * sink_s0() / static_cast<double>(H);
        std::vector<double> pre(slots, fbg * c_pre);
        for (std::size_t s = 0; s < batch && s < slots; ++s) pre[s] = c_pre_sink;
        PhantomPlaintext pt;
        ctx.encoder().encode(pctx, pre, cscale, pt, ct_m.chain_index());
        multiply_plain_inplace(pctx, ct_m, pt);
        rescale_to_next_inplace(pctx, ct_m);
        ct_m.set_scale(cscale);
    } else {
        auto pt = obelisk::primitives::encode_scalar(ctx, c_pre / fb_D, ct_m.chain_index(), cscale);
        multiply_plain_inplace(pctx, ct_m, pt);
        rescale_to_next_inplace(pctx, ct_m);
        ct_m.set_scale(cscale);
    }
    trace("ct_m = c_pre·w (=S·m)", ct_m.coeff_modulus_size());

    // ── Front-boot (OPT-IN: OBELISK_RMSNORM_FRONT_BOOT, auto-scoped) ─────────
    // Lift the SINGLE ct_m (= S·m) to stream-top BEFORE deriving ct_x / y, so the
    // whole invsqrt (Clenshaw init + Goldschmidt) runs at the ceiling regardless of
    // L_in. MUST run AFTER the Step-3 sink prescale (the seq-0 sink is now mapped
    // into the basin → bounded boot input; a raw pre-prescale sink ≈ H·33 would
    // exceed the boot range). x is untouched → L_out = L_in − 1. Same recipe as the
    // norm-internal / lowentry single-ct boots: drop to 1, apply, snap scale. ct_x
    // and y below are derived from the boosted ct_m, so they inherit the ceiling.
    if (front_boot) {
        while (ct_m.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, ct_m);
        // DIAG (B=2): decrypt ct_m before and after the boot and report the slot
        // mean and the boot error, to size the bootstrap's DC shrink on this one ct.
        std::vector<double> fb_pre;
        if (diag_enabled()) {
            PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            sk.decrypt(pctx, ct_m, pt); ctx.encoder().decode(pctx, pt, fb_pre);
        }
        // DC correction of this boot. The bootstrap shrinks the slot mean m of its input by K·m^3
        // (measured on layer 1: m = 0.709 in ct_m/D units, shift −2.29e-3 = the model, i.e. −0.037 in S·m;
        // 4% of the smallest bulk S·m). OBELISK_RMSNORM_FRONT_BOOT_DC = the layer's mean of S·m over all
        // slots from training prompts (the harness sets it per layer): subtract it/D before the boot and add
        // it back after, so the boot sees a near-zero mean. Plaintext adds, no level.
        double fb_c = 0.0;
        if (const char* v = std::getenv("OBELISK_RMSNORM_FRONT_BOOT_DC")) fb_c = std::atof(v) / fb_D;
        if (fb_c != 0.0) {
            auto pt = obelisk::primitives::encode_scalar(ctx, -fb_c, ct_m.chain_index(), ct_m.scale());
            add_plain_inplace(pctx, ct_m, pt);
            if (!fb_pre.empty()) for (auto& v : fb_pre) v -= fb_c;
        }
        const auto tb = std::chrono::system_clock::now();
        ct_m = bts->apply(ct_m);
        ct_m.set_scale(cscale);
        if (fb_c != 0.0) {
            auto pt = obelisk::primitives::encode_scalar(ctx, fb_c, ct_m.chain_index(), cscale);
            add_plain_inplace(pctx, ct_m, pt);
            if (!fb_pre.empty()) for (auto& v : fb_pre) v += fb_c;
        }
        if (!fb_pre.empty()) {
            PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            std::vector<double> post; sk.decrypt(pctx, ct_m, pt); ctx.encoder().decode(pctx, pt, post);
            double m_pre = 0, m_post = 0, emax = 0, erms = 0;
            const std::size_t n = std::min(fb_pre.size(), post.size());
            for (std::size_t i = 0; i < n; ++i) {
                m_pre += fb_pre[i]; m_post += post[i];
                const double e = post[i] - fb_pre[i]; emax = std::max(emax, std::abs(e)); erms += e * e;
            }
            m_pre /= (double)n; m_post /= (double)n; erms = std::sqrt(erms / (double)n);
            const double Kdc = (2.0 * M_PI / 32.0) * (2.0 * M_PI / 32.0) / 6.0;
            std::cout << "  [rmsnorm-DIAG] front-boot ct_m (=S·m/D): slot mean pre=" << std::scientific
                      << std::setprecision(4) << m_pre << " post=" << m_post << " shift=" << (m_post - m_pre)
                      << " (K·m^3 model " << -Kdc * m_pre * m_pre * m_pre << ")  err max=" << emax
                      << " rms=" << erms << "  (×D=" << fb_D << " in S·m units)  DC c=" << fb_c << std::defaultfloat << "\n";
        }
        // ×D (integer scalar, 0-level) to undo the pre-boot 1/D range fold → ct_m = S·m.
        if (fb_D > 1.0)
            multiply_int_scalar_inplace(pctx, ct_m, static_cast<std::uint64_t>(fb_D + 0.5));
        const double dt_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::system_clock::now() - tb).count();
        if (trace_enabled() || front_boot_enabled())
            std::cout << "  [rmsnorm] front-boot ct_m: 1 ct  1 → "
                      << ct_m.coeff_modulus_size() << "  (D=" << fb_D << ", " << dt_ms << " ms)\n";
    }

    // Divergence diagnostic (OBELISK_RMSNORM_DIAG): the actual HE invsqrt input.
    // Label by L_in — rmsnorm1 (layer entry) runs at a HIGHER level than rmsnorm2
    // (mid-layer, post-attention), so the level disambiguates the two calls.
    {
        std::string dlab = "invsqrt-input L_in=" + std::to_string(L_in);
        diag_meansq(ctx, dlab.c_str(), ct_m, mid, half, sink_clamp_batch());
    }

    // ── Step 4: ct_x = ct_m + S·eps  (Goldschmidt operand; free add_plain) ──
    PhantomCiphertext ct_x = ct_m;
    {
        auto pt = obelisk::primitives::encode_scalar(ctx, S_eps, ct_x.chain_index(), cscale);
        add_plain_inplace(pctx, ct_x, pt);
    }
    trace("ct_x = ct_m + S·eps", ct_x.coeff_modulus_size());

    // ── Step 5: y = (ct_m − mid)/half   (basin map → [-1,1]) ────────────────
    PhantomCiphertext y = std::move(ct_m);
    {
        auto inv_half_pt = obelisk::primitives::encode_scalar(ctx, 1.0 / half,
                                                              y.chain_index(), cscale);
        multiply_plain_inplace(pctx, y, inv_half_pt);
        rescale_to_next_inplace(pctx, y);
        y.set_scale(cscale);
        auto neg_mid_pt = obelisk::primitives::encode_scalar(ctx, -mid / half,
                                                            y.chain_index(), cscale);
        add_plain_inplace(pctx, y, neg_mid_pt);
    }
    trace("y = (S·m − mid)/half", y.coeff_modulus_size());

    // ── Step 6: r0 = Σ_{k=0..deg} coef_k·T_k(y)  Clenshaw recurrence ────────
    //   b_k = c_k + 2y·b_{k+1} − b_{k+2}   (k = deg..1), r0 = c_0 + y·b_1 − b_2.
    //   Evaluated in the Chebyshev basis (NOT monomial Horner) — all
    //   intermediates O(1) in the mapped y ∈ [−1,1] domain (CKKS-safe).
    PhantomCiphertext r;
    {
        PhantomCiphertext b_kp1, b_kp2;
        bool have_kp1 = false, have_kp2 = false;

        for (int k = deg; k >= 1; --k) {
            PhantomCiphertext b_k;
            if (have_kp1) {
                PhantomCiphertext y_aligned = y;
                obelisk::primitives::modswitch_to_match_inplace(pctx, y_aligned, b_kp1);
                PhantomCiphertext term = b_kp1;
                multiply_inplace(pctx, term, y_aligned);
                relinearize_inplace(pctx, term, relin);
                rescale_to_next_inplace(pctx, term);
                term.set_scale(cscale);
                multiply_int_scalar_inplace(pctx, term, static_cast<std::uint64_t>(2));  // ×2
                b_k = term;
                auto ck_pt = obelisk::primitives::encode_scalar(ctx, coeffs.coef[k],
                                                               b_k.chain_index(), cscale);
                add_plain_inplace(pctx, b_k, ck_pt);
                if (have_kp2) {
                    PhantomCiphertext bk2 = b_kp2;
                    obelisk::primitives::modswitch_to_match_inplace(pctx, bk2, b_k);
                    sub_inplace(pctx, b_k, bk2);
                }
            } else {
                // b_{k+1} absent ⇒ b_k = c_k (constant ct at y's level).
                PhantomCiphertext zero = y;
                sub_inplace(pctx, zero, y);
                auto ck_pt = obelisk::primitives::encode_scalar(ctx, coeffs.coef[k],
                                                               zero.chain_index(), cscale);
                add_plain_inplace(pctx, zero, ck_pt);
                b_k = std::move(zero);
            }
            b_kp2 = std::move(b_kp1); have_kp2 = have_kp1;
            b_kp1 = std::move(b_k);   have_kp1 = true;
        }
        // r0 = c_0 + y·b_1 − b_2
        PhantomCiphertext y_aligned = y;
        obelisk::primitives::modswitch_to_match_inplace(pctx, y_aligned, b_kp1);
        PhantomCiphertext term = b_kp1;   // b_1
        multiply_inplace(pctx, term, y_aligned);
        relinearize_inplace(pctx, term, relin);
        rescale_to_next_inplace(pctx, term);
        term.set_scale(cscale);
        auto c0_pt = obelisk::primitives::encode_scalar(ctx, coeffs.coef[0],
                                                       term.chain_index(), cscale);
        add_plain_inplace(pctx, term, c0_pt);
        if (have_kp2) {
            PhantomCiphertext b2 = b_kp2;
            obelisk::primitives::modswitch_to_match_inplace(pctx, b2, term);
            sub_inplace(pctx, term, b2);
        }
        r = std::move(term);
    }
    y = PhantomCiphertext();   // y dead
    trace("Clenshaw init r0", r.coeff_modulus_size());

    // ── Low-entry mid-invsqrt partial BTS (OPT-IN: OBELISK_RMSNORM_LOWENTRY) ─
    // Boost the SINGLE Clenshaw-init r0 ct back to stream-top BEFORE Goldschmidt.
    // At L_in=12 the deg-6 Clenshaw leaves r0 at L_in−9 = 3, far too low to fund
    // the GS refinement + norm-internal r-boot + final ×r. This one single-ct boot
    // lifts r0 ABOVE ct_x (which sits at L_in−2), so the first GS align meets at
    // ct_x's level instead of r0's — the whole invsqrt floor rises by the refunded
    // Clenshaw depth. r0 is REAL and well-conditioned (r_pre ≈ [0.31, 0.90] ≪
    // boundary_K=25): a plain unpaired real boot, NO vscale, NO pairing — the SAME
    // recipe as the norm-internal r-BTS below (drop to 1, apply, snap scale).
    // Composes WITH internal_bts (both run: mid-boot funds the invsqrt, the r-boot
    // lands the final ×r high). Guarded above to require bts != nullptr.
    // (lowentry_eff = lowentry && !front_boot: front-boot already lifted ct_m, so
    // the whole invsqrt is at the ceiling and this mid-boot is neither needed nor run.)
    if (lowentry_eff) {
        while (r.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, r);
        const auto tb = std::chrono::system_clock::now();
        r = bts->apply(r);
        r.set_scale(cscale);
        const double dt_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::system_clock::now() - tb).count();
        if (trace_enabled() || std::getenv("OBELISK_RMSNORM_LOWENTRY")) {
            std::cout << "  [rmsnorm] low-entry mid-invsqrt BTS(r0): 1 ct  1 → "
                      << r.coeff_modulus_size() << "  (" << dt_ms << " ms)\n";
        }
    }

    // ── Steps 7-8: Goldschmidt refinement of ct_x (no BTS in v1) ────────────
    //   yv = r0; xv = ct_x·yv; hh = 0.5·yv;
    //   for gs_iters:  rr = 0.5 − xv·hh;  xv += xv·rr;  hh += hh·rr;
    //   r = 2·hh   ≈ 1/sqrt(S·(m+eps)).
    {
        PhantomCiphertext yv = r;

        // xv = ct_x · yv  (align ct_x down to yv's level)
        PhantomCiphertext xv;
        {
            PhantomCiphertext x_a = ct_x;
            obelisk::primitives::modswitch_align_inplace(pctx, x_a, yv);
            PhantomCiphertext yv_a = yv;
            obelisk::primitives::modswitch_to_match_inplace(pctx, yv_a, x_a);
            xv = x_a;
            multiply_inplace(pctx, xv, yv_a);
            relinearize_inplace(pctx, xv, relin);
            rescale_to_next_inplace(pctx, xv);
            xv.set_scale(cscale);
        }
        // hh = 0.5 · yv  (pt-mult, 1 level)
        PhantomCiphertext hh = yv;
        {
            auto half_pt = obelisk::primitives::encode_scalar(ctx, 0.5, hh.chain_index(), cscale);
            multiply_plain_inplace(pctx, hh, half_pt);
            rescale_to_next_inplace(pctx, hh);
            hh.set_scale(cscale);
        }
        ct_x = PhantomCiphertext();   // ct_x no longer needed
        yv   = PhantomCiphertext();

        for (int g = 0; g < gs_iters; ++g) {
            obelisk::primitives::modswitch_align_inplace(pctx, xv, hh);
            obelisk::primitives::modswitch_align_inplace(pctx, hh, xv);

            // rr = 0.5 − xv·hh
            PhantomCiphertext rr = xv;
            {
                PhantomCiphertext hh_a = hh;
                obelisk::primitives::modswitch_to_match_inplace(pctx, hh_a, rr);
                multiply_inplace(pctx, rr, hh_a);
                relinearize_inplace(pctx, rr, relin);
                rescale_to_next_inplace(pctx, rr);
                rr.set_scale(cscale);
                auto neg1 = obelisk::primitives::encode_scalar(ctx, -1.0, rr.chain_index(), cscale);
                multiply_plain_inplace(pctx, rr, neg1);
                rescale_to_next_inplace(pctx, rr);
                rr.set_scale(cscale);
                auto halfc = obelisk::primitives::encode_scalar(ctx, 0.5, rr.chain_index(), cscale);
                add_plain_inplace(pctx, rr, halfc);
            }
            // xv += xv·rr
            {
                PhantomCiphertext xv_a = xv;
                PhantomCiphertext rr_a = rr;
                obelisk::primitives::modswitch_to_match_inplace(pctx, xv_a, rr_a);
                PhantomCiphertext dxv = xv_a;
                multiply_inplace(pctx, dxv, rr_a);
                relinearize_inplace(pctx, dxv, relin);
                rescale_to_next_inplace(pctx, dxv);
                dxv.set_scale(cscale);
                obelisk::primitives::modswitch_to_match_inplace(pctx, xv_a, dxv);
                add_inplace(pctx, xv_a, dxv);
                xv = std::move(xv_a);
            }
            // hh += hh·rr
            {
                PhantomCiphertext hh_a = hh;
                PhantomCiphertext rr_a = rr;
                obelisk::primitives::modswitch_to_match_inplace(pctx, hh_a, rr_a);
                PhantomCiphertext dh = hh_a;
                multiply_inplace(pctx, dh, rr_a);
                relinearize_inplace(pctx, dh, relin);
                rescale_to_next_inplace(pctx, dh);
                dh.set_scale(cscale);
                obelisk::primitives::modswitch_to_match_inplace(pctx, hh_a, dh);
                add_inplace(pctx, hh_a, dh);
                hh = std::move(hh_a);
            }
            if (trace_enabled())
                std::cout << "  [rmsnorm G" << (g + 1) << "] hh.L="
                          << hh.coeff_modulus_size() << "\n";
        }
        // r = 2·hh  (level-free integer multiply)
        r = std::move(hh);
        multiply_int_scalar_inplace(pctx, r, static_cast<std::uint64_t>(2));
        r.set_scale(cscale);
    }
    trace("r = 2·hh (≈1/sqrt(S·(m+eps)))", r.coeff_modulus_size());

    // ── Norm-internal partial BTS (OPT-IN) ─────────────────────────────────
    // Refresh the SINGLE r ct back to stream-top so the H-wide final multiply
    // lands at L_in − 1 instead of L_in − 14 (the 12 mid-chain invsqrt levels
    // are refunded by one cheap single-ct boot — not the 4096-ct tensor). r is
    // real, r_pre ≤ 0.90 ≪ boundary_K=25, so a plain unpaired real boot is safe:
    // NO vscale, NO pairing (the imaginary lane stays clean for a single real
    // ct through fhe-mp-cnn's bootstrap). Default OFF → the 14-level path above.
    if (internal_bts_enabled()) {
        if (bts == nullptr) {
            throw std::runtime_error(
                "rmsnorm: OBELISK_RMSNORM_INTERNAL_BTS=1 but no Bts engine passed "
                "(caller must construct a Bts and pass &bts)");
        }
        while (r.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, r);
        const auto tb = std::chrono::system_clock::now();
        r = bts->apply(r);
        r.set_scale(cscale);
        const double dt_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::system_clock::now() - tb).count();
        if (trace_enabled() || std::getenv("OBELISK_RMSNORM_INTERNAL_BTS")) {
            std::cout << "  [rmsnorm] norm-internal BTS(r): 1 ct  1 → "
                      << r.coeff_modulus_size() << "  (" << dt_ms << " ms)\n";
        }
    }

    // ── Sink prescale correction: ×√(S_0/S) on r at seq-0 ───────────────────
    // pos0 used prescale S_0 (not S) so r(pos0)=1/sqrt(S_0·m); the downstream √S
    // fold would over-scale it by √(S/S_0). Undo with a masked ×√(S_0/S) on r (1 ct;
    // its −1 level is absorbed by the L_in drop below, so effectively free). Bulk ×1.
    if (sink_clamp_enabled() && sink_clamp_batch() > 0 && sink_s0() > 0.0) {
        const std::size_t batch = sink_clamp_batch();
        const std::size_t slots = ctx.params().sparse_slots;
        const double      corr  = std::sqrt(sink_s0() / S);
        std::vector<double> cm(slots, 1.0);
        for (std::size_t s = 0; s < batch && s < slots; ++s) cm[s] = corr;
        PhantomPlaintext pt;
        ctx.encoder().encode(pctx, cm, cscale, pt, r.chain_index());
        multiply_plain_inplace(pctx, r, pt);
        rescale_to_next_inplace(pctx, r);
        r.set_scale(cscale);
    }

    // ── Step 9: out_h = x_h · r   (MOVE x_h in — last use) ──────────────────
    // r may now be ABOVE L_in (internal-BTS path: r@stream-top) or BELOW it
    // (default path: r@L_in−13). Pre-drop r to L_in if higher so the H-wide
    // multiply lands at L_in − 1 (internal-BTS) without wasting the boot; then
    // r ≤ x_h always and we drop x_h down to r (to_match — r stays intact,
    // shared across the H-loop). L_out = min(r.L, L_in) − 1.
    while (r.coeff_modulus_size() > L_in) mod_switch_to_next_inplace(pctx, r);
    Tensor out(H);
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext xh = std::move(input[h]);       // consume input @ L_in
        obelisk::primitives::modswitch_to_match_inplace(pctx, xh, r);
        multiply_inplace(pctx, xh, r);
        relinearize_inplace(pctx, xh, relin);
        rescale_to_next_inplace(pctx, xh);
        xh.set_scale(cscale);
        out[h] = std::move(xh);
    }
    input.clear(); input.shrink_to_fit();
    trace("out_h = x_h·r (final)", out[0].coeff_modulus_size());

    return out;
}

Tensor rmsnorm(CkksContext& ctx, Tensor input, int gs_iters, Bts* bts) {
    RmsnormCoeffs coeffs = load_rmsnorm_coeffs();
    return rmsnorm(ctx, std::move(input), coeffs, gs_iters, bts);
}

}  // namespace obelisk::blocks::rmsnorm

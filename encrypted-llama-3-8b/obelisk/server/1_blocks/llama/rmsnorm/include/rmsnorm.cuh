#pragma once

// Block: rmsnorm — LLaMA-3 RMSNorm (prescaled invsqrt; gamma + √S folded
// downstream). Sibling of the layernorm family. Brief summary:
//
//   Logical:      m[s]     = (1/H) Σ_h x[s,h]²
//                 out[s,h] = x[s,h] / sqrt(m[s] + eps) · gamma[h]
//
//   This block computes only the PRESCALED, GAMMA-FREE part:
//
//                 out_h = x_h · r_pre,   r_pre ≈ 1/sqrt(S·(m + eps))
//                                              = (1/√S)·1/sqrt(m + eps)
//
//   gamma and √S (=256 for S=2^16) are recovered downstream, exact, zero level,
//   by folding √S·gamma into the next linear weights (W_{q,k,v} for norm1,
//   W_{gate,up} for norm2). The block output therefore differs from the full
//   RMSNorm reference by exactly the constant factor √S·gamma_h per hidden dim.
//
// Differs from every bert_ln* block in four contractual ways:
//   1. NO mean-centering — meansq = (1/H)·Σ x_h² directly (no u = x−mean, no
//      u-BTS, no uscale).
//   2. NO beta, and gamma is NOT applied in-block (folds downstream).
//   3. IN-PLACE / consuming input contract — `input` is taken BY VALUE and may
//      be destroyed (the caller holds the pre-lowered residual copy already).
//   4. Internal BTS is OPTIONAL (default OFF) — see the norm-internal partial
//      BTS below. The default path is a pure leveled transform (L_out=L_in−14).
//
// Invsqrt machinery mirrors bert_ln2_wide: a degree-6 Chebyshev-basis init
// evaluated by Clenshaw recurrence (conditioning-safe), then Goldschmidt
// refinement — but on the PRESCALED, EPS-SHIFTED domain, with no vscale idiom
// (prescaled messages are already O(1)–O(10), r_pre ∈ [0.31, 0.90]).
//
// Level ledger (default config: deg-6 Clenshaw + 1 Goldschmidt iter):
//   square (H-wide) 1 · meansq pt-mult 1 · Clenshaw 6 · GS setup 1 · GS iter 2+1
//   · final multiply (H-wide) 1  = 14 levels  ⇒  L_out = L_in − 14.
// Each additional Goldschmidt iter costs 3 more levels (needs L_in ≥ 15+3·(n−1)).
// Crucially, of those 14 levels only 2 are H-wide multiplicative ops (step-1
// square + step-9 final x·r); the other 12 are the invsqrt on the SINGLE
// meansq/r ct, and the H-wide tensor loses them only by mod-switching down to
// meet r. That is exactly what the norm-internal partial BTS removes.
//
// Norm-internal partial BTS (env OBELISK_RMSNORM_INTERNAL_BTS=1, default OFF):
//   After GS produces r at ~L3 (the invsqrt tail), bootstrap that ONE ct back
//   up to stream-top, then multiply the PRESERVED high-level x_h (still at L_in)
//   by the boosted r. The 12 mid-chain invsqrt levels are refunded by a single
//   single-ct boot (cheap), so the H-wide tensor pays only the final multiply's
//   1 level:  L_out = L_in − 1. r is real and well-conditioned (r_pre ≤ 0.90 ≪
//   boundary_K=25) — a plain unpaired single-ct real boot, NO vscale idiom. The
//   caller must pass a constructed Bts engine (the block does not build one).
//
// Low-entry mode (env OBELISK_RMSNORM_LOWENTRY=1, default OFF):
//   Inserts a second single-ct partial BTS MID-invsqrt — right after the Clenshaw
//   init r0, BEFORE the Goldschmidt loop — booting r0 back to stream-top so the GS
//   runs at ct_x's level (L_in-2) rather than r0's (L_in-9). This lets the whole
//   invsqrt (and hence the block) fund from L_in = 12, removing a downstream
//   hidden-wide boot in the decoder. Same unpaired-real-boot recipe as the r-BTS;
//   composes WITH OBELISK_RMSNORM_INTERNAL_BTS (both boots run -> L_out = L_in-1).
//   Relaxed but correct level guard: throws for L_in < 4 + deg (= 10 at deg 6).
// Front-boot mode (env OBELISK_RMSNORM_FRONT_BOOT=1, default OFF):
//   Boots the SINGLE ct_m (= S*m, prescaled mean-square) right after Step 3, BEFORE
//   the Clenshaw invsqrt, so the WHOLE invsqrt (Clenshaw + Goldschmidt) runs at the
//   ceiling and L_in can drop to 3 (square + Step-3 prescale rescale + >=1 boot
//   prime). x is never lifted -> L_out = L_in-1. Enables the B=2 decoder schedule:
//   feed layer_out straight into the next rmsnorm1 (no inter-layer BOUNDARY boot).
//   MUST run after the Step-3 sink prescale (sink already mapped into the basin).
//   Auto-scoped: engages only when L_in < 4 + deg, so the SAME env is a no-op at
//   normal entry. Mutually exclusive with LOWENTRY (front-boot lifts the operand
//   ct_m; lowentry lifts the Clenshaw init r0) — front-boot wins when both set.

#include "bts.cuh"      // obelisk::Bts (optional norm-internal partial BTS)
#include "ckks_context.cuh"
#include "codec.cuh"   // obelisk::Tensor = std::vector<PhantomCiphertext>

#include <cstddef>
#include <string>
#include <vector>

namespace obelisk::blocks::rmsnorm {

// Level cost of the default config (deg-6 Clenshaw init + 1 Goldschmidt iter),
// NO internal BTS. Output lands at L_in − kRmsnormLevelCost. Higher gs_iters
// costs 3 more each.
inline constexpr std::size_t kRmsnormLevelCost = 14;

// Level cost WITH the norm-internal partial BTS on r
// (OBELISK_RMSNORM_INTERNAL_BTS=1): only the H-wide final multiply is charged.
inline constexpr std::size_t kRmsnormLevelCostInternalBts = 1;

// Coefficient bundle for the prescaled, eps-shifted invsqrt init. Loaded from
// the committed npy (produced by gen_rmsnorm_invsqrt_coeffs.py). Carries the
// prescale S and eps the fit was generated with (the fit target bakes in S·eps,
// so a coeff file is only valid for its own S/eps — no hardcoding in the block).
struct RmsnormCoeffs {
    std::vector<double> coef;   // Chebyshev basis, low→high (len deg+1, deg=6)
    double              mid;    // basin map: y = (S·m − mid)/half
    double              half;
    double              prescale;   // S (e.g. 2^16 for the 8B layer-0 config)
    double              eps;        // LLaMA rms_norm_eps (1e-5)
};

// Default committed coeff path (relative to the process cwd = repo root),
// matching the block-gate / fixture convention. Override with the env var
// OBELISK_RMSNORM_COEFFS (per-layer tables).
inline constexpr const char* kRmsnormCoeffsPath =
    "reference/data/llama/layer0/weights/rmsnorm_invsqrt_cheb_coeffs.npy";

// Load an RmsnormCoeffs from the flat .npy layout
//   [ prescale, eps, mid, half, coef_0 ... coef_deg ]   (len 4 + deg+1).
// Throws if the file is missing / too short.
RmsnormCoeffs load_rmsnorm_coeffs(const std::string& path);

// Load from OBELISK_RMSNORM_COEFFS if set, else kRmsnormCoeffsPath.
RmsnormCoeffs load_rmsnorm_coeffs();

// Prescaled, gamma-free RMSNorm. CONSUMES `input` (taken by value; the caller
// must already hold the pre-lowered residual copy). H = input.size();
// c_pre = coeffs.prescale / H. Output: x_h · r_pre at L_in − (level cost).
//
//   ctx      — CKKS context (relin key + canonical scale).
//   input    — Tensor (H cts), all same level/scale, L_in ≥ 15 (expected 16).
//   coeffs   — invsqrt init table + prescale/eps (explicit param, no hardcode).
//   gs_iters — Goldschmidt refinement count (default 1). The env var
//              OBELISK_RMSNORM_GS_ITERS overrides. Throws if L_in cannot fund
//              14 + 3·(gs_iters−1) levels + 1 output prime (no silent underflow).
//   bts      — optional Bts engine. Used when OBELISK_RMSNORM_INTERNAL_BTS=1
//              (boots the single r ct → L_out = L_in − 1) AND/OR when
//              OBELISK_RMSNORM_LOWENTRY=1 (a single-ct partial BTS MID-invsqrt on
//              r0 lets the block fund from L_in = 12; see below). nullptr with
//              both knobs OFF = the default 14-level path. Either knob ON +
//              nullptr throws.
//
// Throws if input is empty, the input ct's differ in level, or the level budget
// does not fit.
Tensor rmsnorm(CkksContext&         ctx,
               Tensor               input,
               const RmsnormCoeffs& coeffs,
               int                  gs_iters = 1,
               Bts*                 bts      = nullptr);

// Convenience overload: load coeffs from OBELISK_RMSNORM_COEFFS / the default
// path, then run.
Tensor rmsnorm(CkksContext& ctx, Tensor input, int gs_iters = 1, Bts* bts = nullptr);

}  // namespace obelisk::blocks::rmsnorm

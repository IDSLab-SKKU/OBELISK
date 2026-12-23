#pragma once

// Common helpers shared across BERT LN1 variants (and reused by BERT LN2
// variants via include path duplication — they're declared in the namespace
// `obelisk::blocks::ln_common`).
//
// We keep `ln_common` colocated with `bert_ln1` because BERT LN1 was the
// first LayerNorm block to get split into variants. BERT LN2 picks up the
// same `ln_common.cuh` via the layernorm parent include directory (see
// `1_blocks/layernorm/CMakeLists.txt`).

#include "ckks_context.cuh"
#include "phantom.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace obelisk::blocks::ln_common {

// Encode a scalar broadcast across all encoder slots at the given chain
// index and scale.
PhantomPlaintext encode_scalar(CkksContext& ctx,
                               double value,
                               std::size_t chain_index,
                               double scale);

// One Newton iteration for 1/√x:  r ← out_scale · (1.5·r − 0.5·x·r³)
//
// Output sits at r.level − 3 in this CKKS formulation (the longer res_x
// dependency chain is `(-0.5·x)·r·r²`, three sequential ct multiplies).
// Caller must pass `r` and `x` at the SAME chain_index — throws otherwise.
//
// `out_scale` folds a free uniform output scaling into the two Newton
// constants (1.5·s and −0.5·s); the Newton fixed point is unchanged when
// s=1 (default), so existing callers are unaffected. Used to emit r/P just
// before a partial BTS so the bootstrap sees a P× smaller message — the
// modular-reduction approximation error grows super-linearly with message
// magnitude, so shrinking the message before BTS and restoring ×P afterward
// (level-free integer mult) removes the systematic post-BTS value bias.
PhantomCiphertext newton_iter(CkksContext& ctx,
                              const PhantomRelinKey& relin,
                              PhantomCiphertext r,
                              PhantomCiphertext x,
                              double canonical_scale,
                              double out_scale = 1.0);

// ── Per-dim LN2 u-BTS uscale table ──────────────────────────────────────────
//
// The LN2 u-BTS divides the centered values u by a uscale before the bootstrap
// (|u|/uscale must stay inside the deployed BTS accurate range ~|x|<5) and
// restores ×uscale afterward (level-free integer mult). A single SCALAR uscale
// cannot fit every hidden dim: BERT outlier dims push |u| up to ~62 while quiet
// dims sit near 1, so each dim has its own optimal scale. Because u is
// COLUMN-PACKED (hidden dim d lives in its own ciphertext u[d]), a per-dim
// uscale is just a per-ct integer constant — divide ct d by uscale[d] before its
// boot, restore ×uscale[d] after. The block-output math is UNCHANGED; only the
// per-ct BTS-transit magnitude changes.
//
// The table is generated offline (reference/pytorch_refs/obelisk/
// calibrate_ln2_uscale.py → reference/data/<task>/ln2_uscale.npy, float64 [768])
// and made available to the blocks via the env var OBELISK_LN2_USCALE_TABLE
// holding the npy path (the chain runner / bert driver sets it). The restore
// path is a level-free INTEGER multiply, so loaded values are rounded to the
// nearest integer (≥1). When no table env is set (or the file is absent) the
// blocks fall back to the SCALAR OBELISK_LN2_USCALE behavior (back-compat).
//
// Returns true iff a [768] table is available; on success `out` holds the 768
// integer uscale values. Loaded once (cached) per process; cheap to call per
// block invocation. The lookup is purely from the env path — no task plumbing.
bool ln2_uscale_table(std::vector<long>& out);

// Per-LAYER per-dim LN2 u-BTS uscale (accuracy correction, BTS #2 prescale).
//
// The [768] table above is one envelope for all 12 layers, so it cannot follow
// the massive activations of layers 9-10 (|u| ~ 1,100 on dim 180 while layers
// 0-8 stay under ~300) without starving the other layers. OBELISK_LN2_USCALE_LAYER_TABLE
// holds the path of a [12, 768] float64 .npy (row = layer); the bert layer driver
// calls set_ln2_layer(layer_id) before LN2 and the LN2 blocks pick that row.
// Values are rounded up to an even integer >= 2 because the paired u-BTS restore
// is x(us/2). Unset env (the deployed default) → false, and the blocks keep their
// existing table / scalar path unchanged.
void set_ln2_layer(std::size_t layer_id);
bool ln2_uscale_layer_table(std::vector<long>& out);

// Final r-boot hook (accuracy correction, real projection; default OFF).
// The LN1/LN2 final r boot is a real (unpaired) partial BTS on r/P, so it leaves
// the bootstrap's magnitude-independent imaginary seed, which the ×P restore
// enlarges and n = u·r carries into the next layer's complex-packed QK^T / SM·V.
//   OBELISK_LN_R_REAL_PROJECT=1 → r ← r + conj(r) = 2·Re(r) right after the boot;
//     the ×2 is absorbed by restoring with P/2 instead of P (P must be even).
//   OBELISK_LN_IMAG_DIAG=1 → decrypt-only print of Im(r) after the boot.
// Call right after bts.apply(r); returns the integer restore factor to apply.
std::uint64_t ln_r_post_boot(CkksContext& ctx, PhantomGaloisKey& gkey,
                             PhantomCiphertext& r, std::uint64_t P, double canonical_scale,
                             const char* tag);

// BTS #2 DC subtraction (accuracy correction, default OFF).
// OBELISK_LN2_DC_TABLE → [12, 768] float64 .npy of per-layer, per-channel slot means
// of u = x − mean_h(x) measured on the train fixture. The u-BTS sine step shrinks a
// channel's boot-input DC by K·DC³ (K = (2π/32)²/6), a fixed offset on every slot of
// that channel. ln2_dc_subtract() removes DC/us from u before the boot and
// ln2_dc_restore() adds DC back after the ×us restore (plaintext adds, level-free).
void ln2_dc_subtract(CkksContext& ctx, std::vector<PhantomCiphertext>& u,
                     const std::vector<long>& us);
void ln2_dc_restore(CkksContext& ctx, std::vector<PhantomCiphertext>& u);

// BTS #2 probe (decrypt-only, default OFF). OBELISK_LN2_BTS2_DIAG="180,181,308,309"
// decrypts those u channels right before the u-BTS (value u/us) and right after the
// restore, and prints per channel the boot-input DC (slot mean) and max, plus the
// boot-induced error (post − pre·us): its mean (a per-channel offset common to all
// slots), rms, and its mean on small vs large input slots. `us` = uscale per dim.
bool ln2_bts2_diag_enabled();
void ln2_bts2_diag_pre(CkksContext& ctx, const std::vector<PhantomCiphertext>& u,
                       const std::vector<long>& us);
void ln2_bts2_diag_post(CkksContext& ctx, const std::vector<PhantomCiphertext>& u);

}  // namespace obelisk::blocks::ln_common

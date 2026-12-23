#pragma once

// Pipeline: attention/7_bts — post-residual bootstrap for the self-attention
// sub-layer.
//
//   ResAttn (L=1)  →  ResAttn' (L=L_post_bts ≈ 16)
//
// Refreshes the ciphertext so the downstream LayerNorm1 + FFN sub-layer have
// usable level budget. This is the single most expensive step in the whole
// encoder layer (~0.6 s per ct × 768 ct; the BTS engine itself takes ~8 s of
// one-time setup).
//
// Header name `bts_attn.cuh` (not `bts.cuh`) avoids colliding with
// 1_blocks/bts/include/bts.cuh which declares the `obelisk::Bts` class.
// Both headers are reachable through include paths; renaming the pipeline
// header makes the two unambiguous to consumers.
//
// Composes:
//   - per-ct: ct.set_scale(canonical), modswitch_to_lowest(ct), bts.apply(ct),
//     set_scale(canonical) again (BTS lifts level; scale snap protects the
//     downstream strict-eq checks that LN/sub_inplace impose).
//
// ── Env-gated prescale (OBELISK_BTS1_PRESCALE) ───────────────────────────
// The BTS polynomial approximation is empirically
// accurate only for |x| ≲ 5, even though boundary_K=25.  Real res_attn slots
// at deeper layers can reach |x| ≈ 14 (~0.1 % of slots), which lands in the
// degraded tail and incurs a constant ~2.8 absolute error per slot.
//
// Setting OBELISK_BTS1_PRESCALE=P (double via atof; default 1.0 = no-op)
// divides every slot by P UPSTREAM of bts_attn and multiplies by P here after
// the boot, keeping slot values within the BTS accurate range.
//
// Contract: when OBELISK_BTS1_PRESCALE=P>1, the chain pre-divides res_attn
// by P UPSTREAM before calling bts_attn:
//   (a) W_O matrix and b_O bias multiplied by 1/P at load time in
//       models::bert::load_folded_layer (bert_model.cu).
//   (b) X_a (the residual addend) multiplied by 1/P via PMUL+rescale in
//       attention_full_chain (attention_full.cu), at the point where X_a
//       is still at L ≥ 2 (immediately before residual_addition drops it
//       to L=1).
// After the BTS boot, bts_attn multiplies back by P using
// multiply_int_scalar_inplace (level-free, no rescale consumed).
// This keeps L_post_bts identical to the no-prescale path.
//
// Default path (env unset or =1): fully unchanged, identical to prior behavior.
//

#include "bts.cuh"          // obelisk::Bts  (the BTS engine)
#include "ckks_context.cuh"
#include "codec.cuh"        // Tensor = std::vector<PhantomCiphertext>

namespace obelisk::pipeline {

// Per-ct bootstrap of a Tensor. Input is mutated in place (moved); the
// returned Tensor owns the refreshed ciphertexts at L_post_bts.
//
//   ctx        : shared CKKS context
//   bts_engine : pre-constructed Bts engine (one per process — expensive to
//                build, fast to apply). Caller is responsible for keeping
//                its galois keys live throughout the call.
//   X          : column-packed Tensor. Each ct is bootstrapped independently.
//                Must already be at the BTS input level (typically L=1; if
//                higher, the function mod-switches down to L=1 first).
//
// Output: Tensor of the same size at L = L_post_bts (BTS's output level,
// typically 16 with the default preset). Scales snapped to ctx.params().scale.
//
// Accuracy correction (default OFF): OBELISK_BTS1_DC_TABLE → [12, 768] float64 .npy of
// per-layer, per-channel slot means (DC) of res_attn measured on 256 training examples.
// The boot's sine step shrinks a channel's DC by K·DC³ (K = (2π/32)²/6 in boot units),
// which lands on every slot of that channel as a fixed offset. With a table, bts_attn
// subtracts DC/P before the boot and adds DC back after the restore (plaintext adds,
// level-free), so the boot only sees the batch's small DC residual. The layer driver
// calls set_bts1_layer(layer_id) before bts_attn.
void set_bts1_layer(std::size_t layer_id);

Tensor bts_attn(CkksContext& ctx,
                Bts&         bts_engine,
                Tensor       X);

// Full-width BTS of X with an explicit prescale P (the caller has already
// divided X by P; P is restored after the bootstrap, level-free when P is an
// integer). Same pairing as bts_attn (OBELISK_BTS_PAIRED), no DC table. Used by
// the (4,21,1) inherited schedule (OBELISK_INHERITED=1) only.
Tensor bts_full(CkksContext& ctx,
                Bts&         bts_engine,
                Tensor       X,
                double       prescale);

}  // namespace obelisk::pipeline

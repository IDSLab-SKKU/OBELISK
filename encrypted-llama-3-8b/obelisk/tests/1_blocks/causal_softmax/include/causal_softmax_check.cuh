#pragma once

// Accuracy gate for the 1_blocks/causal_softmax block (LLaMA decoder per-head
// CAUSAL attention softmax).
//
// Loads the LLaMA-3-8B layer-0 causal attention fixtures
// (results/scores.npy = QK^T/√HD with a −1e30 additive causal mask, and
// results/softmax.npy = the true causal softmax, both [32, 128, 128]) plus the
// per-head exp_c table + length-fold C generated from causal_softmax_calib.json
// (causal_softmax_exp_c.npy [32×32], causal_softmax_C.npy [1]).
//
// For each head it builds the anti-diagonal score layout the block/qkt spec
// define — ct i, slot sq·B+b holds Score_c = scores[h,sq,(sq+i)mod S]/32 (the
// SCALE=32 prescale; masked upper-triangle entries → 0, the causal mask zeroes
// them) broadcast over the packing batch — encrypts at L_in=13, runs the causal
// softmax (causal-fold mask + exp_c/C), decrypts, reassembles probabilities
// [h,sq,sk], and compares to softmax.npy. Loops PER HEAD to keep peak tiny
// (128 anti-diag cts ≈ 1.7 GiB at L13) and to report per-head cosine.
//
// Gate: all finite AND aggregate cosine (valid slots) ≥ 0.99 AND masked-slot
// leakage (sk>sq) ≤ 1e-3 AND row-0 anchor |p(0,0)−1| ≤ 5e-2 AND |max p| < 100.
// Per-row-sum |Σ−1| and per-head cosine (head 31 flagged) are reported.

namespace obelisk {

bool run_causal_softmax_check();

// ── Tier-1 SELF-CONTAINED synthetic gate (no scores/softmax fixtures, no model) ─
// Reproduces the L26 mid-layer divergence signature of the early
// single-layer operators: most rows land in the he_inv band,
// a few "spiked" rows carry an out-of-exp-window score (HE-noise drift) that
// blows σ'' to 5e5…6e24 → he_inv diverges → |p|→e17. Benign scores + their true
// causal softmax are generated in-host; sparse drift is injected into the ct
// input ONLY (not the reference), emulating post-encryption noise.
//
// Gate (differential):
//   CLEAN heads  (no drift): cos(HE, true softmax) ≥ 0.99, finite, |p| < 100
//                            — saturation must be identity on in-window input.
//   SPIKED heads (drift):    finite AND |p| < 100 (BOUNDED) — the graceful-
//                            saturation success criterion. WITHOUT saturation
//                            this FAILS (baseline reproduces the explosion).
//
// Runs a handful of heads (default 6: 3 clean + 3 spiked) so it stays seconds-
// scale after the one-time Bts setup. Reached via `--causal-softmax` with
// OBELISK_CAUSAL_SM_SYNTH=1. Knobs (all optional):
//   OBELISK_CAUSAL_SM_SYNTH_NHEADS  (6)   total heads to run
//   OBELISK_CAUSAL_SM_SYNTH_NCLEAN  (3)   first N heads clean; rest spiked
//   OBELISK_CAUSAL_SM_SYNTH_TMIN    (4)   spiked-head drift t (raw score = 32·t),
//   OBELISK_CAUSAL_SM_SYNTH_TMAX    (16)  swept TMIN→TMAX across spiked heads
// plus every block knob (OBELISK_CAUSAL_SM_* — saturation, floor, config, …).
bool run_causal_softmax_synth_check();

}  // namespace obelisk

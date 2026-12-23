#pragma once

namespace obelisk {

// End-to-end: encrypt Q/K, run matmul_ctct_qkt, run softmax. Compare
// decrypted output slot-wise against Probs_antidiag.npy (true softmax) and
// also against Probs_moai_approx.npy (binomial reference, for diagnostics).
//
// Returns true on PASS (per-head + aggregate cosine ≥ 0.99).
bool run_softmax_check();

// Multi-dataset validation: loop {sst2, qnli, rte, mrpc, benign}, encrypt
// each dataset's post-fold QKT_antidiag.npy at L=12, run softmax_l13,
// and gate per-dataset cosine + row|Σ−1|. Used to verify that the recalibrated
// kSm1InvEpsilon (1/32768) carries softmax accuracy across the 5-dataset
// chain. Returns true if all 5 datasets pass.
bool run_softmax_check_5ds();

// Isolation test for the layer-2 sm2 path (softmax2_l13). Loads the layer-2
// FOLDED-scale QK^T fixture (reference/data/sst2/cascade_ref/layer2_qkt_antidiag.npy),
// encrypts at the softmax entry level (L=13), runs softmax2_l13 with layer_id=2
// + qk_folded_in_weights=true, decrypts and asserts FINITE (no NaN/inf/blowup —
// the headline, since the un-fixed sm2 ×64 BTS poisons the ct to ~1e8 on this
// fixture's peaked rows), cosine ≥ 0.99 vs the true-softmax reference, and
// per-row-sum within ~10% of 1. Verifies the sm2 sum_scale fix in isolation.
bool run_softmax_l2_check();

// FAST debug harness for the layer-2 sm2 cascade blowup. Loads the REAL
// captured layer-2 QK^T ciphertext (reference/data/sst2/he_chain/ct/layer2_qkt/
// qkt_h<NN>.ctbin, produced by OBELISK_DUMP_QKT) + the persisted secret key
// + the cascade_ref mask, runs softmax2_l13(layer_id=2) on it (~40 s, no
// QKV/QKT), decrypts, and compares vs the plaintext masked softmax of the
// DECRYPTED real QK^T (true torch-equivalent reference computed in C++).
// Reproduces the cascade blowup that the FIXTURE-based run_softmax_l2_check
// does NOT see. Gate: finite + cosine(real rows) ≥ 0.99.
bool run_sm2_realdata_check();

}  // namespace obelisk

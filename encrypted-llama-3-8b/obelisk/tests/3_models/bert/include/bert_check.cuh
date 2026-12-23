#pragma once

#include <cstddef>
#include <string>

namespace obelisk {

// --bert-step <i> --task <t> : run ONE encoder layer of the 12-layer HE cascade
// as a TRUE ciphertext cascade — layer state never leaves ciphertext.
//
//   1. load persisted secret key (from --bert-keygen) → identical across runs
//   2. input (n,a): i==0 → encrypt cascade_ref/embedding.npy fresh;
//                   else  → load he_chain/ct/layer{i-1}_out_{n,a}.ctbin (ct!)
//   3. run single_layer_chain(i), TIME it (wall seconds)
//   4. SAVE out.{n,a} as ciphertext → he_chain/ct/layer{i}_out_{n,a}.ctbin
//      (overwrites — only the LATEST checkpoint is kept)
//   5. decrypt a COPY of out for the accuracy check + latency
//   6. accuracy vs cascade_ref/layer{i}_ref_{n,a}.npy; append he_chain/results_ct.csv
//   7. gate: finite && cos_a ≥ 0.999  (wide-aware max|e| tolerance ~1.0)
//
// Returns true on PASS.
bool run_bert_step(std::size_t layer_id, const std::string& task);

// FFN-only latency/peak sweep over OBELISK_FFN_CHUNK_K (layer 0, synthetic n1).
bool run_bert_ffn_sweep(const std::string& task);

// Generate + serialize the CKKS secret key once (he_chain/keys/secret_key.txt).
// MUST run before the first --bert-step: separate processes each construct a
// fresh random key, so the key is persisted once and loaded by every step.
bool run_bert_keygen(const std::string& task);

// Fallback/debug: the pre-ciphertext decrypt-npy checkpoint behavior. Decrypts
// each layer to npy and re-encrypts it the next layer. Keys NOT persisted.
bool run_bert_step_decrypted(std::size_t layer_id, const std::string& task);

// Cross-process ciphertext round-trip validation (cheap — no layer run).
//   run_ct_roundtrip_save : keygen + encrypt a deterministic tensor → disk.
//   run_ct_roundtrip_load : (fresh process) load sk + ct → decrypt → compare.
// Confirms a ct round-trips across a 2-process DISK boundary; cos ≈ 1.0.
bool run_ct_roundtrip_save(const std::string& task);
bool run_ct_roundtrip_load(const std::string& task);

// --bert-decrypt-layer <i> --task <t>
// Load an already-saved layer-i output ciphertext checkpoint from disk, decrypt
// it to plaintext, and write the result as .npy for downstream task-accuracy
// measurement (Python head). Does NOT re-run the cascade — only decrypt.
//
//   Reads:  he_chain/ct/layer{i}_out_{n,a}.ctbin  (must already exist)
//           he_chain/keys/secret_key.txt            (persisted by --bert-keygen)
//   Writes: he_chain/layer{i}_he_{n,a}.npy          shape [256,128,768] float64
//
// Returns true if both files were written and the decrypted values are finite.
bool run_bert_decrypt_layer(std::size_t layer_id, const std::string& task);

// --bert-head --task <t>
// Load layer11's ct_n checkpoint (γ-folded LN2_out, L=15 in the cascade — the
// head's input) and run pipeline::cls_head (pooler → tanh(poly) → classifier),
// entirely on ciphertext (no BTS/galois keys needed). Weights: folded_12L
// bundle (pooler_W_folded/pooler_b_folded/classifier_W/classifier_b, layer11's
// γ fold ③ already baked into pooler_W_folded) + per-task tanh calibration
// (tanh_window.npy [1], tanh_coeffs.npy [16 or 32]).
//
//   Reads:  he_chain/ct/layer11_out_n.ctbin        (must already exist — run
//           --bert-step 11 --task t first; run --bert-head BEFORE deleting it)
//           he_chain/keys/secret_key.txt
//           folded_12L/{pooler_W_folded,pooler_b_folded,classifier_W,classifier_b}.npy
//           {tanh_window,tanh_coeffs}.npy
//   Writes: he_chain/ct/head_logits.ctbin           n_labels ciphertexts
//
// Returns true on PASS (weight/level validation + cls_head succeed).
bool run_bert_head(const std::string& task);

// --bert-decrypt-logits --task <t>
// Load the saved logit ciphertext (from --bert-head) and decrypt it to .npy.
// Does NOT re-run the head. decrypt_tensor only needs ctx.secret_key() +
// encoder() — no BTS/galois keys required (unlike run_bert_decrypt_layer,
// which constructs a Bts purely because it mirrors the cascade's setup; the
// head's output needs no rotations to decode).
//
//   Reads:  he_chain/ct/head_logits.ctbin           (must already exist)
//           he_chain/keys/secret_key.txt
//   Writes: he_chain/head_logits_he.npy              shape [256,128,n_labels]
//           only [:,0,:] (CLS rows) is meaningful — non-CLS positions carry
//           tanh-poly values outside the fit window; the printed range can
//           look wild while still valid.
//
// Returns true if finite and the file was written.
bool run_bert_decrypt_logits(const std::string& task);

// --cls-head --task <t>   (default task: rte — the calibrated fixture)
// Composite gate for pipeline::cls_head on REAL cascade data. Re-encrypts the
// decrypted layer-11 output of a full 12-layer HE cascade at L=15 (the level
// the head sees in the cascade), runs the all-ciphertext head, and checks the
// dual criteria:
//   1. HE fidelity vs plaintext poly head (same coeffs, double precision):
//      CLS-logit max|Δ| ≤ 5e-2 && cos ≥ 0.9999.
//   2. Task level vs plaintext exact-tanh head: argmax flips ≤ 2/256
//      (vs-exact cosine printed as info only — poly ceiling ~0.97).
//
//   Reads:  he_chain/layer11_he_n.npy               (12L cascade output — run
//           the cascade + --bert-decrypt-layer 11 first; missing → SKIP)
//           folded_12L/{pooler_W_folded,pooler_b_folded,classifier_W,classifier_b}.npy
//           {tanh_window,tanh_coeffs}.npy            (per-task tanh calibration)
//   Writes: nothing.
//
// Returns true iff BOTH criteria pass.
bool run_cls_head_gate(const std::string& task);

// --qkt-score <i> --task <t>
// Load layer-i's INPUT ciphertext (i==0: embedding; else layer{i-1}_out_{n,a})
// and run qkv+qkt ONLY (~50 s), then decrypt each head's REAL QK^T ct, convert
// the folded value to the true attention logit (score = folded · denom, denom =
// 64 for layer 2 else 32), record masked per-head score min/max, and append rows
// to he_chain/qkt_score_table.csv (layer,head,score_min,score_max). Exits the
// layer early after qkt (the env-gated hook in attention_full_chain throws). Run
// once per layer i=0..11. Returns true on success.
bool run_qkt_score(std::size_t layer_id, const std::string& task);

}  // namespace obelisk

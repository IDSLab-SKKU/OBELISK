#pragma once

#include <cstddef>
#include <string>

namespace obelisk {

// The cascade's steps. Client and server are separate processes; only the
// client holds the secret key (bert_check.cu, top comment).
//
// --bert-keygen --task <t>   (client)
// Draw the secret key (he_chain/keys/secret_key.txt, stays with the client) and
// write every evaluation key the server needs (he_chain/eval_keys/: relin,
// Galois, and with SSE the two switching keys). MUST run before the first
// --bert-step.
bool run_bert_keygen(const std::string& task);

// --bert-encrypt-input --task <t>   (client)
// Encrypt cascade_ref/embedding.npy: he_chain/ct/input_n.ctbin (L=15) and
// he_chain/ct/input_a.ctbin (L=4, the layer-0 residual operand).
bool run_bert_encrypt_input(const std::string& task);

// --bert-step <i> --task <t>   (server)
// Run ONE encoder layer as a ciphertext cascade — layer state never leaves
// ciphertext, and the process holds no secret key.
//
//   1. load the client's evaluation keys (he_chain/eval_keys/)
//   2. input: i==0 → he_chain/ct/input_{n,a}.ctbin (client-encrypted);
//             else  → he_chain/ct/layer{i-1}_out_n.ctbin (a re-derived from n)
//   3. run fused_layer_chain(i), TIME it (wall seconds), peak device memory
//   4. SAVE out.n as ciphertext → he_chain/ct/layer{i}_out_n.ctbin
//      (overwrites — only the LATEST checkpoint is kept)
//   5. write he_chain/layer{i}_server.txt (seconds, peak GiB, key-load seconds)
//
// Returns true on success.
bool run_bert_step(std::size_t layer_id, const std::string& task);

// FFN-only latency/peak sweep over OBELISK_FFN_CHUNK_K (layer 0, synthetic n1).
// Single-process harness (client role).
bool run_bert_ffn_sweep(const std::string& task);

// Cross-process ciphertext round-trip validation (cheap — no layer run).
//   run_ct_roundtrip_save : keygen + encrypt a deterministic tensor → disk.
//   run_ct_roundtrip_load : (fresh process) load sk + ct → decrypt → compare.
// Confirms a ct round-trips across a 2-process DISK boundary; cos ≈ 1.0.
bool run_ct_roundtrip_save(const std::string& task);
bool run_ct_roundtrip_load(const std::string& task);

// --bert-decrypt-layer <i> --task <t>   (client)
// Load an already-saved layer-i output ciphertext checkpoint from disk, decrypt
// it with the client's secret key, and write the result as .npy for the
// divergence guard and the task score (Python head). Also reports the
// deviation from the plaintext reference and appends it, with the server
// step's time, to he_chain/results_ct.csv. Does NOT re-run the layer.
//
//   Reads:  he_chain/ct/layer{i}_out_{n,a}.ctbin  (must already exist)
//           he_chain/keys/secret_key.txt            (persisted by --bert-keygen)
//           cascade_ref/layer{i}_ref_{n,a}.npy      (optional)
//   Writes: he_chain/layer{i}_he_{n,a}.npy          shape [256,128,768] float64
//
// Returns true if both files were written and the decrypted values are finite.
bool run_bert_decrypt_layer(std::size_t layer_id, const std::string& task);

// --bert-head --task <t>   (server)
// Load layer11's ct_n checkpoint (γ-folded LN2_out, L=15 in the cascade — the
// head's input) and run pipeline::cls_head (pooler → tanh(poly) → classifier),
// entirely on ciphertext (only the relinearization key is loaded; no secret
// key). Weights: folded_12L
// bundle (pooler_W_folded/pooler_b_folded/classifier_W/classifier_b, layer11's
// γ fold ③ already baked into pooler_W_folded) + per-task tanh calibration
// (tanh_window.npy [1], tanh_coeffs.npy [16 or 32]).
//
//   Reads:  he_chain/ct/layer11_out_n.ctbin        (must already exist — run
//           --bert-step 11 --task t first; run --bert-head BEFORE deleting it)
//           he_chain/eval_keys/relin.key
//           folded_12L/{pooler_W_folded,pooler_b_folded,classifier_W,classifier_b}.npy
//           {tanh_window,tanh_coeffs}.npy
//   Writes: he_chain/ct/head_logits.ctbin           n_labels ciphertexts
//
// Returns true on PASS (weight/level validation + cls_head succeed).
bool run_bert_head(const std::string& task);

// --bert-decrypt-logits --task <t>   (client)
// Load the saved logit ciphertext (from --bert-head) and decrypt it to .npy.
// Does NOT re-run the head. decrypt_tensor only needs ctx.secret_key() +
// encoder() — no evaluation key.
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
// Single-process harness (client role). Composite gate for pipeline::cls_head on REAL cascade data. Re-encrypts the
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

// --qkt-score <i> --task <t>   (single-process harness, client role)
// Load layer-i's INPUT ciphertext (i==0: embedding; else layer{i-1}_out_{n,a})
// and run qkv+qkt ONLY (~50 s), then decrypt each head's REAL QK^T ct, convert
// the folded value to the true attention logit (score = folded · denom, denom =
// 64 for layer 2 else 32), record masked per-head score min/max, and append rows
// to he_chain/qkt_score_table.csv (layer,head,score_min,score_max). Exits the
// layer early after qkt (the env-gated hook in attention_full_chain throws). Run
// once per layer i=0..11. Returns true on success.
bool run_qkt_score(std::size_t layer_id, const std::string& task);

}  // namespace obelisk

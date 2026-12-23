#pragma once

// Pipeline gate for ffn/1_intermediate.
//
// Loads LN1_out.npy as input X, encrypts column-packed, mod-switches to
// L=10 (the FFN intermediate entry level), runs
// pipeline::ffn_intermediate(X, W_inter, 3072), decrypts, compares to
// Y_inter.npy (no-bias reference).
//
// PASS = matmul_ptct gate thresholds (cosine ≥ 0.99999, mean|e| ≤ 5e-2,
// max|e| ≤ 5e-2).
//
// Triggered from tests/main.cu via `--ffn-intermediate`.

namespace obelisk {

bool run_ffn_intermediate_check();

// 5-dataset chain validation. Loads `<ds>/8_layernorm1/LN1.ctbin` (saved by
// `--layernorm1-5ds`, at L=14 per the L_max=14 design), mod-switches to L=14
// if higher, runs `pipeline::ffn_intermediate` once (matmul_ptct, single
// rescale → L=13), decrypts, compares slot-wise against `Y_inter.npy` per
// dataset. On PASS, saves `<ds>/9_ffn_intermediate/Y_inter.ctbin` at L=13 so
// the next FFN stage (bias_add → GELU) can chain. W_inter is universal
// (BERT layer-0 intermediate weight) — loaded once from
// `reference/data/bert_base/layer0/W_inter.npy`.
//
// Triggered via `--ffn-intermediate-5ds`. Returns true iff every dataset
// passes the matmul_ptct accuracy gate (cosine ≥ 0.99999, mean|e| ≤ 5e-2,
// max|e| ≤ 5e-2).
bool run_ffn_intermediate_check_5ds();

}  // namespace obelisk

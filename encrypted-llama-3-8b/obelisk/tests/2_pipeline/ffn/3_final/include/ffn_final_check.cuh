#pragma once

// Hand-runnable accuracy gate for pipeline::ffn_final (FFN FC2).
//
// Loads GELU_clipped_ref.npy (the fixed-polynomial GELU's plain mirror = FC2 input)
// + W_outer.npy, encrypts the input, mod-switches to L=15, runs ffn_final,
// decrypts, compares against Y_outer.npy (no-bias reference).
//
// Returns true on PASS, false on FAIL. Prints metrics to stdout.

namespace obelisk {

bool run_ffn_final_check();

// 5-dataset chain validation. Loads `<ds>/10_ffn_gelu/GELU_out.ctbin` at L=3
// (saved by --ffn-gelu-5ds), runs `pipeline::ffn_final` (matmul_ptct, single
// rescale → L=2), decrypts, compares slot-wise against `Y_outer.npy` per
// dataset. On PASS, saves `<ds>/11_ffn_final/Y_outer.ctbin` at L=2 so the
// next FFN stage (residual addition + LN2) can chain. W_outer is universal
// (BERT layer-0 FC2 weight) — loaded once from
// `reference/data/bert_base/layer0/W_outer.npy`.
//
// Triggered via `--ffn-final-5ds`. Returns true iff every dataset passes
// the chain accuracy gate (cosine ≥ 0.999, mean|e| ≤ 0.1, max|e| ≤ 2.0).
bool run_ffn_final_check_5ds();

}  // namespace obelisk

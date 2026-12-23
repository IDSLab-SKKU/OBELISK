#pragma once

// 5-dataset chain validation for ffn/2_gelu.
//
// Loads `<ds>/9_ffn_intermediate/Y_inter.ctbin` (saved by --ffn-intermediate-5ds,
// at L=13 with W_inter pre-folded by 1/64), runs `pipeline::ffn_gelu`
// (bias_add(b_inter/64) + THOR composite GELU), decrypts, compares slot-wise
// against `GELU_out.npy` per dataset (= erf-GELU(Inter)). On PASS, saves
// `<ds>/10_ffn_gelu/GELU_out.ctbin` at L=3 so the next FFN stage
// (ffn_final) can chain.
//
// b_inter is universal (BERT layer-0 FC1 bias) — loaded once from
// `reference/data/bert_base/layer0/b_inter.npy`.
//
// Triggered via `--ffn-gelu-5ds`.

namespace obelisk {

bool run_ffn_gelu_check_5ds();

}  // namespace obelisk

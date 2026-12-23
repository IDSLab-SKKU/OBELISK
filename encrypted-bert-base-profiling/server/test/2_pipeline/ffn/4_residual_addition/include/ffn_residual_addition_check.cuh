#pragma once
// 5-dataset chain gate for pipeline::ffn_residual_addition.
//   loads <ds>/11_ffn_final/Y_outer.ctbin (L=2) + b_outer fold + <ds>/8_layernorm1/LN1.ctbin (skip)
//   → ResFFN = LN1 + (Y_outer + b_outer) → vs reference/data/<ds>/ResFFN.npy
//   on PASS saves <ds>/12_ffn_residual/ResFFN.ctbin (L=2). Trigger: --ffn-residual-5ds
namespace obelisk { bool run_ffn_residual_addition_check_5ds(); }

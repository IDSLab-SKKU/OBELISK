#pragma once
// Gates for pipeline::ffn_layernorm2 (L=2-entry u_i-BTS LN2).
//   run_ffn_layernorm2_check()      — standalone bert_base/layer0 (encrypt ResFFN.npy → L=2). --ffn-layernorm2
//   run_ffn_layernorm2_check_5ds()  — 5-dataset chain: <ds>/12_ffn_residual/ResFFN.ctbin (L=2)
//                                     → LN2 (affine) → vs LN2_out.npy, save 13_ffn_layernorm2/LN2_out.ctbin.
//                                     Trigger: --ffn-layernorm2-5ds
namespace obelisk {
bool run_ffn_layernorm2_check();
bool run_ffn_layernorm2_check_5ds();
}  // namespace obelisk

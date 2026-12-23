#pragma once

// Accuracy gate for 2_pipeline/ffn_llama — LLaMA-3-8B layer-0 SwiGLU FFN
// assembled END-TO-END and gated on ffn_out.npy (obelisk_llama --ffn-llama).
//
// A CLEAN LLaMA-generality datapoint: reuses the already-passing silu block
// (cos 0.999991) + matmul_ptct, with NO causal_softmax / NO BTS involvement.
//
// Input  = the gamma-free rmsnorm2 block output (rmsnorm2_out.npy / (256·γ_post)),
//          broadcast over batch, encrypted fresh at entry level L (documented in
//          the .cu). Folded W_gate/W_up carry the 256·γ_post back; W_gate also
//          carries the silu 1/8 prescale (so matmul emits s = gate/8 directly).
// Flow   = per K-chunk: gate=matmul(W_gate/8)→silu → up=matmul(W_up) →
//          h=gate⊙up (ct·ct) → drain h→L3 → W_down accumulate.
// Gate   = ffn_out aggregate cosine ≥ 0.999 AND all-finite AND max|out| < 100.
// Cross-check = a subset of chunks' swiglu (= silu(gate)⊙up) vs swiglu.npy.

namespace obelisk {

bool run_ffn_llama_check();

}  // namespace obelisk

#pragma once

// Accuracy gate for 2_pipeline/causal_attention — LLaMA-3-8B layer-0 GQA
// decoder self-attention assembled END-TO-END and gated on attn_out.npy.
//
// THE decisive experiment: does the KNOWN-MARGINAL v1 causal_softmax (aggregate
// cos ~0.99, safe-side under-normalized) wash out in the V-weighted attention
// output, or does it dominate? Answer decides whether the causal_softmax
// boot-fix is mandatory.
//
// Input  = the gamma-free rmsnorm block output (rmsnorm1_out.npy / (256·γ)),
//          broadcast over batch, encrypted, delivered at L=16 (softmax L_in=13
//          + qkv/rope/qkt = 3 levels) — fresh encryption, no gate-entry BTS.
// Flow   = qkv (folded DevWeights, 1/√HD·1/32 in Wq) → rope → qkt_gqa →
//          v1 causal_softmax (L13→3) → sm_v_gqa → out_proj accumulate.
// Gate   = attn_out aggregate cosine ≥ 0.999 AND all-finite AND max|out| < 100.
//          The exact cosine is the deliverable even on FAIL.
// Cross-check = a subset of heads' in-context softmax probs vs softmax.npy.

namespace obelisk {

bool run_causal_attention_check();

}  // namespace obelisk

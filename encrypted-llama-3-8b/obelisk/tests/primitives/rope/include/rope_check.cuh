#pragma once

// Accuracy gate for the primitives/rope RoPE primitive.
//
// Loads the PRE-rope q/k (results/rope_q_in.npy, rope_k_in.npy — dumped by
// reference/pytorch_refs/llama/dump_rope_io.py), broadcasts each single-sequence
// fixture over the packing batch, encrypts per head at a modest level, applies
// primitives::rope with the committed cos/sin tables (weights/rope_cos.npy,
// rope_sin.npy), decrypts lane 0, and compares per-head cosine vs the POST-rope
// fixtures (results/rope_q.npy, rope_k.npy).
//
// Gate: all finite AND per-head cosine >= 0.99999 (both Q and K) AND
// L_out == L_in - 1.

namespace obelisk {

bool run_rope_check();

}  // namespace obelisk

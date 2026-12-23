#pragma once

namespace obelisk {

// Full self-attention sub-layer chain runner (5-dataset).
//
// Unlike the per-stage `*_check_5ds` tests which load each stage's input from
// the previous stage's *saved ctbin* on disk, this runner does the entire
// attention sub-layer end-to-end **in memory**: it loads only the encoder
// input (X.ctbin) and the plaintext weights, then runs all 7 pipeline stages
// in sequence without any ctbin save/load between stages:
//
//   X ──► qkv ──► bias_add(Q,K,V) ──► qkt ──► softmax(per-head) ──► sm_v
//      └► (kept for residual)                                          │
//   ResAttn ──► bts_attn ──► layernorm1 ──► LN1                       │
//        ▲                                                             │
//        └─── self_output_projection ◄──────────────────────────────────┘
//
// Per dataset: full attention takes ≈ 4-5 minutes (dominated by BTS at L=1→16).
// The Bts engine and ctx are constructed once across all 5 datasets.
//
// Compared against `reference/data/<ds>/LN1.npy` (= the final post-LN1 plain
// reference). Per-stage latencies are reported so the long pole is visible.
bool run_attention_full_check_5ds();

}  // namespace obelisk

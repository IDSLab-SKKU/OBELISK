#pragma once

// Pipeline gate for attention/1_qkv_projection.
//
// Loads bert_embed.npy as X, encrypts column-packed, modswitches ct_X down
// to L=14, runs pipeline::qkv_projection with bert_base config (12 heads x
// 64 dim), then decrypts Q/K/V and compares to Y_{Q,K,V}.npy reference
// (no-bias variants — matches qkv_projection's contract).
//
// PASS = every projection meets the cosine / mean / max thresholds from
// the matmul_ptct check (qkv_projection inherits that contract).
//
// Triggered from tests/main.cu via `--qkv-projection`.

namespace obelisk {

bool run_qkv_projection_check();

}  // namespace obelisk

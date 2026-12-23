#pragma once

// Q/K/V projection accuracy + latency gate for `matmul_ptct`.
//
// Loads bert_embed.npy as X, encrypts column-packed, then for each of
// {W_Q, W_K, W_V} runs the block, decrypts, and compares to Y_*.npy.
//
// PASS = every projection meets cosine / mean / max thresholds defined in
// the matmul_ptct check.
//
// Triggered from tests/main.cu via `--matmul-ptct`.

namespace obelisk {

bool run_matmul_ptct_check();

// FULL vs VANILLA matmul ablation (latency + peak GPU memory + cosine) on the
// QKV (768→768) and Intermediate (768→3072) shapes. Triggered via
// `--matmul-ablation`. Runs both code paths in-process (toggles the
// OBELISK_MATMUL_VANILLA env per measurement).
bool run_matmul_ablation();

}  // namespace obelisk

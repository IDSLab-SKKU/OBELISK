#pragma once

// End-to-end accuracy + peak-memory gate for models::bert::fused_layer.
// Mirrors single_layer_check (same fixtures / keys / X / LN2_out.npy gate) but
// runs the per-head fused layer and reports the measured GPU peak so the memory
// win over the single_layer baseline (66.5 GiB) is visible.
//
//   run_fused_layer_check()  — bert_base/layer0, cos ≥ 0.9999 vs LN2_out.npy.

#include "fused_layer.cuh"   // models::bert::Fused{AttnHead,FfnChunk}Weights

#include <string>

namespace obelisk {

bool run_fused_layer_check();

// 2-layer dual+fold cascade (folded_12L) — per-layer peak + layer0 cos.
bool run_fused_chain_check();

// Full N-layer (default 12) fused cascade, keys built once, for per-op peak
// memory profiling (OBELISK_DETPEAK=1 + OBELISK_SINGLE_LAYER_TRACE=1). No
// accuracy gate — the memory profile is value-independent.
bool run_fused_chain_peak();

// Weight-slicing helpers (external linkage so bert_check can reuse them to build
// per-head / per-chunk fused weights for the OBELISK_FUSED_CHAIN path).
models::bert::FusedAttnHeadWeights build_head_weights(const std::string& folded_dir);
models::bert::FusedFfnChunkWeights build_ffn_chunk_weights(const std::string& folded_dir);

}  // namespace obelisk

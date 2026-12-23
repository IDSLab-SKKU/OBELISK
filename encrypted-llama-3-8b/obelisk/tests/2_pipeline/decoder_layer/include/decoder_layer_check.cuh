#pragma once

// Gate for 2_pipeline/decoder_layer — one full pre-norm LLaMA-3-8B layer-0,
// assembled end-to-end (rmsnorm1 → causal_attention → residual → rmsnorm2 →
// ffn_llama → residual) on the boot-fed level schedule, gated on layer_out.npy.
// Cross-checks post_res1 / rmsnorm2_out / ffn_out against their fixtures.

namespace obelisk {

bool run_decoder_layer_check();

// LLaMA-3-8B multi-layer cascade (BOUNDARY boot between layers). max_layers ∈ [1,32];
// gate = final layer cosine vs cascade/hidden/layer{N-1}_out.npy.
bool run_llama_cascade_check(int max_layers = 32);

// LLaMA-3-8B SST-2 accuracy run: 256 prompt-based examples through the HE
// decoder + last-token label-token head. max_layers ∈ [1,32] (accuracy only
// meaningful at 32). Gate = final last-token cosine vs plaintext reference.
// Rolling 1-layer checkpoint + resume: OBELISK_LLAMA_CKPT_DIR / OBELISK_LLAMA_RESUME.
bool run_llama_sst2_check(int max_layers = 32);

// Cross-process smoke for the sst2 checkpoint chain (sk save/load + ct_io at
// the checkpoint level). Run --llama-ckpt-smoke-save, then in a NEW process
// --llama-ckpt-smoke-load; the load phase gates on decrypt cos ≥ 0.999999.
bool run_llama_ckpt_smoke(bool load_phase);

// Offline inspector: decrypt the newest checkpoint in OBELISK_LLAMA_CKPT_DIR
// and print sink/bulk value ranges (divergence bisection aid).
bool run_llama_ckpt_inspect();

}  // namespace obelisk

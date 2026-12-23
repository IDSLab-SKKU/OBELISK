#pragma once

// Pipeline: decoder_layer — one full pre-norm LLaMA decoder layer (Phase-3).
//
//   h   = x + causal_attention( rmsnorm1(x) )
//   out = h + ffn_llama( rmsnorm2(h) )
//
// The layer OWNS the residual copies (raw x / raw h, pre-lowered) and the THREE
// hidden-wide boots that close the boot-fed level schedule (the standalone
// attention needs its input at L16, but a boot ceiling is only L16 and rmsnorm
// consumes levels). Resolution used:
//
//   BOOT #1 (hidden-wide) : lift rmsnorm1's normed output → L16 (attention entry)
//   BOOT #2 (post-softmax): INSIDE causal_attention (OBELISK_CAUSAL_ATTN_POST_SM_BTS),
//                           lift probs → ceiling so the renorm softmax can run at
//                           low L_in without sm_v/W_O underflow
//   BOOT #3 (hidden-wide) : lift post_res1 (= x + attn) → L16 for rmsnorm2
//
// rmsnorm2 runs with its norm-internal partial BTS (single-ct r boot) so the FFN
// side needs no extra hidden-wide boot.
//
// decoder_preset throughout (re-allocated compute/boot split, total_level 29).
// Weights arrive PRE-FOLDED (γ(rms1)→W_qkv, γ(rms2)→W_gate/up, 1/√HD & softmax
// prescale →W_q, silu 1/8 →W_gate). Parameterized by DecoderShapeConfig +
// batch/seq/inter/chunk_k — no hardcoded 4096/32/14336.

#include "bts.cuh"
#include "causal_attention.cuh"      // CausalAttnWeights, DecoderShapeConfig
#include "ckks_context.cuh"
#include "codec.cuh"                  // obelisk::Tensor
#include "ffn_llama.cuh"             // FfnLlamaWeights
#include "rmsnorm.cuh"               // blocks::rmsnorm::RmsnormCoeffs

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Folded, VRAM-resident weights + invsqrt tables for one decoder layer.
struct DecoderLayerWeights {
    CausalAttnWeights                    attn;          // Wq/k/v/o (rms1 γ folded in)
    FfnLlamaWeights                      ffn;           // Wgate/up/down (rms2 γ folded in)
    blocks::rmsnorm::RmsnormCoeffs       rms1_coeffs;   // invsqrt init (rms1 prescale/eps)
    blocks::rmsnorm::RmsnormCoeffs       rms2_coeffs;   // invsqrt init (rms2 prescale/eps)
    std::vector<std::vector<double>>     cos_rows;      // RoPE cos [HD/2][seq]
    std::vector<std::vector<double>>     sin_rows;      // RoPE sin [HD/2][seq]
};

struct DecoderLayerConfig {
    DecoderShapeConfig shape;                 // GQA shape (NH/NKV/HD)
    std::size_t        batch    = 256;
    std::size_t        seq_len  = 128;
    std::size_t        layer_id = 0;
    std::size_t        inter    = 14336;      // FFN intermediate dim
    std::size_t        chunk_k  = 128;        // FFN K-chunk
    double             softmax_C = 268435456.0;
    std::size_t        attn_heads_per_iter = 1;
};

// Optional cross-check sinks (each, if non-null, receives a decrypted-later COPY
// of the intermediate ct tensor). Keep them for the gate; nullptr in production.
struct DecoderLayerCaptures {
    Tensor* post_res1    = nullptr;   // = x + attn  (fixture: post_res1.npy)
    Tensor* rmsnorm2_out = nullptr;   // = rmsnorm2(h) gamma-free (fixture: rmsnorm2_out.npy)
    Tensor* ffn_out      = nullptr;   // = ffn_llama(...) (fixture: ffn_out.npy)
};

// Run one decoder layer. `x` (H column-packed ct, all same level/scale, expected
// L≈16) is consumed by move. Returns layer_out (H ct @ ~L2, canonical scale).
Tensor decoder_layer(CkksContext&               ctx,
                     Bts&                       bts,
                     Tensor                     x,
                     const DecoderLayerWeights& w,
                     const DecoderLayerConfig&  cfg,
                     DecoderLayerCaptures*      cap = nullptr);

}  // namespace obelisk::pipeline

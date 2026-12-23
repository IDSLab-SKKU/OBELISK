#pragma once

// Pipeline: attention/1_qkv_projection — bundles the three Pt-Ct projections
//   Y_Q = X · W_Q,  Y_K = X · W_K,  Y_V = X · W_V
// that feed the multi-head attention block. No bias here — bias_add is a
// separate block. No multi-head reshape either: with col-wise packing the
// reshape from [B, S, H] to [B, NH, S, HD] is a *free* reinterpretation
// (ct[h*head_dim + d] is hidden dim d of head h). Downstream consumers
// (matmul_ctct for QK^T, AttnOut, ...) read the same Tensor and slice
// per-head using `num_heads / head_dim` from the config below.
//
// Performance note: we deliberately call matmul_ptct three times at the
// *full* `[H_in × H_out]` shape — not 12 separate head-shaped (768 × 64)
// matmuls. The full-shape kernel saturates the GPU better; the head split
// is free downstream (measured faster on H200 than head-shaped calls).

#include "ckks_context.cuh"
#include "codec.cuh"            // Tensor = std::vector<PhantomCiphertext>
#include "attention_config.cuh" // obelisk::AttentionConfig + bert_base_attention()
#include "matmul_ptct.cuh"      // blocks::DevWeight (resident plain-weight variant)

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Output of qkv_projection: three column-packed tensors, all at the same
// chain level (= input level − 1, after one rescale) and the same scale
// (= input.scale, matmul_ptct settles it). Each has cfg.hidden() ct's.
struct QKV {
    Tensor q;
    Tensor k;
    Tensor v;
};

// Compute Y_Q / Y_K / Y_V (no bias) for one attention block.
//
//   ctx       : shared CKKS context
//   input     : `H_in` column-packed ciphertexts (e.g. 768 from the previous
//               LayerNorm or the embedding output). All must share level + scale.
//   W_Q/K/V   : flat row-major `[H_in × cfg.hidden()]` plain matrices, e.g.
//               bert_base/layer0/W_Q.npy after `bert_weights.py` (transposed to
//               OBELISK's matmul convention).
//   cfg       : attention shape; cfg.hidden() must match each W's column count.
//   v_target_L: when > 0 AND < input.level, the V projection runs on a copy of
//               `input` first modswitched DOWN to (v_target_L + 1), so V is born
//               at L=v_target_L instead of input.level−1. V is only consumed by
//               sm_v (one ct·ct, after softmax) which aligns it DOWN to the
//               probs level (≤3) anyway — carrying V at the full Q/K level wastes
//               memory and the V matmul wastes RNS limbs. Q/K are untouched (they
//               feed the deep QK^T chain). Lossless: modswitch + lower-limb matmul
//               decrypt-match the high-level V. Must pick v_target_L ≥ the softmax
//               output level (else sm_v's align-DOWN can't raise V → level throw).
//               0 (default) = legacy behaviour (all three at input.level−1).
//
// Throws if W sizes / input length don't match cfg.hidden() / input.size().
QKV qkv_projection(CkksContext& ctx,
                   const Tensor& input,
                   const std::vector<double>& W_Q,
                   const std::vector<double>& W_K,
                   const std::vector<double>& W_V,
                   const AttentionConfig& cfg,
                   std::size_t v_target_L = 0);

// Resident-weight variant: W_Q/K/V are VRAM-resident folded DevWeights (built
// once at model init). Same outputs as the host-vector overload — the matmul
// just derives W_rns on-GPU instead of building+H2D'ing it per call.
// v_target_L: same V-level optimization as the host overload (0 = legacy).
QKV qkv_projection(CkksContext& ctx,
                   const Tensor& input,
                   const blocks::DevWeight& W_Q,
                   const blocks::DevWeight& W_K,
                   const blocks::DevWeight& W_V,
                   const AttentionConfig& cfg,
                   std::size_t v_target_L = 0);

}  // namespace obelisk::pipeline

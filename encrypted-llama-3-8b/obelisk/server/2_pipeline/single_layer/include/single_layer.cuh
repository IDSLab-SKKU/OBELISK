#pragma once

// Pipeline: single_layer — full BERT encoder layer composition.
//
// One function call running every stage in order:
//
//   X → qkv_projection → bias_add(Q/K/V) → qkt → softmax → sm_v → BTS×768
//     → self_output_projection → bias_add(O) → +residual(X) → LN1
//     → ffn_intermediate → bias_add → gelu → ffn_final → bias_add
//     → +residual(LN1) → LN2 → out
//
// The block contains NO new algorithm code — it sequences
// the existing attention/ffn/normalization blocks with explicit
// modswitch/BTS alignment between stages.

#include "attention_config.cuh"   // obelisk::AttentionConfig
#include "bts.cuh"                // obelisk::Bts
#include "ckks_context.cuh"
#include "codec.cuh"              // obelisk::Tensor
#include "ln_output.cuh"          // obelisk::blocks::LnDual
#include "matmul_ptct.cuh"        // blocks::DevWeight (VRAM-resident plain weights)

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Weights for one encoder layer. Matmul weights are VRAM-resident DevWeights
// (built ONCE at model init from a Python-prefolded bundle — see
// dump_folded_weights.py). single_layer does NO folding at run time: W_Q/W_K
// are pre-folded ×qk_matrix_fold_scale, W_inter pre-folded ×1/64 (THOR GELU
// input). Biases / LN γ,β stay host vectors (cheap broadcast). b_Q/b_K are
// pre-folded ×qk_fold; b_inter is RAW (ffn_gelu folds it ×1/64 internally).
// Move-only (DevWeight owns device memory).
struct SingleLayerWeights {
    blocks::DevWeight   W_Q, W_K, W_V;           // [H × H], W_Q/W_K folded
    std::vector<double> b_Q, b_K, b_V;           // [H], b_Q/b_K folded
    blocks::DevWeight   W_O;                      // [H × H], raw
    std::vector<double> b_O;                      // [H]
    std::vector<double> LN1_gamma, LN1_beta;      // [H]
    blocks::DevWeight   W_inter;                  // [H × intermediate], ×1/64
    std::vector<double> b_inter;                  // [intermediate], RAW
    blocks::DevWeight   W_outer;                  // [intermediate × H], raw
    std::vector<double> b_outer;                  // [H]
    std::vector<double> LN2_gamma, LN2_beta;      // [H]
    double eps;                                    // LayerNorm ε (1e-12 BERT default)
};

// Run one full BERT encoder layer in CKKS.
//
//   ctx       — shared CKKS context.
//   bts       — shared Bts engine. Used by softmax (12 calls), BTS #1
//               (cfg.hidden() calls), LN1 (2 calls), LN2 (cfg.hidden() + 2
//               calls). Total ≈ 1552 apply() invocations per layer.
//   input     — `[batch, seq, hidden]` column-packed Tensor. Block takes
//               ownership (by value). The caller's tensor is left in an
//               unspecified state — pass `std::move(...)` to avoid the
//               deep copy.
//   w         — plain weights / biases / LN params (see struct above).
//   cfg       — attention shape (BERT-base = {12, 64} → hidden = 768).
//   batch, seq_len — slot decomposition; batch · seq_len == sparse_slots.
//   layer_id     — encoder layer index (0–11); selects sm1 vs sm2 softmax.
//
// Output: `[hidden]` ct column-packed, at L=14 (= LN2's output level),
// scale = canonical 2^46.
//
// Throws if:
//   - input.size() != cfg.hidden()
//   - any weight tensor size doesn't match (W_Q.size() != hidden·hidden, ...)
//   - batch · seq_len != ctx.params().sparse_slots
Tensor single_layer(CkksContext&                ctx,
                     Bts&                        bts,
                     Tensor                      input,
                     const SingleLayerWeights&  w,
                     const AttentionConfig&      cfg,
                     std::size_t                 batch,
                     std::size_t                 seq_len,
                     std::size_t                 layer_id = 0);

// Chainable encoder layer for the 12-layer incremental cascade.
//
//   in.n / in.a — the dual state from the previous layer's LN2 (n = normalized,
//                 folded-matmul path; a = affine, residual path). Layer 0:
//                 caller sets in.n = in.a = embedding. Both consumed (moved).
//   layer_id    — routes the LN2 version (wide iff layer_id ∈ {2..10}) and the
//                 softmax variant (sm2 iff layer_id == 2, handled in
//                 attention_full_chain → softmax).
//
// Internals:  QKV/W_inter consume in.n; LN1 residual uses in.a; LN1 → (n1,a1);
//             FFN consumes n1; LN2 residual uses a1; LN2 → (n2,a2).
// Output: LnDual (n2 @ L=15, a2 @ L=14).
//
//   key_mask — OPTIONAL public 0/1 attention padding mask over KEY positions,
//              anti-diag slot-packed (slot[sk·batch+b] = mask[b, key=sk]); size =
//              batch·seq_len. Forwarded verbatim to attention_full_chain → softmax
//              (level-free per-ct multiply). Padding masking is REQUIRED for the
//              cascade (−43pp without it). nullptr → no masking (e.g. single-input
//              isolation runs where every position is real).
blocks::LnDual single_layer_chain(CkksContext&               ctx,
                                  Bts&                       bts,
                                  blocks::LnDual             in,
                                  const SingleLayerWeights&  w,
                                  const AttentionConfig&     cfg,
                                  std::size_t                batch,
                                  std::size_t                seq_len,
                                  std::size_t                layer_id,
                                  const std::vector<double>* key_mask = nullptr);

}  // namespace obelisk::pipeline

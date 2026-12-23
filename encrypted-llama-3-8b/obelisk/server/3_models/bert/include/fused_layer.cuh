#pragma once

// 3_models/bert — single BERT encoder layer with per-head FUSED attention.
//
// Same I/O contract and numerics as pipeline::single_layer, but the attention
// sub-layer is computed one head at a time (project Q/K/V_head → QK^T → softmax
// → ×V → accumulate → free) so full Q/K and the full 1536-ct QK^T score tensor
// are never simultaneously resident. Goal: lower peak GPU memory below the
// single_layer baseline (measured 66.5 GiB) at identical accuracy (cos ≥ 0.9999
// vs LN2_out.npy).
//
// Increment 1 (this version): attention is the per-head inline loop; the
// post-attention (W_O → +residual → BTS#1 → LN1) and FFN reuse the existing
// validated 2_pipeline blocks. Later increments inline the FFN K-chunk pipeline
// and bootstrap chunking.

#include "attention_config.cuh"   // obelisk::AttentionConfig
#include "bts.cuh"                // obelisk::Bts
#include "ckks_context.cuh"
#include "codec.cuh"              // obelisk::Tensor
#include "matmul_ptct.cuh"        // obelisk::blocks::DevWeight
#include "single_layer.cuh"       // obelisk::pipeline::SingleLayerWeights

#include <cstddef>
#include <functional>
#include <vector>

namespace obelisk::models::bert {

// Grouped Q/K/V projection weights for the fused attention loop. Built ONCE
// from the folded [hidden × hidden] attention weights, sliced into num_heads/N
// GROUPS of N = fused_heads_per_iter() heads: group g takes the contiguous
// column block [g·N·head_dim, (g+1)·N·head_dim) of W_Q/W_K/W_V → a
// [hidden × N·head_dim] DevWeight (so a whole group's Q/K/V is one wide matmul,
// never the full hidden-wide tensor). Biases slice the same way. N=1 ⇒ one entry
// per head (strict per-head); N=num_heads ⇒ a single full-width entry. DevWeight
// is move-only ⇒ this struct is too.
struct FusedAttnHeadWeights {
    std::vector<blocks::DevWeight>    Wq, Wk, Wv;   // [num_groups] of [hidden × N·head_dim]
    std::vector<std::vector<double>>  bq, bk, bv;   // [num_groups] of [N·head_dim]
    // Optional per-group row-slice of W_O ([N·head_dim × hidden]) for the
    // OBELISK_FUSED_WO_PERHEAD variant: folds the output projection INTO the
    // head loop as a partial sum (attn_out = Σ_g out_g · W_O[rows g]), so the
    // cross-head accumulator lives at L1 (W_O output) instead of attn_concat at
    // L2 (sm_v output). Empty ⇒ deployed concat-then-project path. Same row
    // blocks as Wq's column blocks.
    std::vector<blocks::DevWeight>    Wo;           // [num_groups] of [N·head_dim × hidden]
};

// Pre-sliced FFN weights for the K-chunk pipeline. Built ONCE from the folded
// W_inter [hidden × H_inter] / W_outer [H_inter × hidden] with K =
// fused_ffn_chunk_k():
//   W1[g] = columns [g·K, (g+1)·K) of W_inter → [hidden × K]   (FC1 chunk, strided)
//   W2[g] = rows    [g·K, (g+1)·K) of W_outer → [K × hidden]   (FC2 chunk, contiguous)
//   b1[g] = b_inter[g·K, (g+1)·K)
// K = H_inter ⇒ a single full-width entry (= the original block-reuse FFN).
struct FusedFfnChunkWeights {
    std::vector<blocks::DevWeight>    W1, W2;   // [num_chunks]
    std::vector<std::vector<double>>  b1;       // [num_chunks] of [K]
};

// Run one BERT encoder layer with per-head fused attention.
//   input : [batch, seq, hidden] column-packed Tensor (taken by value; move it).
//   w     : full-layer weights — W_O / FFN / LN consumed as-is (full hidden).
//   hw    : per-head sliced Q/K/V weights for the fused attention loop.
//   output: [hidden] ct column-packed at L=14, canonical scale.
// Numerically identical to pipeline::single_layer (same level/scale schedule).
obelisk::Tensor fused_layer(obelisk::CkksContext&                         ctx,
                            obelisk::Bts&                                 bts,
                            obelisk::Tensor                               input,
                            const obelisk::pipeline::SingleLayerWeights&  w,
                            const FusedAttnHeadWeights&                   hw,
                            const FusedFfnChunkWeights&                   fw,
                            const obelisk::AttentionConfig&               cfg,
                            std::size_t                                   batch,
                            std::size_t                                   seq_len,
                            std::size_t                                   layer_id = 0);

// Cascade variant: dual (n, a) in/out for the 12-layer chain. Mirrors
// pipeline::single_layer_chain (in.n → QKV/W_inter with γ/β folded; in.a →
// residual; LN1/LN2 emit dual) but with the per-head attention + K-chunk FFN +
// lean-LN memory path of fused_layer. Weights are the affine-FOLDED bundle
// (folded_12L): hw = per-head slices of folded W_Q/K/V, fw = per-chunk slices of
// folded W_inter (γ folded in). Use to measure the true multi-layer cascade peak
// (layer-to-layer it holds in.n + in.a, unlike the standalone fused_layer).
obelisk::blocks::LnDual fused_layer_chain(
    obelisk::CkksContext&                         ctx,
    obelisk::Bts&                                 bts,
    obelisk::blocks::LnDual                       in,
    const obelisk::pipeline::SingleLayerWeights&  w,
    const FusedAttnHeadWeights&                   hw,
    const FusedFfnChunkWeights&                   fw,
    const obelisk::AttentionConfig&               cfg,
    std::size_t                                   batch,
    std::size_t                                   seq_len,
    std::size_t                                   layer_id,
    const std::vector<double>*                    key_mask = nullptr,
    // Deferred residual operand: when set, in.a is NOT taken from the LnDual (pass
    // it empty) and is instead obtained by calling load_in_a() at the residual —
    // AFTER the attention loop frees in.n. Keeps in.a (1.5 GiB @ L2) off the
    // attention-bootstrap peak (the binding high-water). A single deferred load
    // (disk→GPU / fresh encrypt), NOT a host offload/reload. nullptr ⇒ legacy
    // behavior (in.a taken from the LnDual, drained at entry).
    std::function<obelisk::Tensor()>              load_in_a = nullptr,
    // Attention residual RE-DERIVE (env OBELISK_ATTN_REDERIVE=1, opt-in): the LN2
    // γ,β of the PRODUCING layer (the one that emitted this layer's in.n). When
    // both are non-null and the env flag is set, in.a is not loaded/held but
    // re-derived from in.n at the residual as (γ/P)·in.n + (β/P), mirroring the
    // FFN re-derive. Layer 0 (embedding input) has no producing LN2 → pass nullptr
    // (legacy path). Plaintext, per-hidden [H].
    const std::vector<double>*                    prev_ln2_gamma = nullptr,
    const std::vector<double>*                    prev_ln2_beta  = nullptr,
    // Output-a suppression (the LN2 counterpart of the LN1/FFN re-derive): when
    // false, THIS layer's LN2 emits n2 only (need_a=false) because the NEXT layer
    // re-derives its residual a2 = γ⊙n2+β from n2 after its attention (set that
    // next layer's OBELISK_ATTN_REDERIVE path via prev_ln2_gamma/beta). The
    // returned LnDual then has an empty .a. Keep true (default) for the TERMINAL
    // layer whose a2 is consumed downstream (pooler / final output).
    bool                                          need_out_a = true);

// Heads processed per fused attention iteration (the memory↔latency dial).
// Reads env OBELISK_FUSED_HEADS_PER_ITER; default 1 (strict per-head = minimum
// memory, maximum latency). Clamped to a DIVISOR of num_heads — falls back to 1
// if unset / invalid / not a divisor. N = num_heads reproduces the full
// (single_layer) projection. hw must hold num_heads/N grouped weights for the
// chosen N (built by the caller via the same function — see fused_layer_check).
std::size_t fused_heads_per_iter(std::size_t num_heads);

// FFN intermediate columns processed per chunk (the FFN memory dial). Reads env
// OBELISK_FFN_CHUNK_K (default 128). Clamped to a DIVISOR of h_inter; falls back
// to h_inter (= no chunking, original FFN) if unset/invalid/non-divisor. K ≥ ~64
// keeps the GPU saturated → latency-free. fw must hold h_inter/K chunks for K.
std::size_t fused_ffn_chunk_k(std::size_t h_inter);

}  // namespace obelisk::models::bert

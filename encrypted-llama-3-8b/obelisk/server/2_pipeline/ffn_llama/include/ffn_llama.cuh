#pragma once

// Pipeline: ffn_llama — SwiGLU feed-forward, K-chunk streaming (Phase-3, LLaMA).
//
// Scope: normed hidden tensor in  →  ffn_out (pre-residual) out.
//   ffn_out = ( silu(X·W_gate) ⊙ (X·W_up) ) · W_down
//
// The intermediate dimension (inter, e.g. 14336) is streamed K columns at a
// time (the FFN lifetime lever carried over verbatim from
// 3_models/bert/fused_layer.cu fused_ffn_chunk_k). SiLU and the gate⊙up product
// are strictly element-wise in the intermediate column, and W_down is a sum over
// intermediate columns, so computing gate/silu/up/⊙/W_down per K-column chunk
// and ADDING the partial [H] outputs is a pure re-association of the same sum —
// algorithm-identical for any K dividing inter.
//
// Chunk body (per chunk k, entry level D):
//   1. gate_k = matmul_ptct(input, W_gate[k], K)   # D → D-1  (holds s = gate/8)
//   2. gate_k = silu(gate_k)                        # D-1 → D-6  (5 levels)
//   3. up_k   = matmul_ptct(input, W_up[k], K)      # D → D-1
//   4. h_k    = gate_k ⊙ up_k                       # ct·ct (align + relin + rescale)
//   5. modswitch h_k → drain_target_L (=3)          # exact drain: accumulator stays low
//   6. part_k = matmul_ptct(h_k, W_down[k], H)      # → L2
//      acc  += part_k                               # level-free add
//   output = acc  (H ct @ L2)
//
// WEIGHTS — arrive PRE-FOLDED as VRAM-resident DevWeights (dump_folded_layer0_llama):
//   * W_gate[k] : [H × K] col slice — √S·rms_post_gamma folded IN, AND the silu
//                 1/8 prescale folded IN (so matmul emits s = gate/8 directly and
//                 silu(s) = silu(gate); mirrors the silu block / silu_check
//                 prescale convention).
//   * W_up[k]   : [H × K] col slice — √S·rms_post_gamma folded (NO 1/8 prescale).
//   * W_down[k] : [K × H] row slice — unfolded (no preceding norm).
// LLaMA FFN has no biases.
//
// The block/pipeline is parameterized by hidden/inter/chunk_k — no hardcoded
// 4096/14336. The ct·ct gate multiply uses primitives::multiply_aligned.

#include "ckks_context.cuh"
#include "codec.cuh"                  // obelisk::Tensor
#include "matmul_ptct.cuh"            // blocks::DevWeight

#include <cstddef>
#include <utility>
#include <vector>

namespace obelisk::pipeline {

// Folded, VRAM-resident weights for one decoder SwiGLU FFN block. All three
// vectors carry inter/chunk_k slices (built for the SAME chunk_k the pipeline is
// called with; the pipeline validates the counts).
struct FfnLlamaWeights {
    std::vector<blocks::DevWeight> W_gate;   // n_chunks slices, each [H × K] (1/8 folded)
    std::vector<blocks::DevWeight> W_up;     // n_chunks slices, each [H × K]
    std::vector<blocks::DevWeight> W_down;   // n_chunks slices, each [K × H]
};

// Resolve the K-chunk width for an intermediate dimension `inter`.
//   env OBELISK_FFN_CHUNK_K (default 128). Must divide inter, else clamped to
//   `inter` (no-chunk, still exact). Same semantics as BERT fused_ffn_chunk_k.
// The harness calls this to size the per-chunk DevWeights, then passes the same
// value to ffn_llama().
std::size_t ffn_llama_chunk_k(std::size_t inter);

// Peak device memory (GiB) sampled across the most recent ffn_llama() call's
// stage_mem points (the chunk-body high-water mark). Valid after ffn_llama returns.
double ffn_llama_last_peak_gib();

// Assemble the SwiGLU FFN. Returns ffn_out as `hidden` column-packed
// ciphertexts at L = drain_target_L − 1 (= L2 for the default drain to L3),
// canonical scale.
//
//   ctx            — CKKS context (provides relin key + canonical scale).
//   input          — `hidden` column-packed ct at entry level D (all same level
//                    + canonical scale). Consumed by move (freed after the loop).
//   w              — folded DevWeights (see struct; counts == inter/chunk_k).
//   hidden         — model hidden dimension H (== input.size()).
//   inter          — FFN intermediate dimension (multiple of chunk_k).
//   chunk_k        — K-chunk width (== ffn_llama_chunk_k(inter)); must divide inter.
//   drain_target_L — level h_k is drained to before W_down (default 3 ⇒ acc @ L2).
//   capture_chunk_mask — OPTIONAL debug hook (swiglu cross-check). Indexed by
//                    chunk id (size ≥ n_chunks); for every chunk c with
//                    mask[c] != 0, a COPY of the chunk's h_k (= silu(gate)⊙up,
//                    BEFORE the drain) is appended to *captured_swiglu as
//                    {c, h_k}. Keep the mask a SMALL subset (captured tensors
//                    stay resident until pipeline exit). nullptr ⇒ no capture.
//   captured_swiglu — OPTIONAL sink for the above (parallel to capture_chunk_mask).
//
// Throws on weight-count / size / divisibility / level mismatches.
Tensor ffn_llama(CkksContext&                                 ctx,
                 Tensor                                       input,
                 const FfnLlamaWeights&                       w,
                 std::size_t                                  hidden,
                 std::size_t                                  inter,
                 std::size_t                                  chunk_k,
                 std::size_t                                  drain_target_L = 3,
                 const std::vector<char>*                     capture_chunk_mask = nullptr,
                 std::vector<std::pair<std::size_t, Tensor>>* captured_swiglu    = nullptr);

}  // namespace obelisk::pipeline

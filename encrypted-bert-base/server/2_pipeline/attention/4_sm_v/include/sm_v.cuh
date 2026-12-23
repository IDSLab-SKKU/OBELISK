#pragma once

// Pipeline stage: attention/4_sm_v — per-head Softmax × V in CKKS.
//
// Brief summary:
//
//   Out[h*HD + d].slot[sq * batch + b] = AttnOut[b, sq, h*HD + d]
//                                      = Σ_{sk} Probs[b, h, sq, sk]
//                                              · V[b, sk, h*HD + d]
//
// Anti-diagonal Probs in (from softmax) → column-packed Out out (drop-in for
// the downstream PtCt selfoutput projection). Packing conversion is implicit:
// pairing Probs's anti-diagonal-i ct with V rotated by i·batch slot-aligns
// the (sq+i)-th key row against query row sq for every (sq, b) simultaneously.
//
// Critical contract:
//   - Probs[h][i] and V[c] must already share chain_index + scale. Caller
//     mod-switches V down to softmax's output level (= 2 in the deployed schedule).
//   - Stage consumes 1 CKKS multiplicative level (one ct-ct multiply +
//     rescale per output ct).
//   - Caller must seed ctx.galois_key({batch}) BEFORE first call. The stage
//     does not own keys. The required step set is identical to qkt's, so a
//     pipeline composer can call ctx.galois_key once for both stages.

#include "attention_config.cuh"   // obelisk::AttentionConfig
#include "ckks_context.cuh"
#include "codec.cuh"              // obelisk::Tensor

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Per-head Softmax × V with anti-diagonal Probs in, column-packed Out out.
//
// Probs is by VALUE: outer = cfg.num_heads, inner = seq_len. Each ct is an
// anti-diagonal of softmax output (= layout emitted by `blocks::softmax`).
// V is by VALUE: 768 column-packed ct, post-bias. Both consumed by the stage
// — caller should std::move(...) to skip ~11 GB deep copy on entry.
//
// Returns Tensor of cfg.hidden() ciphertexts in column packing:
//   Out[h*HD + d].slot[sq * batch + b] = AttnOut[b, sq, h*HD + d]
//
// Output chain_index = input chain_index + 1 (one rescale consumed).
// Output scale = ctx.params().scale (set_scale snap, all ct identical).
//
// Throws if:
//   - Probs.size() != cfg.num_heads or any Probs[h].size() != seq_len
//   - V.size() != cfg.hidden() or cfg.hidden() != cfg.num_heads * cfg.head_dim
//   - chain_index/scale mismatch within Probs, within V, or between them
//   - batch * seq_len != ctx.params().sparse_slots
Tensor
sm_v(CkksContext&            ctx,
     std::vector<Tensor>     Probs,
     Tensor                  V,
     const AttentionConfig&  cfg,
     std::size_t             batch,
     std::size_t             seq_len,
     std::size_t             n_streams = 1);

// Returns the rotation steps this stage requires for given (batch, seq_len).
// = {batch}. Identical signature + return to qkt_rotation_steps — pipeline
// composers union step sets across stages before a single ctx.galois_key
// call.
std::vector<int>
sm_v_rotation_steps(std::size_t batch, std::size_t seq_len);

}  // namespace obelisk::pipeline

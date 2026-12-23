#pragma once

// Pipeline stage: attention/2_qkt — per-head Q·K^T attention logits in CKKS.
//
// Brief summary:
//
//   out[h][i].slot[sq * batch + b] = QKT[b, h, sq, (sq + i) mod seq_len]
//
// where QKT is the (un-scaled) per-head dot product. Anti-diagonal output
// packing avoids the cross-batch shuffle that would otherwise be needed to
// land Scores in [batch, head, sq, sk] standard layout.
//
// Critical contract:
//   - Q, K are post-bias projections (not the Y_Q/Y_K matmul_ptct outputs).
//   - Block consumes 1 CKKS multiplicative level (one ct-ct multiply + rescale).
//   - Caller must seed ctx.galois_key(qkt_rotation_steps(batch, seq_len))
//     BEFORE first call. The block does not own keys.

#include "attention_config.cuh"   // obelisk::AttentionConfig
#include "ckks_context.cuh"
#include "codec.cuh"              // obelisk::Tensor

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Per-head Q·K^T with anti-diagonal output packing.
//
// Returns out[h][i] for h ∈ [0, cfg.num_heads), i ∈ [0, seq_len).
// Each out[h][i] is a single ciphertext with (input level − 1) and the
// same scale as Q[0] (post-rescale + set_scale snap).
//
// `K` is passed by VALUE — the block consumes it. Inside the block, K's
// ciphertexts are cumulatively rotated in place (one Galois key, step=batch).
// Callers should `std::move(K)` to avoid an 11 GB-scale deep copy on entry
// (BERT default). The caller's K is left in an unspecified state after the
// move and must not be reused.
//
// Throws if:
//   - Q.size() != cfg.hidden() or K.size() != cfg.hidden()
//   - Q[i] and K[i] disagree on chain_index or scale
//   - batch * seq_len != ctx.params().sparse_slots
//   - cfg.hidden() != cfg.num_heads * cfg.head_dim
std::vector<Tensor>
qkt(CkksContext&            ctx,
    Tensor                  Q,    // by value — block consumes it (see OBELISK_QKT_CONSUME)
    Tensor                  K,
    const AttentionConfig&  cfg,
    std::size_t             batch,
    std::size_t             seq_len,
    std::size_t             n_streams = 1);

// Returns the rotation steps this stage requires for given (batch, seq_len).
// = {batch}. Pipeline composers use this when building the union Galois step
// set across multiple stages before the single ctx.galois_key(...) call.
std::vector<int>
qkt_rotation_steps(std::size_t batch, std::size_t seq_len);

}  // namespace obelisk::pipeline

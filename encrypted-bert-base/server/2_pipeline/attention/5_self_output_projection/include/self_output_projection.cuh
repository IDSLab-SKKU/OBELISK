#pragma once

// Pipeline: attention/5_self_output_projection — the W_O Pt-Ct projection
// + bias applied to the concatenated multi-head attention output (AttnOut).
//
//   Y_O = AttnOut · W_O + b_O
//
// Composes two blocks (the OBELISK rule: blocks are atomic, pipelines orchestrate):
//   1. blocks::matmul_ptct(AttnOut, W_O)   — Pt-Ct matmul, drops 1 level
//   2. blocks::bias_add(b_O)               — plain add, level/scale-preserving
//
// Bias is part of the stage to match BERT semantics (`BertSelfOutput.dense` =
// `nn.Linear(hidden, hidden)` which includes bias). The blocks remain
// independently testable; this pipeline just sequences them.
//
// Structurally symmetric to pipeline::qkv_projection except qkv folds biases
// upstream (W_Q/W_K via qk_matrix_fold_scale, V via separate bias_add at sm_v
// entry) — self_output has no such fold so b_O is added directly here.

#include "ckks_context.cuh"
#include "codec.cuh"    // Tensor = std::vector<PhantomCiphertext>
#include "matmul_ptct.cuh"   // blocks::DevWeight (resident plain-weight variant)

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// Compute Y_O = AttnOut · W_O + b_O.
//
//   ctx       : shared CKKS context
//   attn_out  : `H_in` column-packed ciphertexts (= 768 for BERT-base, post
//               sm_v). All must share level + scale.
//   W_O       : flat row-major `[H_in × H_out]` plain matrix.
//   b_O       : length-`H_out` plain bias vector (broadcast to all slots of
//               each output ct via blocks::bias_add).
//   H_out     : output column count (typically 768 = same as H_in for W_O).
//
// Output: `H_out` column-packed ciphertexts at level = input.level − 1
// (matmul rescale), scale = input.scale.
//
// Throws if attn_out.empty(), W_O.size() != attn_out.size() * H_out, or
// b_O.size() != H_out.
Tensor self_output_projection(
    CkksContext&                ctx,
    const Tensor&               attn_out,
    const std::vector<double>&  W_O,
    const std::vector<double>&  b_O,
    std::size_t                 H_out);

// Resident-weight variant: W_O is a VRAM-resident DevWeight; b_O stays a host
// vector (cheap broadcast add). Same output as the host-vector overload.
Tensor self_output_projection(
    CkksContext&                ctx,
    const Tensor&               attn_out,
    const blocks::DevWeight&    W_O,
    const std::vector<double>&  b_O,
    std::size_t                 H_out);

}  // namespace obelisk::pipeline

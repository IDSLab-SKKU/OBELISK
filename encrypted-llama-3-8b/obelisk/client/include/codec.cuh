#pragma once

// Tensor ↔ ciphertext codec for OBELISK's column-packing convention.
//
// Logical tensor shape: [batch, seq_len, hidden]  (e.g. [256, 128, 768])
// Physical:             std::vector<PhantomCiphertext>, size = hidden
//                       each ct has batch * seq_len = N/2 slots filled.
//
// Slot layout (col-wise packing, MOAI-style interleaved batching):
//     ct[h].slot[i] = tensor[i % batch, i / batch, h]
//                   = tensor[batch_idx, seq_idx, h]   with i = seq_idx * batch + batch_idx
//
// Equivalent: same seq position's `batch` samples occupy `batch` consecutive
// slots, then the next seq position's `batch` samples follow. This makes
// seq-axis rotations step in multiples of `batch`, which keeps every shift
// batch-uniform and avoids cross-batch contamination after HRot.
//
// Caller responsibilities:
//   - batch * seq_len must equal ctx.params().sparse_slots (= N/2 for our
//     default_preset). Otherwise encryption truncates/pads and decryption
//     reads back garbage.
//   - hidden must match the input tensor's last dim.
//
// These helpers wrap the encode + encrypt_symmetric / decrypt + decode
// boilerplate so blocks/tests don't repeat it. They are the only sanctioned
// way to move plain tensors in and out of the encrypted server-side world.

#include "ckks_context.cuh"
#include "phantom.h"

#include <cstddef>
#include <vector>

namespace obelisk {

// Tensor = column-packed ciphertext bundle. Will eventually grow into a class
// carrying shape metadata, level, etc. For now: thin alias.
using Tensor = std::vector<PhantomCiphertext>;

// Encode + encrypt a [batch, seq_len, hidden] plain tensor (flat row-major)
// into `hidden` ciphertexts under the column packing convention.
// `flat.size()` must equal `batch * seq_len * hidden`.
Tensor encrypt_tensor(const CkksContext& ctx,
                      const std::vector<double>& flat,
                      std::size_t batch,
                      std::size_t seq_len,
                      std::size_t hidden);

// Decrypt + decode `hidden` ciphertexts back to a flat [batch, seq_len, hidden]
// row-major vector. Inverse of encrypt_tensor.
std::vector<double> decrypt_tensor(const CkksContext& ctx,
                                   const Tensor& cts,
                                   std::size_t batch,
                                   std::size_t seq_len);

}  // namespace obelisk

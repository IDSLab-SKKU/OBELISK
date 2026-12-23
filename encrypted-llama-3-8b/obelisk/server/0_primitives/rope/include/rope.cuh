#pragma once

// Primitive: rope — rotary position embedding as a per-slot plaintext cos/sin
// multiply on a column-packed Q or K slice.
//
//
// Under OBELISK column packing (ct[c].slot[sq*batch + b]) a slot's token
// position is its PUBLIC seq index sq, and the rotate_half channel pair
// (c, c +/- HD/2) are two SEPARATE ciphertexts. So HF-Llama RoPE reduces to a
// rotation-free per-channel schedule (zero HRot / zero BTS / zero new keys),
// costing exactly ONE level (one rescale):
//
//   per head, per output channel c (i = c mod half, partner = c +/- half):
//     out[c] = in[c] (x) pt_cos_i  +  in[partner] (x) pt_(+/-)sin_i
//
// The pairing sign is folded into the sin plaintext (encode -sin for the first
// half, +sin for the second), so the runtime is uniformly mult-mult-add-rescale.
//
// This is a primitive (policy-shared leaf), applied to BOTH Q and K inside
// 2_pipeline/causal_attention, so the pipeline can call it without breaking the
// "blocks don't call blocks" rule.

#include "ckks_context.cuh"
#include "phantom.h"

#include <cstddef>
#include <vector>

namespace obelisk::primitives {

// Apply RoPE to a column-packed Q or K slice.
//
// `in`         : n_heads * head_dim ciphertexts laid out head-major
//                (head h occupies in[h*head_dim .. (h+1)*head_dim)), each
//                column-packed ct[c].slot[sq*batch + b], ALL at the same level
//                L_in (>= 2) and canonical scale. in.size() must be a multiple
//                of head_dim. Not modified.
// `cos_rows`   : cos table rows, shape [head_dim/2][seq], cos_rows[i][sq] =
//                cos(theta_i * sq)  (as loaded from the npz / plain npy).
// `sin_rows`   : sin table rows, shape [head_dim/2][seq], sin_rows[i][sq] =
//                sin(theta_i * sq).
// `head_dim`   : HD (even). half = HD/2.
// `batch`,`seq`: packing geometry; batch*seq must equal the encoder slot count.
//
// Returns fresh ciphertexts, same count/layout as `in`, at level L_in - 1 and
// canonical scale. The HD distinct cos/sin plaintexts are built once and shared
// across every head in `in` (cacheable per (level, scale)).
std::vector<PhantomCiphertext> rope(const obelisk::CkksContext&               ctx,
                                    const std::vector<PhantomCiphertext>&      in,
                                    const std::vector<std::vector<double>>&    cos_rows,
                                    const std::vector<std::vector<double>>&    sin_rows,
                                    std::size_t                                head_dim,
                                    std::size_t                                batch,
                                    std::size_t                                seq);

}  // namespace obelisk::primitives

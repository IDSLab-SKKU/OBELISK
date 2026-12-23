#pragma once

// Block: matmul_ctct — generic column-packed ct·ct slice dot product.
//
// Primitive used by attention pipeline stages (qkt, sm_v) and any future
// pipeline that needs to inner-product two ct-packed vectors. The block has
// NO awareness of heads, anti-diagonals, or rotation strategies — those
// belong to the calling pipeline stage.
//
// Operation:
//
//   result = Σ_{c=0..len-1}  A[a_start + c] · B[b_start + c]
//
// Where each A[i] and B[i] is a column-packed PhantomCiphertext (slot layout
// per obelisk/client/include/codec.cuh). All summed terms share slot positions
// — the function does NOT rotate, slot alignment is the caller's job
// (e.g. qkt rotates K cumulatively, then calls matmul_ctct per head).
//
// Performs:
//   - len ct-ct multiplies (degree-3 ciphertexts)
//   - len-1 add_inplace
//   - one relinearize (back to degree-2)
//   - one rescale_to_next (consumes one level)
//   - one set_scale to snap ULP drift to output_scale
//
// Level: A[a_start..+len] and B[b_start..+len] must all share chain_index L;
// the returned ciphertext has chain_index L+1 (one level consumed).
// Scale: must all share s on input; the returned ct has scale = output_scale
// (caller-provided; usually equal to s, occasionally adjusted for downstream).
//
// Throws on any of:
//   - a_start + len > A.size() or b_start + len > B.size()
//   - len == 0
//   - A[a_start..+len] / B[b_start..+len] scale or chain_index mismatch

#include "ckks_context.cuh"
#include "codec.cuh"               // obelisk::Tensor
#include "phantom.h"               // PhantomCiphertext

#include <cstddef>

namespace obelisk::blocks {

PhantomCiphertext
matmul_ctct(CkksContext&     ctx,
            const Tensor&    A,
            std::size_t      a_start,
            const Tensor&    B,
            std::size_t      b_start,
            std::size_t      len,
            double           output_scale);

}  // namespace obelisk::blocks

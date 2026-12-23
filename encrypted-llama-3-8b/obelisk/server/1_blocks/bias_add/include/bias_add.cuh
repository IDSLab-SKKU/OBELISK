#pragma once

// Block: bias_add — broadcast plaintext bias add for column-packed Tensors.
//
// Brief summary:
//
//   Y[c].slot[s] = X[c].slot[s] + b[c]   for every slot s, every hidden c
//
// Each b[c] is a scalar broadcast to all slots of X[c] (column packing →
// one ct per hidden dim, so a scalar bias per dim is the natural operand).
// Plain add is level-free and scale-preserving.
//
// Called from every CPMM site (Q/K/V/O projection, FC1, FC2) — six per
// encoder layer.

#include "ckks_context.cuh"
#include "codec.cuh"           // obelisk::Tensor

#include <cstddef>
#include <vector>

namespace obelisk::blocks {

// Y = X + broadcast(b). Returns a new Tensor; X is untouched.
//
//   ctx   — CKKS context.
//   X     — column-packed Tensor. All ct must share chain_index + scale.
//   b     — plain bias. b.size() must equal X.size().
//
// Output: Tensor of X.size() ct at the same chain_index + scale as X.
//
// Throws if:
//   - X.size() != b.size()
//   - X[i].chain_index / .scale disagree across i (caller must align upstream)
//   - any b[i] is NaN or Inf
Tensor bias_add(CkksContext&                ctx,
                const Tensor&               X,
                const std::vector<double>&  b);

// In-place form: X += broadcast(b). Avoids the Tensor deep copy on entry —
// use when X is not reused afterwards. Throws on the same conditions as the
// non-mutating form.
void bias_add_inplace(CkksContext&                ctx,
                      Tensor&                     X,
                      const std::vector<double>&  b);

}  // namespace obelisk::blocks

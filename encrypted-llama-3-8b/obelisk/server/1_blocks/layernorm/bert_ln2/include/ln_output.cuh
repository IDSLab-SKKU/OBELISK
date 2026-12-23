#pragma once

// LnDual — the dual output of a LayerNorm block for the chained 12-layer
// cascade.
//
//   n = normalized (x−mean)/√(var+ε)            — one level HIGHER than a
//       (a single u·r mult). This is the folded-matmul path input for the
//       next layer's QKV / W_inter (γ,β are folded into those downstream
//       linears, so the matmul consumes the raw normalized value).
//   a = γ⊙n + β                                 — the affine output. This is
//       the residual path input for the next layer's residual add.
//
// Both are produced from the SAME invsqrt result r, so emitting the pair is
// free of extra BTS / Newton work — just one extra per-h ct·ct mult for n.
//
// Levels (L=2-entry LN2 / L=16-entry LN1): n is at L = a + 1.
//   bert_ln2_l2 / bert_ln2_wide : a @ L=14, n @ L=15
//   bert_ln_l16 (LN1)           : a @ L=14, n @ L=15

#include "codec.cuh"   // obelisk::Tensor

namespace obelisk::blocks {

struct LnDual {
    Tensor n;   // normalized,  L = a.L + 1
    Tensor a;   // affine γ⊙n+β
};

}  // namespace obelisk::blocks

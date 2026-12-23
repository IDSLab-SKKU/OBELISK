#pragma once

// Pipeline: ffn/2_gelu — FC1 bias add + THOR composite GELU.
//
//   Input  : `Tensor` of 3072 ct (FFN intermediate output Y_inter at L=13,
//            already pre-scaled by 1/64 via W_inter fold — see
//            `ffn/1_intermediate` and the THOR GELU input contract).
//   Output : `Tensor` of 3072 ct (= GELU(LN1·W_inter + b_inter)) at L=3.
//
// Combines two operations in one stage to keep the FFN pipeline clean:
//
//   1. bias_add: Y_inter += b_inter_folded   (b_inter pre-scaled by 1/64,
//                                              free pt-ct add_plain)
//   2. gelu: blocks::gelu(Y_inter)            (THOR composite, 10 levels)
//
// Level budget (per design table):
//   step               L
//   ──────────────────────
//   Y_inter input      13
//   + b_inter/64       13   (add_plain, free)
//   GELU (10 lvl)       3   (1 lvl init + 9 lvl PS evaluation)
//
// b_inter folding: b_inter (BERT layer-0 FC1 bias, [3072]) is divided by 64
// at runtime before encoding so the s = (LN1·W_inter + b_inter)/64 = Y_inter
// + b_inter/64 identity holds in HE.

#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::pipeline {

// FFN GELU stage: add FC1 bias (pre-scaled by 1/64) and apply THOR composite GELU.
//
//   ctx       — shared CKKS context.
//   y_inter   — 3072 ct, output of ffn_intermediate (pre-scaled by 1/64).
//               Moved-in and consumed.
//   b_inter   — 3072 FC1 biases (un-scaled; the stage applies 1/64 internally).
//
// Returns a 3072-ct Tensor with GELU(Inter) at L=3 (= y_inter.L − 10).
Tensor ffn_gelu(CkksContext&               ctx,
                Tensor                     y_inter,
                const std::vector<double>& b_inter,
                double                     out_scale = 1.0);   // see blocks::gelu

}  // namespace obelisk::pipeline

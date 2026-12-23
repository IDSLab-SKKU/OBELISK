#pragma once

namespace obelisk {

// 5-dataset chain validation for pipeline::residual_addition.
//
// Stage: ResAttn = X + Y_O  (post-self-output residual, closes the
// self-attention sub-layer).
//
// For each ds in {sst2, qnli, rte, mrpc, benign}:
//   load   client/data/<ds>/X.ctbin                    (L=15, encoder input)
//   load   server/data/<ds>/5_self_output/Y_O.ctbin      (L=1, AttnOut·W_O + b_O)
//   run    pipeline::residual_addition(ctx, X, Y_O)    (X modswitched internally)
//   compare against reference/data/<ds>/ResAttn.npy
//   on PASS save server/data/<ds>/6_residual_addition/ResAttn.ctbin
// for downstream BTS + LayerNorm.
bool run_residual_addition_check_5ds();

}  // namespace obelisk

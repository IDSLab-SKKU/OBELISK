#pragma once

namespace obelisk {

// 5-dataset chain validation for pipeline::layernorm1.
//
// For each ds in {sst2, qnli, rte, mrpc, benign}:
//   load   server/data/<ds>/7_bts_attn/ResAttn.ctbin    (post-BTS, L=16)
//   load   reference/data/<ds>/LN1_gamma.npy, LN1_beta.npy
//   run    pipeline::layernorm1(ctx, bts, ResAttn, γ, β, 1e-12)
//   compare against reference/data/<ds>/LN1.npy
//   on PASS save server/data/<ds>/8_layernorm1/LN1.ctbin
// for the downstream FFN sub-layer (intermediate → GELU → output → ...).
//
// Cost note: 1 partial BTS inside the LN block (~0.6 s) + ~10 levels of
// invsqrt arithmetic + ct·ct multiply. Per dataset ~10–20 s on Blackwell.
bool run_layernorm1_check_5ds();

}  // namespace obelisk

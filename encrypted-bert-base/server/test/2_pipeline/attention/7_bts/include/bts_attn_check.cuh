#pragma once

namespace obelisk {

// 5-dataset chain validation for pipeline::bts_attn (post-residual
// bootstrap that closes the self-attention sub-layer).
//
// For each ds in {sst2, qnli, rte, mrpc, benign}:
//   load   server/data/<ds>/6_residual_addition/ResAttn.ctbin  (L=1)
//   run    pipeline::bts_attn(ctx, bts, ResAttn)             (→ L=16)
//   compare against reference/data/<ds>/ResAttn.npy
//     (BTS is value-preserving up to its approximation noise)
//   on PASS save  server/data/<ds>/7_bts_attn/ResAttn.ctbin
// for the downstream LayerNorm1.
//
// Cost note: BTS is ~0.6 s per ct × 768 ct ≈ 7-8 minutes per dataset.
// The Bts engine is built once and shared across all 5 datasets.
bool run_bts_attn_check_5ds();

}  // namespace obelisk

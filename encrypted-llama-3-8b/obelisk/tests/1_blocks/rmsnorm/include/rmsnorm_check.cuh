#pragma once

// Accuracy gate for the 1_blocks/rmsnorm block (LLaMA-3 RMSNorm).
//
// TWO sub-gates in one driver (--rmsnorm), same block:
//   (a) rmsnorm1 — input inputs/llama_embed.npy       [128, 4096]
//                  fixture results/rmsnorm1_out.npy, gamma weights/rms_in_gamma.npy
//   (b) rmsnorm2 — input results/post_res1.npy         [128, 4096]
//                  fixture results/rmsnorm2_out.npy, gamma weights/rms_post_gamma.npy
//
// The block output is the PRESCALED, GAMMA-FREE part (x_h·r_pre, r_pre ≈
// 1/sqrt(S·(m+eps)) = (1/256)·1/sqrt(m+eps)); the fixtures INCLUDE gamma and √S.
// Reference = "divide the fixture":  ref_h = fixture[:,h] / (256·gamma_h)
// (exact — gamma cancels in float64; the harness asserts min|gamma| > 1e-9).
//
// Each gate: broadcast the single-sequence [seq,H] fixture over the packing
// batch, encrypt-and-lower each column to L_in (never holding all H cts at the
// fresh ~30-prime level — that would OOM), run the block, decrypt, aggregate
// cosine over all H dims. Cross-hidden meansq means the FULL H tensor must be
// resident (no chunking) — the heaviest Phase-3 block gate (~60-70 GiB @ L15/16).
//
// Gate: all-finite AND aggregate cosine ≥ 0.999 AND L_out == L_in − 14, both
// sub-gates.

namespace obelisk {

bool run_rmsnorm_check();

}  // namespace obelisk

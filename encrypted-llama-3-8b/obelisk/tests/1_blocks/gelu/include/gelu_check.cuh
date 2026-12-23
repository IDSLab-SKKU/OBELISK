#pragma once

// Accuracy + latency gate for `1_blocks/gelu`.
//
// Loads `Inter_clipped.npy` as input (the FFN intermediate, pre-clipped
// to the block's |x| ≤ 10 contract), encrypts column-packed, mod-switches
// down to a representative pipeline level, runs the block, decrypts,
// and compares to:
//   GELU_clipped_ref.npy  — true PyTorch GELU on the clipped input
//                            (primary gate, includes polynomial approx error)
//   GELU_poly_out.npy     — MOAI poly evaluated on the clipped input
//                            (diagnostic gate: HE-only error)
//
// Also asserts that the .cuh constants match `gelu_poly_coeffs.npy`
// byte-for-byte — drift between the code and the reference fixture is a
// hard fail.
//
// PASS = primary gate and diagnostic gate both meet their thresholds.
//
// Triggered from tests/main.cu via `--gelu`.

namespace obelisk {

bool run_gelu_check();

}  // namespace obelisk

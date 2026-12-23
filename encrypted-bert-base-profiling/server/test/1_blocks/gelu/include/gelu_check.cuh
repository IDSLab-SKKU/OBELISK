#pragma once

// Accuracy + latency gate for `1_blocks/gelu`.
//
// Loads `Inter.npy` (raw FFN intermediate — the composite handles outliers
// without clipping), encrypts column-packed, mod-switches down to a
// representative pipeline level, runs the block, decrypts, and compares to:
//   GELU_thor_ref.npy   — plaintext THOR composite output
//                          (primary gate: isolates pure HE noise)
//   GELU_exact_ref.npy  — true erf-GELU on the same input
//                          (diagnostic gate: adds composite approx residue)
//
// Also asserts that the .cuh coefficient constants match the
// `thor_gelu_p{1,2}_coeffs.npy` fixtures byte-for-byte — drift between the
// code and the reference fixture is a hard fail.
//
// PASS = primary gate and diagnostic gate both meet their thresholds.
//
// Triggered from tests/main.cu via `--gelu`.

namespace obelisk {

bool run_gelu_check();

}  // namespace obelisk

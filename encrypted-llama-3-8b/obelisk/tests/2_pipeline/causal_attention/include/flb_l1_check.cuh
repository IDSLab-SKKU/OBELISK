#pragma once

// --flb-l1 — Free-Lane-Bootstrapping L1-input pairing gate.
//
// Boots an even-count set of L1 ciphertexts through boot_tensor_to_ceiling with
// OBELISK_BTS_PAIRED=1, exercising the L1-input paired path (pack/boot/unpack →
// post-boot ×0.5, output at L15 canonical). Bootstrap ≈ identity, so the paired
// output is checked (cosine) against BOTH the plaintext input AND an unpaired
// per-ct boot of the same L1 cts. Also boots an L2 copy to confirm the L≥2
// paired path is unchanged (output at the ceiling). PASS iff every cosine ≥ 0.999
// and the output levels match (L1 → ceiling−1, L2 → ceiling).
//
// Returns true on PASS, false on FAIL. Prints metrics to stdout.

namespace obelisk {

bool run_flb_l1_check();

}  // namespace obelisk

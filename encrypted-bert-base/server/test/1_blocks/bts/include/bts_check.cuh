#pragma once

// Hand-runnable BTS round-trip check, invoked from tests/main.cu.
//
// Sets up obelisk::CkksContext (default_preset), constructs obelisk::Bts, drops
// a fresh ciphertext to the lowest level, bootstraps, decrypts, and compares
// against the pre-BTS plaintext (cosine + mean absolute error).
//
// Returns true on PASS, false on FAIL. Prints metrics to stdout.

namespace obelisk {

bool run_bts_check();

// --flb-range-probe — diagnostic comparing plain vs paired (pack_pair/unpack_pair)
// bootstrap at slot magnitudes {5, 20, 50, 116, 150} ≷ boundary_K≈25. Prints a
// table (max|err| / cosine / decoded range / verdict per path) plus sample slot
// dumps at M=116. Always returns true — it is a probe, not a gate; read the table.
bool run_flb_range_probe();

}  // namespace obelisk

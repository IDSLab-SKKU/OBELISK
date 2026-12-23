#pragma once

// CKKS parameter bundle (poly modulus degree, coefficient modulus chain, scale,
// plus sparse_slots, secret-key hamming weight, and special modulus size needed
// by bootstrap-capable configurations). Plain data — describes a CKKS context
// without constructing one. Blocks should never read these fields directly;
// they consume `CkksContext` (which is built from `CkksParams`). Presets at
// the bottom of this file are the only place where defaults are allowed.

#include <cstddef>
#include <vector>

namespace obelisk {

struct CkksParams {
    std::size_t       poly_modulus_degree = 0;
    std::vector<int>  coeff_modulus_bits;          // bit sizes of the prime chain
    double            scale = 0.0;

    // Optional. When non-zero, applied via Phantom's
    //   parms.set_sparse_slots(...)
    //   parms.set_secret_key_hamming_weight(...)
    //   parms.set_special_modulus_size(...)
    // Required by bootstrap-capable configurations (sparse-packed encoding,
    // ternary-key BTS, hybrid key-switching). Leave as 0 if you don't need
    // them — CkksContext will simply not call the corresponding setter.
    std::size_t       sparse_slots               = 0;
    int               secret_key_hamming_weight  = 0;
    std::size_t       special_modulus_size       = 0;

    // ------- presets ----------------------------------------------------------
    // Small chain, fast to construct. For unit-level block tests where we only
    // need a handful of levels. Slot count = poly_modulus_degree / 2.
    // Does NOT support bootstrap; use default_preset() for that.
    static CkksParams test_minimal();

    // OBELISK's default CKKS preset — bootstrap-capable, sized for full
    // transformer-layer inference:
    //   N = 2^16, logn = 15, sparse_slots = 2^15,
    //   logp = 46, logq = 51, log_special_prime = 58,
    //   remaining_level = 15, boot_level = 14, total_level = 29,
    //   HW = 192 for SSE=0 only; with SSE (the default) the main secret has
    //   HW = 4096 and bootstrapping an ephemeral HW = 64; special_modulus_size (α) = 5.
    // Use for any flow that involves bootstrap.
    static CkksParams default_preset();
};

// OBELISK_SSE unset or anything but "0" (the default): sparse-secret encapsulation, so
// the main secret has Hamming weight kSseMainHammingWeight (sparse, but far
// denser than the 192 of SSE=0). Key generation and every later step must agree.
bool sse_enabled();

// Hamming weight of the main secret under OBELISK_SSE=1 (ckks_params.cu).
constexpr std::size_t kSseMainHammingWeight = 4096;

// Sum of the bit sizes of the chain (an upper bound on log2 QP).
int log_qp_bits(const CkksParams& p);

// Security bound on the modulus chain, applied to every CkksContext (so also
// to any chain an environment override produces). At N = 2^16, by the lattice
// estimator:
//   main secret of Hamming weight 4096 (SSE=1): 128.20 / 130.13 bits
//     (MATZOV / BDGL16) at log QP = 1745. A longer chain is refused: prints
//     why and aborts.
//   sparse main secret of Hamming weight 192 (SSE=0): below 128 bits at
//     log QP = 1745. Prints a warning (once per process).
// Other ring dimensions are not checked here (test presets only).
void enforce_security_bound(const CkksParams& p);

}  // namespace obelisk

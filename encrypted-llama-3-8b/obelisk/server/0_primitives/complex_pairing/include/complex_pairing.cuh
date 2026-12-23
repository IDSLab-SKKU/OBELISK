#pragma once
// CKKS complex-pairing primitives — Free-Lane Bootstrapping.
// ×i = monomial X^{N/2} (exact, level-free, key-switch-free; generator=5). Used to
// pack two real ciphertexts into one complex ct so a full-tensor bootstrap can run
// 384 boots instead of 768.

#include "ckks_context.cuh"
#include "phantom.h"

namespace obelisk::primitives {

// In-place ct <- i * ct. Level- and scale-preserving; valid at any level (incl L=1).
void multiply_by_i_inplace(const CkksContext& ctx, PhantomCiphertext& ct);

// z = a + i*b. Inputs must share level & scale.
PhantomCiphertext pack_pair(const CkksContext& ctx,
                            const PhantomCiphertext& a,
                            const PhantomCiphertext& b);

// Split z into the two real channels WITHOUT the ½ factor:
//   p_out = z + conj(z)      (= 2a)
//   q_out = i*(conj(z) - z)  (= 2b)
// Caller absorbs the ×2 (e.g. by halving a downstream integer rescale).
// `gkey` must cover the conjugation element (use Bts::galois_keys()).
void unpack_pair(const CkksContext& ctx,
                 const PhantomCiphertext& z,
                 PhantomGaloisKey& gkey,
                 PhantomCiphertext& p_out,
                 PhantomCiphertext& q_out);

// In-place ct <- 0.5 * ct, via a scale-Δ plaintext 0.5 + rescale. Costs ONE level
// (unlike multiply_by_i, ×0.5 is not a monomial so it cannot be level-free). Used to
// absorb the unpack's ×2 when no even integer rescale is available downstream to fold
// it into (e.g. the attention BTS site when no prescale is active). Output snapped to
// canonical scale.
void multiply_by_half_inplace(const CkksContext& ctx, PhantomCiphertext& ct);

// True iff env OBELISK_BTS_PAIRED is set to a non-empty, non-"0" value. Read once.
bool bts_paired_enabled();

// r <- r + conj(r) = 2*Re(r); caller absorbs the *2 (even post-scale). Strips
// the real bootstrap's imaginary noise seed (mechanism verification).
void real_project_double_inplace(const CkksContext& ctx, PhantomCiphertext& ct,
                                 PhantomGaloisKey& gkey);
// env OBELISK_BTS_REAL_PROJECT=1 — plain (unpaired) boots add conj-projection.
bool bts_real_project_enabled();

}  // namespace obelisk::primitives

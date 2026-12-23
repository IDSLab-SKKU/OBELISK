#pragma once

// Primitive: modswitch — pure level alignment on a single ciphertext.
// Contract: auto-detected input level, scale/value preserved, no-op on
// equal level, throw on upward request.
//
// This is NOT a rescale: it drops moduli from the chain without dividing the
// scale, so the encrypted plaintext value and the ciphertext scale are
// preserved. Multiplicative depth cost is 0.
//
// Lives in 0_primitives/ (not 1_blocks/) so leaf blocks may call it without
// violating the "blocks don't call blocks" layering rule. The core forms take
// a PhantomContext (what block-internal helpers carry); CkksContext overloads
// delegate for pipeline callers that hold a CkksContext.

#include "ckks_context.cuh"
#include "phantom.h"

#include <cstddef>

namespace obelisk::primitives {

// ── PhantomContext core forms ───────────────────────────────────────────────

// Target-level: lower `ct` to absolute level `target_L`.
// - target_L checked against ct.coeff_modulus_size() (auto-detected input).
// - target_L == current -> no-op / returns an unchanged copy.
// - target_L >  current -> throws (cannot raise level; that needs bootstrap).
void modswitch_inplace(const PhantomContext& pctx,
                       PhantomCiphertext&    ct,
                       std::size_t           target_L);

PhantomCiphertext modswitch(const PhantomContext&    pctx,
                            const PhantomCiphertext& ct,
                            std::size_t              target_L);

// Reference: drop `ct` down to `ref`'s level (chain index). `ref` untouched.
// - same level -> no-op / returns an unchanged copy.
// - ref at a HIGHER level than ct -> throws (cannot raise ct).
void modswitch_to_match_inplace(const PhantomContext&    pctx,
                                PhantomCiphertext&       ct,
                                const PhantomCiphertext& ref);

PhantomCiphertext modswitch_to_match(const PhantomContext&    pctx,
                                     const PhantomCiphertext& ct,
                                     const PhantomCiphertext& ref);

// Symmetric pairwise align: whichever of `a`/`b` is at the higher level is
// dropped to match the other (the lower one is untouched). Never throws on
// level ordering.
void modswitch_align_inplace(const PhantomContext& pctx,
                             PhantomCiphertext&    a,
                             PhantomCiphertext&    b);

// ── CkksContext convenience overloads (delegate to ctx.context()) ───────────

void modswitch_inplace(const obelisk::CkksContext& ctx,
                       PhantomCiphertext&          ct,
                       std::size_t                 target_L);

PhantomCiphertext modswitch(const obelisk::CkksContext& ctx,
                            const PhantomCiphertext&    ct,
                            std::size_t                 target_L);

void modswitch_to_match_inplace(const obelisk::CkksContext& ctx,
                                PhantomCiphertext&          ct,
                                const PhantomCiphertext&    ref);

PhantomCiphertext modswitch_to_match(const obelisk::CkksContext& ctx,
                                     const PhantomCiphertext&    ct,
                                     const PhantomCiphertext&    ref);

void modswitch_align_inplace(const obelisk::CkksContext& ctx,
                             PhantomCiphertext&          a,
                             PhantomCiphertext&          b);

}  // namespace obelisk::primitives

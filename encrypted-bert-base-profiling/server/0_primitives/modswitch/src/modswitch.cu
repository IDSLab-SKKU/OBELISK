#include "modswitch.cuh"

#include <stdexcept>
#include <string>

namespace obelisk::primitives {

// ── PhantomContext core forms ───────────────────────────────────────────────

void modswitch_inplace(const PhantomContext& pctx,
                       PhantomCiphertext&    ct,
                       std::size_t           target_L) {
    const std::size_t current_L = ct.coeff_modulus_size();
    if (target_L > current_L) {
        throw std::runtime_error(
            "modswitch: target_L=" + std::to_string(target_L) +
            " > current=" + std::to_string(current_L) +
            " (cannot raise level)");
    }
    if (target_L == current_L) return;  // no-op
    const std::size_t target_chain_index =
        ct.chain_index() + (current_L - target_L);
    mod_switch_to_inplace(pctx, ct, target_chain_index);
}

PhantomCiphertext modswitch(const PhantomContext&    pctx,
                            const PhantomCiphertext& ct,
                            std::size_t              target_L) {
    PhantomCiphertext out = ct;       // copy; in-place form does the work
    modswitch_inplace(pctx, out, target_L);
    return out;
}

void modswitch_to_match_inplace(const PhantomContext&    pctx,
                                PhantomCiphertext&       ct,
                                const PhantomCiphertext& ref) {
    const std::size_t ci = ct.chain_index();
    const std::size_t ri = ref.chain_index();
    // Higher chain index == lower level. ct must be at >= ref's level, i.e.
    // ct's chain index must be <= ref's. Otherwise we'd have to raise ct.
    if (ci > ri) {
        throw std::runtime_error(
            "modswitch_to_match: ct chain_index=" + std::to_string(ci) +
            " is already below ref chain_index=" + std::to_string(ri) +
            " (cannot raise level)");
    }
    if (ci == ri) return;  // no-op
    mod_switch_to_inplace(pctx, ct, ri);
}

PhantomCiphertext modswitch_to_match(const PhantomContext&    pctx,
                                     const PhantomCiphertext& ct,
                                     const PhantomCiphertext& ref) {
    PhantomCiphertext out = ct;
    modswitch_to_match_inplace(pctx, out, ref);
    return out;
}

void modswitch_align_inplace(const PhantomContext& pctx,
                             PhantomCiphertext&    a,
                             PhantomCiphertext&    b) {
    const std::size_t ca = a.chain_index();
    const std::size_t cb = b.chain_index();
    if (ca < cb) {
        modswitch_to_match_inplace(pctx, a, b);   // a at higher level → drop a
    } else if (ca > cb) {
        modswitch_to_match_inplace(pctx, b, a);   // b at higher level → drop b
    }
    // equal → no-op
}

// ── CkksContext convenience overloads (delegate to ctx.context()) ───────────

void modswitch_inplace(const obelisk::CkksContext& ctx,
                       PhantomCiphertext&          ct,
                       std::size_t                 target_L) {
    modswitch_inplace(ctx.context(), ct, target_L);
}

PhantomCiphertext modswitch(const obelisk::CkksContext& ctx,
                            const PhantomCiphertext&    ct,
                            std::size_t                 target_L) {
    return modswitch(ctx.context(), ct, target_L);
}

void modswitch_to_match_inplace(const obelisk::CkksContext& ctx,
                                PhantomCiphertext&          ct,
                                const PhantomCiphertext&    ref) {
    modswitch_to_match_inplace(ctx.context(), ct, ref);
}

PhantomCiphertext modswitch_to_match(const obelisk::CkksContext& ctx,
                                     const PhantomCiphertext&    ct,
                                     const PhantomCiphertext&    ref) {
    return modswitch_to_match(ctx.context(), ct, ref);
}

void modswitch_align_inplace(const obelisk::CkksContext& ctx,
                             PhantomCiphertext&          a,
                             PhantomCiphertext&          b) {
    modswitch_align_inplace(ctx.context(), a, b);
}

}  // namespace obelisk::primitives

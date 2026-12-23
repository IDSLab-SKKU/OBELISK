#include "complex_pairing.cuh"

#include <complex>
#include <cstdlib>   // std::getenv
#include <cstring>   // std::strcmp
#include <vector>

namespace obelisk::primitives {

void multiply_by_i_inplace(const CkksContext& ctx, PhantomCiphertext& ct) {
    // all-i slot vector encodes to exactly the monomial X^{N/2} (generator=5 ⇒
    // X^{N/2}=i in every slot). At scale 1 its only nonzero coeff is integer 1, so
    // multiply_plain leaves the ct scale unchanged (Δ·1=Δ): no rescale, no level drop, exact.
    const std::size_t slots = ctx.params().sparse_slots;
    std::vector<std::complex<double>> all_i(slots, std::complex<double>(0.0, 1.0));
    PhantomPlaintext pt_i;
    ctx.encoder().encode(ctx.context(), all_i, /*scale=*/1.0, pt_i, ct.chain_index());
    multiply_plain_inplace(ctx.context(), ct, pt_i);
}

PhantomCiphertext pack_pair(const CkksContext& ctx,
                            const PhantomCiphertext& a,
                            const PhantomCiphertext& b) {
    PhantomCiphertext ib = b;
    multiply_by_i_inplace(ctx, ib);
    PhantomCiphertext z = a;
    add_inplace(ctx.context(), z, ib);
    return z;
}

void unpack_pair(const CkksContext& ctx,
                 const PhantomCiphertext& z,
                 PhantomGaloisKey& gkey,
                 PhantomCiphertext& p_out,
                 PhantomCiphertext& q_out) {
    PhantomCiphertext conj = complex_conjugate(ctx.context(), z, gkey);
    p_out = z;
    add_inplace(ctx.context(), p_out, conj);          // 2a
    q_out = conj;
    sub_inplace(ctx.context(), q_out, z);             // conj - z
    multiply_by_i_inplace(ctx, q_out);                // i*(conj - z) = 2b
}

void multiply_by_half_inplace(const CkksContext& ctx, PhantomCiphertext& ct) {
    // ×0.5 via a scale-Δ plaintext 0.5, then rescale (drops one level). Snap to canonical.
    const std::size_t slots = ctx.params().sparse_slots;
    const double      scale = ctx.params().scale;
    std::vector<double> halves(slots, 0.5);
    PhantomPlaintext pt_half;
    ctx.encoder().encode(ctx.context(), halves, scale, pt_half, ct.chain_index());
    multiply_plain_inplace(ctx.context(), ct, pt_half);
    rescale_to_next_inplace(ctx.context(), ct);
    ct.set_scale(scale);
}

// (mechanism verification) r <- r + conj(r) = 2*Re(r) — strips the
// bootstrap's magnitude-independent imaginary noise seed (~4.3e-4 measured);
// the caller absorbs the *2 into an even post-boot integer scale, exactly like
// unpack_pair does. Costs 1 keyswitch + 1 add per boot.
void real_project_double_inplace(const CkksContext& ctx, PhantomCiphertext& ct,
                                 PhantomGaloisKey& gkey) {
    PhantomCiphertext conj = complex_conjugate(ctx.context(), ct, gkey);
    add_inplace(ctx.context(), ct, conj);
}

bool bts_real_project_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("OBELISK_BTS_REAL_PROJECT");
        return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

bool bts_paired_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("OBELISK_BTS_PAIRED");
        return e == nullptr || std::strcmp(e, "0") != 0;   // DEFAULT ON (deployed); =0 disables
    }();
    return on;
}

}  // namespace obelisk::primitives

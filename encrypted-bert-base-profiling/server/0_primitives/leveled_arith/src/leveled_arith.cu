#include "leveled_arith.cuh"

#include "modswitch.cuh"   // primitives::modswitch_align_inplace

namespace obelisk::primitives {

PhantomCiphertext multiply_aligned(const PhantomContext&  pctx,
                                   const PhantomRelinKey& relin,
                                   PhantomCiphertext      lhs,
                                   PhantomCiphertext      rhs,
                                   double                 canonical_scale) {
    modswitch_align_inplace(pctx, lhs, rhs);
    PhantomCiphertext out = multiply(pctx, lhs, rhs);
    relinearize_inplace(pctx, out, relin);
    rescale_to_next_inplace(pctx, out);
    out.set_scale(canonical_scale);
    return out;
}

void square_with_relin(const PhantomContext&  pctx,
                       const PhantomRelinKey& relin,
                       PhantomCiphertext&     ct,
                       double                 canonical_scale) {
    const PhantomCiphertext op = ct;   // deep copy avoids self-aliasing
    multiply_inplace(pctx, ct, op);
    relinearize_inplace(pctx, ct, relin);
    rescale_to_next_inplace(pctx, ct);
    ct.set_scale(canonical_scale);
}

void add_aligned_inplace(const PhantomContext& pctx,
                         PhantomCiphertext&    lhs,
                         PhantomCiphertext     rhs) {
    modswitch_align_inplace(pctx, lhs, rhs);
    add_inplace(pctx, lhs, rhs);
}

}  // namespace obelisk::primitives

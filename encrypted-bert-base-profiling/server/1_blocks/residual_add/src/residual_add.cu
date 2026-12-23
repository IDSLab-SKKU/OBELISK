#include "residual_add.cuh"

namespace obelisk::blocks {

void residual_add_inplace(const obelisk::CkksContext&       ctx,
                          PhantomCiphertext&       a,
                          const PhantomCiphertext& b) {
    add_inplace(ctx.context(), a, b);
}

PhantomCiphertext residual_add(const obelisk::CkksContext&       ctx,
                                        const PhantomCiphertext& a,
                                        const PhantomCiphertext& b) {
    PhantomCiphertext out = a;        // copy a; phantom's add() does the same internally
    residual_add_inplace(ctx, out, b);
    return out;
}

}  // namespace obelisk::blocks

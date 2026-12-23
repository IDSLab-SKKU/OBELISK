#include "encode_scalar.cuh"

#include <vector>

namespace obelisk::primitives {

PhantomPlaintext encode_scalar(const obelisk::CkksContext& ctx,
                               double                      value,
                               std::size_t                 chain_index,
                               double                      scale) {
    const std::size_t slot_count = ctx.encoder().slot_count();
    std::vector<double> vals(slot_count, value);
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), vals, scale, pt, chain_index);
    return pt;
}

}  // namespace obelisk::primitives

// bias_add — broadcast plaintext bias add for column-packed Tensor.
//
// Each b[c] is encoded as a constant plaintext (slot_count copies of b[c]),
// then added to X[c] via phantom's add_plain_inplace. Plain add is exact in
// the message space and level-free.
//
// Validation: caller must align chain_index/scale across X. The block
// inspects X[0] and uses those values for every encode — checking that
// X[i] matches X[0]. NaN/Inf bias entries throw early so we don't leak
// garbage into the ct.

#include "bias_add.cuh"

#include "phantom.h"   // add_plain_inplace

#include <cmath>
#include <stdexcept>
#include <string>

namespace obelisk::blocks {

namespace {

void check_inputs(const Tensor&               X,
                  const std::vector<double>&  b) {
    if (X.size() != b.size()) {
        throw std::runtime_error(
            "bias_add: X.size()=" + std::to_string(X.size()) +
            " != b.size()=" + std::to_string(b.size()));
    }
    if (X.empty()) return;

    const std::size_t L = X[0].chain_index();
    const double      s = X[0].scale();
    for (std::size_t c = 0; c < X.size(); ++c) {
        if (X[c].chain_index() != L) {
            throw std::runtime_error(
                "bias_add: X[" + std::to_string(c) + "].chain_index() disagrees with X[0]");
        }
        if (X[c].scale() != s) {
            throw std::runtime_error(
                "bias_add: X[" + std::to_string(c) + "].scale() disagrees with X[0]");
        }
        if (!std::isfinite(b[c])) {
            throw std::runtime_error(
                "bias_add: b[" + std::to_string(c) + "] is NaN or Inf");
        }
    }
}

// Encode `value` as a slot-broadcast plaintext at the target ct's chain_index
// + scale. Equivalent to softmax/layernorm/gelu's local helper; inlined here
// to keep the block self-contained (1 block = 1 .cu rule).
PhantomPlaintext encode_broadcast(CkksContext& ctx,
                                  double       value,
                                  std::size_t  chain_index,
                                  double       scale) {
    const std::size_t slot_count = ctx.encoder().slot_count();
    std::vector<double> vals(slot_count, value);
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), vals, scale, pt, chain_index);
    return pt;
}

}  // namespace

void bias_add_inplace(CkksContext&                ctx,
                      Tensor&                     X,
                      const std::vector<double>&  b) {
    check_inputs(X, b);
    const auto& pctx = ctx.context();
    for (std::size_t c = 0; c < X.size(); ++c) {
        PhantomPlaintext pt =
            encode_broadcast(ctx, b[c], X[c].chain_index(), X[c].scale());
        add_plain_inplace(pctx, X[c], pt);
    }
}

Tensor bias_add(CkksContext&                ctx,
                const Tensor&               X,
                const std::vector<double>&  b) {
    Tensor out = X;          // deep copy
    bias_add_inplace(ctx, out, b);
    return out;
}

}  // namespace obelisk::blocks

#include "ffn_layernorm2.cuh"

#include "bert_ln2_l2.cuh"   // blocks::bert_ln2_l2::bert_ln_l2

namespace obelisk::pipeline {

Tensor ffn_layernorm2(CkksContext&               ctx,
                      Bts&                       bts,
                      Tensor                     input,
                      const std::vector<double>& gamma,
                      const std::vector<double>& beta,
                      double                     eps,
                      bool                       fuse_affine) {
    // Thin wrapper — the L=2-entry, u_i-BTS LayerNorm lives in the block.
    // input moved through so the block frees it once u is built.
    return blocks::bert_ln2_l2::bert_ln_l2(ctx, bts, std::move(input), gamma, beta,
                                           eps, fuse_affine);
}

}  // namespace obelisk::pipeline

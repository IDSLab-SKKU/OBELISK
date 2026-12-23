#include "layernorm1.cuh"

#include "bert_ln_l16.cuh"   // OBELISK's L=16 → L=14 BERT LN block (LN1 & LN2)

namespace obelisk::pipeline {

Tensor layernorm1(CkksContext&               ctx,
                  Bts&                       bts,
                  Tensor                     input,
                  const std::vector<double>& gamma,
                  const std::vector<double>& beta,
                  double                     eps) {
    // The bert_ln_l16 block is the production LN: input L=16, 2 partial BTS,
    // γ fused into r before final mul, output L=14. Used for BOTH
    // post-attention LN1 and post-FFN LN2 — only (γ, β) differ between roles.
    // input moved through so the block frees it once u is built.
    return blocks::bert_ln_l16::bert_ln(ctx, bts, std::move(input), gamma, beta, eps);
}

}  // namespace obelisk::pipeline

// matmul_ctct — generic column-packed ct·ct slice dot product.
//
// Extracted from the inner kernel of pipeline/attention/2_qkt (and reusable by
// sm_v). See matmul_ctct.cuh for the contract.

#include "matmul_ctct.cuh"

#include "phantom.h"   // multiply, add_inplace, relinearize_inplace,
                       // rescale_to_next_inplace.

#include <stdexcept>
#include <string>

namespace obelisk::blocks {

namespace {

void check_inputs(const Tensor& A, std::size_t a_start,
                  const Tensor& B, std::size_t b_start,
                  std::size_t   len) {
    if (len == 0) {
        throw std::runtime_error("matmul_ctct: len == 0");
    }
    if (a_start + len > A.size()) {
        throw std::runtime_error(
            "matmul_ctct: a_start+len=" + std::to_string(a_start + len) +
            " > A.size()=" + std::to_string(A.size()));
    }
    if (b_start + len > B.size()) {
        throw std::runtime_error(
            "matmul_ctct: b_start+len=" + std::to_string(b_start + len) +
            " > B.size()=" + std::to_string(B.size()));
    }
    const std::size_t L = A[a_start].chain_index();
    const double      s = A[a_start].scale();
    for (std::size_t c = 0; c < len; ++c) {
        if (A[a_start + c].chain_index() != L || B[b_start + c].chain_index() != L) {
            throw std::runtime_error(
                "matmul_ctct: chain_index mismatch at slice offset " +
                std::to_string(c));
        }
        if (A[a_start + c].scale() != s || B[b_start + c].scale() != s) {
            throw std::runtime_error(
                "matmul_ctct: scale mismatch at slice offset " +
                std::to_string(c));
        }
    }
}

}  // namespace

PhantomCiphertext
matmul_ctct(CkksContext&     ctx,
            const Tensor&    A,
            std::size_t      a_start,
            const Tensor&    B,
            std::size_t      b_start,
            std::size_t      len,
            double           output_scale) {
    check_inputs(A, a_start, B, b_start, len);

    const auto& pctx  = ctx.context();
    auto&       relin = ctx.relin_key();

    // acc = A[a_start] * B[b_start]   (ct·ct → degree 3, deferred relin)
    PhantomCiphertext acc = multiply(pctx, A[a_start], B[b_start]);
    for (std::size_t c = 1; c < len; ++c) {
        PhantomCiphertext tmp =
            multiply(pctx, A[a_start + c], B[b_start + c]);
        add_inplace(pctx, acc, tmp);
    }

    relinearize_inplace(pctx, acc, relin);
    rescale_to_next_inplace(pctx, acc);
    acc.set_scale(output_scale);
    return acc;
}

}  // namespace obelisk::blocks

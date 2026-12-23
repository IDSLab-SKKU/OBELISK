// OBELISK addition (phantom-fhe-patch) — purely additive source (no vendored
// counterpart). Lets alpha (special_modulus_size) NOT divide the number of Q
// primes, by generating a short LAST digit key instead of dropping it.
//
// WHY. Vendored keygen allocates dnum = floor(size_Q / alpha) digit keys
// (secretkey.cu), while key-switching iterates beta_l = ceil(l / alpha)
// (rns.cu:149) and indexes evks[0..beta_l-1] (eval_key_switch.cu:44). When alpha
// does not divide size_Q the two disagree at the top level and the inner-product
// kernel reads past the end of a dnum-long pointer array -- an illegal access with
// no validation anywhere. Without this file alpha must divide Q,
// which at a prime Q (e.g. Q=17) leaves only alpha=1 and shuts out the whole
// large-alpha regime the security budget would otherwise allow.
//
// The restriction is an artifact, not hybrid key-switching mathematics: a short
// final digit is standard (OpenFHE numLargeDigits, SEAL, Lattigo), and phantom's
// own RNS layer already builds a correctly-sized ragged last digit
// (rns.cu:153, size_PartQl = size_Ql - alpha*(beta-1)). Only keygen needs the ceiling.
//
// THIS FILE supplies the one kernel that needs to change. The vendored
// `multiply_temp_mod_and_add_rns_poly` walks tid < n*dnum*alpha and uses
// mod_idx = tid/n to index modulus[] and bigP_mod_q[] -- safe only while
// dnum*alpha <= size_Q, i.e. under floor. With ceil, the last digit overhangs and
// mod_idx runs past size_Q (bigP_mod_q is allocated size_Q, rns.cu:123). Adding a
// bound is all it takes. It lives here rather than in a shadowed polymath.cu so
// that 780-line file, shared by many unrelated kernels, stays vendored.

#include "polymath.cuh"

using namespace phantom::util;
using namespace phantom::arith;

// Same body as polymath.cu's multiply_temp_mod_and_add_rns_poly, plus `size_Q`:
// threads whose RNS index overhangs the chain do nothing. Those slots belong to
// the short last digit and carry no prime.
__global__ void obelisk_multiply_temp_mod_and_add_rns_poly_ragged(
        const uint64_t *operand1, const uint64_t *const *operand2, const DModulus *modulus,
        uint64_t **result, const size_t n, const size_t dnum, const size_t alpha,
        const uint64_t *bigP_mod_q, const uint64_t *bigP_mod_q_shoup, const size_t size_Q) {
    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
         tid < n * dnum * alpha;
         tid += blockDim.x * gridDim.x) {
        const size_t mod_idx = tid / n;
        if (mod_idx >= size_Q) continue;          // <-- the whole fix
        const size_t twr = tid / (alpha * n);
        uint64_t qi = modulus[mod_idx].value();
        uint64_t factor = bigP_mod_q[mod_idx];
        uint64_t factor_shoup = bigP_mod_q_shoup[mod_idx];
        uint64_t tmp = multiply_and_reduce_shoup(operand1[tid], factor, factor_shoup, qi);
        result[twr][tid] = add_uint64_uint64_mod(operand2[twr][tid], tmp, qi);
    }
}

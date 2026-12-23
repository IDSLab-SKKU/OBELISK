// OBELISK addition (phantom-fhe-patch) — purely additive source (no vendored
// counterpart). Implements PhantomRelinKey::seed_compress_a / seed_regen_a:
// PRNG-seed key compression (the "L3" lever of GALOIS_KEY_MEMORY_LATENCY.md).
//
// A relin/keyswitch key holds `dnum` public_keys, each a size-2 ciphertext
// [c0 = -(a*s+e), c1 = a] stored as one contiguous device buffer of
// 2 * size_QP * N uint64. The second half (c1 = a) is the uniform random poly
// that carries no secret; it can be regenerated from a stored PRNG seed.
//
//   seed_compress_a : retain per-public_key seed, free the `a` half  (~2x ↓).
//   seed_regen_a    : re-expand and re-sample `a` from the seed (regen cost).
//
// Layout / sampling mirror exactly secretkey.cu::generate_one_kswitch_key and
// encrypt_zero_symmetric (is_ntt_form == true branch): c1 is sampled directly
// in NTT domain by sample_uniform_poly, so regen = re-run that one kernel on
// the c1 half. No NTT transform is applied to c1 in the ntt path.

#include "ntt.cuh"
#include "rns.cuh"
#include "secretkey.h"
#include "prng.cuh"
#include "common.h"

#include <vector>

using namespace std;
using namespace phantom;
using namespace phantom::util;
using namespace phantom::arith;

// Pull the key-level dimensions exactly as generate_one_kswitch_key does.
static inline void seed_key_dims(const PhantomContext &context,
                                 size_t &poly_degree, size_t &size_QP) {
    auto &key_context_data = context.get_context_data(0);
    auto &key_parms = key_context_data.parms();
    auto &key_modulus = key_parms.coeff_modulus();
    poly_degree = key_parms.poly_modulus_degree();
    size_QP = key_modulus.size();
}

void PhantomRelinKey::seed_compress_a(const PhantomContext &context) {
    if (a_compressed_) return;
    if (public_keys_.empty()) return;

    const auto &stream =
        phantom::util::global_variables::default_stream->get_stream();

    size_t poly_degree, size_QP;
    seed_key_dims(context, poly_degree, size_QP);
    const size_t half = size_QP * poly_degree;          // one poly (c0 OR c1)
    const size_t seed_bytes = phantom::util::global_variables::prng_seed_byte_count;

    a_seeds_.clear();
    a_seeds_.reserve(public_keys_.size());

    for (auto &pk : public_keys_) {
        // Sanity: each public_key buffer is exactly [c0 | c1] = 2 * half.
        const size_t n = pk.get_n();
        if (n != 2 * half) {
            // Unexpected layout — leave this key untouched (honest no-op).
            a_seeds_.emplace_back();
            continue;
        }

        // Retain a fresh PRNG seed for this key's `a`. `a` regenerated from this
        // fresh seed is not the key's original `a`, so OBELISK_BTS_KEY_SEED=1
        // (off by default) is a footprint measurement only.
        auto seed = make_cuda_auto_ptr<uint8_t>(seed_bytes, stream);
        random_bytes(seed.get(), seed_bytes, stream);

        // Shrink the device allocation to the c0 half only.
        auto c0_only = make_cuda_auto_ptr<uint64_t>(half, stream);
        cudaDeviceSynchronize();
        // Stream-ordered D2D: the old 2*half buffer is cudaFreeAsync'd on
        // `stream` by the move below, so the copy must be ordered on that
        // same stream (a null-stream cudaMemcpy is not) or the mempool can
        // recycle the source while the copy is still reading it.
        cudaMemcpyAsync(c0_only.get(), pk.get(), half * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, stream);
        pk = std::move(c0_only);           // frees the old 2*half buffer

        a_seeds_.emplace_back(std::move(seed));
    }

    a_compressed_ = true;
}

void PhantomRelinKey::seed_regen_a(const PhantomContext &context) {
    if (!a_compressed_) return;
    if (public_keys_.empty()) { a_compressed_ = false; return; }

    const auto &stream =
        phantom::util::global_variables::default_stream->get_stream();

    size_t poly_degree, size_QP;
    seed_key_dims(context, poly_degree, size_QP);
    const size_t half = size_QP * poly_degree;
    auto base_rns = context.gpu_rns_tables().modulus();

    const uint64_t gridDimGlb =
        static_cast<uint64_t>(poly_degree) * size_QP / blockDimGlb.x;

    for (size_t i = 0; i < public_keys_.size(); ++i) {
        auto &pk = public_keys_[i];
        if (pk.get_n() != half) continue;  // not in compressed state; skip
        if (i >= a_seeds_.size() || a_seeds_[i].get() == nullptr) continue;

        // Re-expand to full [c0 | c1] and copy c0 back.
        auto full = make_cuda_auto_ptr<uint64_t>(2 * half, stream);
        cudaDeviceSynchronize();
        // Stream-ordered D2D, same reason as seed_compress_a: the compressed
        // pk buffer is cudaFreeAsync'd on `stream` when replaced below.
        cudaMemcpyAsync(full.get(), pk.get(), half * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, stream);

        // Re-sample c1 = a from the retained seed (NTT-domain, in place),
        // exactly as encrypt_zero_symmetric does for the ntt branch.
        uint64_t *c1 = full.get() + half;
        sample_uniform_poly<<<gridDimGlb, blockDimGlb, 0, stream>>>(
            c1, a_seeds_[i].get(), base_rns, poly_degree, size_QP);

        pk = std::move(full);
    }

    // Rebuild the device pointer table (public_keys_ptr_) — the keyswitch
    // kernel reads through it, and the buffers were reallocated above.
    const size_t dnum = public_keys_.size();
    std::vector<uint64_t *> pk_ptr(dnum);
    for (size_t t = 0; t < dnum; ++t) pk_ptr[t] = public_keys_[t].get();
    cudaDeviceSynchronize();
    cudaMemcpy(public_keys_ptr_.get(), pk_ptr.data(),
               sizeof(uint64_t *) * dnum, cudaMemcpyHostToDevice);

    a_seeds_.clear();
    a_compressed_ = false;
    cudaDeviceSynchronize();
}

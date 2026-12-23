// OBELISK addition (phantom-fhe-patch) — purely additive source (no vendored
// counterpart). Sparse-secret encapsulation (SSE) support, inert unless called:
//
//   PhantomSecretKey::create_kswitch_key_from(context, from)
//       key-switching key for (from -> this), built by the same
//       generate_one_kswitch_key that relinearization and rotation keys use,
//       with `from`'s secret (power 1, NTT form over all QP primes) as the
//       new key.
//   PhantomRelinKey::restrict_to_lowest_level(context)
//       keep only the rows a key switch at the lowest level reads (q0 and the
//       special primes of digit 0) and zero the rest, including every other
//       digit. Applied to the dense -> sparse key, so the sparse secret only
//       appears in RLWE samples modulo q0 * P.
//
// Layout follows generate_one_kswitch_key: dnum public_keys, each a size-2
// ciphertext stored as one buffer of 2 * size_QP * N uint64 (c0 then c1), with
// rows ordered q_0 .. q_{size_Q-1}, p_0 .. p_{size_P-1}.

#include "secretkey.h"
#include "common.h"
#include "ntt.cuh"

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace phantom;
using namespace phantom::util;

void PhantomSecretKey::sparsify_to_hamming_weight(const PhantomContext &context, size_t hamming_weight) {
    const auto &s = phantom::util::global_variables::default_stream->get_stream();
    if (!gen_flag_ || sk_max_power_ != 1) {
        throw std::logic_error("sparsify_to_hamming_weight: call right after generating the secret key");
    }
    const auto &parms = context.get_context_data(0).parms();
    const size_t N = parms.poly_modulus_degree();
    const size_t L = parms.coeff_modulus().size();

    // The key is stored in NTT form; bring it back to coefficients.
    nwt_2d_radix8_backward_inplace(secret_key_array_.get(), context.gpu_rns_tables(), L, 0, s);
    std::vector<uint64_t> host(N * L);
    cudaMemcpyAsync(host.data(), secret_key_array_.get(), N * L * sizeof(uint64_t), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);

    // Nonzero positions are the same in every RNS row; read them from row 0.
    std::vector<size_t> nonzero;
    for (size_t i = 0; i < N; ++i) {
        if (host[i] != 0) nonzero.push_back(i);
    }
    std::cout << "[sse] sparse secret: " << nonzero.size() << " nonzero coefficients -> "
              << std::min(nonzero.size(), hamming_weight) << std::endl;
    if (nonzero.size() > hamming_weight) {
        // The kept positions are a uniformly random hamming_weight-subset of the nonzero
        // positions, drawn from the OS's cryptographic randomness (std::random_device) one
        // index at a time: a partial Fisher-Yates from the end leaves the kept subset in the
        // last hamming_weight entries. A std::mt19937 seeded with one 32-bit value would
        // allow at most 2^32 distinct subsets.
        std::random_device rd;
        for (size_t i = nonzero.size() - 1, kept = 0; kept < hamming_weight; --i, ++kept) {
            std::uniform_int_distribution<size_t> pick(0, i);
            std::swap(nonzero[i], nonzero[pick(rd)]);
        }
        const size_t to_zero = nonzero.size() - hamming_weight;
        for (size_t k = 0; k < to_zero; ++k) {
            for (size_t r = 0; r < L; ++r) host[r * N + nonzero[k]] = 0;
        }
        cudaMemcpyAsync(secret_key_array_.get(), host.data(), N * L * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
    }
    nwt_2d_radix8_forward_inplace(secret_key_array_.get(), context.gpu_rns_tables(), L, 0, s);
    cudaStreamSynchronize(s);
    std::fill(host.begin(), host.end(), 0);
}

PhantomRelinKey PhantomSecretKey::create_kswitch_key_from(const PhantomContext &context,
                                                          const PhantomSecretKey &from) const {
    const auto &s = phantom::util::global_variables::default_stream->get_stream();
    if (from.sk_max_power_ < 1 || from.secret_key_array() == nullptr) {
        throw std::invalid_argument("create_kswitch_key_from: source secret key not initialized");
    }
    PhantomRelinKey key;
    // secret_key_array() holds s, s^2, ...; its first coeff_mod_size * N block is s itself.
    generate_one_kswitch_key(context, from.secret_key_array(), key, s);
    key.gen_flag_ = true;
    return key;
}

void PhantomRelinKey::restrict_to_lowest_level(const PhantomContext &context) {
    const auto &s = phantom::util::global_variables::default_stream->get_stream();
    const auto &parms = context.get_context_data(0).parms();
    const size_t N = parms.poly_modulus_degree();
    const size_t size_QP = parms.coeff_modulus().size();
    const size_t size_P = parms.special_modulus_size();
    const size_t size_Q = size_QP - size_P;
    for (size_t twr = 0; twr < public_keys_.size(); ++twr) {
        uint64_t *pk = public_keys_[twr].get();
        for (size_t poly = 0; poly < 2; ++poly) {
            uint64_t *base = pk + poly * size_QP * N;
            if (twr == 0) {
                if (size_Q > 1) cudaMemsetAsync(base + N, 0, (size_Q - 1) * N * sizeof(uint64_t), s);
            } else {
                cudaMemsetAsync(base, 0, size_QP * N * sizeof(uint64_t), s);
            }
        }
    }
    cudaStreamSynchronize(s);
}

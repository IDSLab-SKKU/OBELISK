#pragma once
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// for nwt_2d_radix8_{forward,backward}_inplace used by the ternary sk transfer below
#include "ntt.cuh"

#include "context.cuh"

#include "plaintext.h"
#include "ciphertext.h"
#include "prng.cuh"

class PhantomSecretKey;

class PhantomPublicKey;

class PhantomRelinKey;

class PhantomGaloisKey;

class PhantomPublicKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;
    PhantomCiphertext pk_;
    phantom::util::cuda_auto_ptr<uint8_t> prng_seed_a_; // for compress pk

    /** Encrypt zero using the public key, internal function, no modulus switch here.
     * @param[in] context PhantomContext
     * @param[inout] cipher The generated ciphertext
     * @param[in] chain_index The id of the corresponding context data
     * @param[in] is_ntt_form Whether the ciphertext should be in NTT form
     */
    void encrypt_zero_asymmetric_internal_internal(const PhantomContext &context, PhantomCiphertext &cipher,
                                                   size_t chain_index,
                                                   bool is_ntt_form, const cudaStream_t &stream) const;

public:

    /** Encrypt zero using the public key, and perform the model switch is necessary
     * @brief pk [pk0, pk1], ternary variable u, cbd (gauss) noise e0, e1, return [pk0*u+e0, pk1*u+e1]
     * @param[in] context PhantomContext
     * @param[inout] cipher The generated ciphertext
     * @param[in] chain_index The id of the corresponding context data
     */
    void encrypt_zero_asymmetric_internal(const PhantomContext &context, PhantomCiphertext &cipher,
                                          size_t chain_index, const cudaStream_t &stream) const;

public:

    PhantomPublicKey() = default;

    PhantomPublicKey(const PhantomPublicKey &) = delete;

    PhantomPublicKey &operator=(const PhantomPublicKey &) = delete;

    PhantomPublicKey(PhantomPublicKey &&) = default;

    PhantomPublicKey &operator=(PhantomPublicKey &&) = default;

    ~PhantomPublicKey() = default;

    /** asymmetric encryption.
     * @brief: asymmetric encryption requires modulus switching.
     * @param[in] context PhantomContext
     * @param[in] plain The data to be encrypted
     * @param[out] cipher The generated ciphertext
     */
    void encrypt_asymmetric(const PhantomContext &context, const PhantomPlaintext &plain, PhantomCiphertext &cipher,
                            const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // for python wrapper

    inline PhantomCiphertext encrypt_asymmetric(const PhantomContext &context, const PhantomPlaintext &plain,
                                                const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
        PhantomCiphertext cipher;
        encrypt_asymmetric(context, plain, cipher, stream_wrapper);
        return cipher;
    }

    // Return number of bytes allocated on device for this public key
    [[nodiscard]] inline size_t device_bytes() const noexcept
    {
        size_t bytes = 0;
        bytes += pk_.device_bytes();
        bytes += prng_seed_a_.get_n() * sizeof(uint8_t);
        return bytes;
    }
};

/** PhantomRelinKey contains the relinear key in RNS and NTT form
 * gen_flag denotes whether the secret key has been generated.
 */
class PhantomRelinKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;
    phantom::parms_id_type parms_id_ = phantom::parms_id_zero;
    std::vector<phantom::util::cuda_auto_ptr<uint64_t>> public_keys_;
    phantom::util::cuda_auto_ptr<uint64_t *> public_keys_ptr_;

public:

    PhantomRelinKey() = default;

    PhantomRelinKey(const PhantomRelinKey &) = delete;

    PhantomRelinKey &operator=(const PhantomRelinKey &) = delete;

    PhantomRelinKey(PhantomRelinKey &&) = default;

    PhantomRelinKey &operator=(PhantomRelinKey &&) = default;

    ~PhantomRelinKey() = default;

    [[nodiscard]] inline auto public_keys_ptr() const {
        return public_keys_ptr_.get();
    }

    // Return number of bytes allocated on device for this relinearization key
    [[nodiscard]] inline size_t device_bytes() const noexcept
    {
        size_t bytes = 0;
        for (const auto &pk : public_keys_)
        {
            bytes += pk.get_n() * sizeof(uint64_t);
        }
        return bytes;
    }

    // ----------------------------------------------------------------------
    // OBELISK addition (phantom-fhe-patch): PRNG-seed key compression (L3).
    //
    // A keyswitch/relin key public_key is a ciphertext [c0 = -(a*s+e), c1 = a]
    // stored as one contiguous buffer of 2 * size_QP * N uint64. The `a` half
    // (c1, the second size_QP*N block) is sampled UNIFORMLY at random and
    // carries no secret. The standard SEAL/OpenFHE "seeded key compression"
    // stores only the PRNG seed for `a` and regenerates it on demand.
    //
    //  seed_compress_a()  : retains the per-public_key seed, frees the `a`
    //                       half of each public_key buffer (shrinks the device
    //                       allocation to ~half). device_bytes() then reports
    //                       the compressed (storage/transport) footprint. The
    //                       key is NOT usable for keyswitch in this state.
    //  seed_regen_a()     : re-expands each public_key to full size and
    //                       re-samples `a` from the retained seed, restoring a
    //                       byte-identical, usable key. Measures regen latency.
    //
    // Definitions live in phantom-fhe-patch/src/secretkey_seed_compress.cu.
    // Implemented as members because public_keys_ is private (friend
    // PhantomSecretKey only). Inert unless explicitly called.
    void seed_compress_a(const PhantomContext &context);
    void seed_regen_a(const PhantomContext &context);

    // True if this key is currently in the compressed (a-freed) state.
    [[nodiscard]] inline bool a_compressed() const noexcept { return a_compressed_; }

    // OBELISK addition (phantom-fhe-patch): sparse-secret encapsulation (SSE).
    // Zero every row that a key switch at the lowest level never reads, keeping
    // only q0 and the special primes of digit 0, and clear the other digits.
    // Applied to the dense -> sparse key, so the sparse secret only appears in
    // RLWE samples modulo q0 * P. Additive and inert unless called.
    // Definition in phantom-fhe-patch/src/secretkey_sse.cu.
    void restrict_to_lowest_level(const PhantomContext &context);

private:
    // Retained PRNG seed for the `a` half of each public_key (one per dnum
    // tower). Populated by seed_compress_a; empty otherwise.
    std::vector<phantom::util::cuda_auto_ptr<uint8_t>> a_seeds_;
    bool a_compressed_ = false;
};

/** PhantomGaloisKey stores Galois keys.
 * gen_flag denotes whether the Galois key has been generated.
 */
class PhantomGaloisKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;
    phantom::parms_id_type parms_id_ = phantom::parms_id_zero;
    std::vector<PhantomRelinKey> relin_keys_;

public:

    PhantomGaloisKey() = default;

    PhantomGaloisKey(const PhantomGaloisKey &) = delete;

    PhantomGaloisKey &operator=(const PhantomGaloisKey &) = delete;

    PhantomGaloisKey(PhantomGaloisKey &&) = default;

    PhantomGaloisKey &operator=(PhantomGaloisKey &&) = default;

    ~PhantomGaloisKey() = default;

    [[nodiscard]] auto &get_relin_keys(size_t index) const {
        return relin_keys_.at(index);
    }

    // OBELISK addition (phantom-fhe-patch): PRNG-seed key compression (L3).
    // Compress / regenerate the `a` half of every relin key in this Galois key
    // set. See PhantomRelinKey::seed_compress_a / seed_regen_a.
    inline void seed_compress_a(const PhantomContext &context) {
        for (auto &rk : relin_keys_) rk.seed_compress_a(context);
    }
    inline void seed_regen_a(const PhantomContext &context) {
        for (auto &rk : relin_keys_) rk.seed_regen_a(context);
    }

    // Return number of bytes allocated on device for this Galois key set
    [[nodiscard]] inline size_t device_bytes() const noexcept
    {
        size_t bytes = 0;
        for (const auto &rk : relin_keys_)
        {
            bytes += rk.device_bytes();
        }
        return bytes;
    }
};

/** PhantomSecretKey contains the secret key in RNS and NTT form
 * gen_flag denotes whether the secret key has been generated.
 */
class PhantomSecretKey {

private:

    bool gen_flag_ = false;
    uint64_t chain_index_ = 0;
    uint64_t sk_max_power_ = 0; // the max power of secret key
    uint64_t poly_modulus_degree_ = 0;
    uint64_t coeff_modulus_size_ = 0;

    phantom::util::cuda_auto_ptr<uint64_t> data_rns_;
    phantom::util::cuda_auto_ptr<uint64_t> secret_key_array_; // the powers of secret key

    /** Generate the powers of secret key
     * @param[in] context PhantomContext
     * @param[in] max_power the mox power of secret key
     * @param[out] secret_key_array
     */
    void compute_secret_key_array(const PhantomContext &context, size_t max_power, const cudaStream_t &stream);

    [[nodiscard]] inline auto secret_key_array() const {
        return secret_key_array_.get();
    }

    void gen_secretkey(const PhantomContext &context, const cudaStream_t &stream);

    /** Generate one public key for this secret key
     * Return PhantomPublicKey
     * @param[in] context PhantomContext
     * @param[inout] relin_key The generated relinear key
     * @throws std::invalid_argument if secret key or relinear key has not been inited
     */
    void generate_one_kswitch_key(const PhantomContext &context, uint64_t *new_key, PhantomRelinKey &relin_key,
                                  const cudaStream_t &stream) const;

    void
    bfv_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination,
                const cudaStream_t &stream);

    void
    ckks_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination,
                 const cudaStream_t &stream);

    void
    bgv_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination,
                const cudaStream_t &stream);

public:

    explicit inline PhantomSecretKey(const PhantomContext &context) {
        gen_secretkey(context, phantom::util::global_variables::default_stream->get_stream());
    }

    PhantomSecretKey(const PhantomSecretKey &) = delete;

    PhantomSecretKey &operator=(const PhantomSecretKey &) = delete;

    PhantomSecretKey(PhantomSecretKey &&) = default;

    PhantomSecretKey &operator=(PhantomSecretKey &&) = default;

    ~PhantomSecretKey() = default;

    [[nodiscard]] PhantomPublicKey gen_publickey(const PhantomContext &context) const;

    [[nodiscard]] PhantomRelinKey gen_relinkey(const PhantomContext &context);

    // OBELISK addition (phantom-fhe-patch): sparse-secret encapsulation (SSE).
    // Key-switching key that moves a ciphertext from `from`'s secret to this
    // secret, both over the same modulus chain. Built by the same
    // generate_one_kswitch_key as relinearization and rotation keys. Additive;
    // the existing key paths are unchanged. Definition in src/secretkey_sse.cu.
    [[nodiscard]] PhantomRelinKey create_kswitch_key_from(const PhantomContext &context,
                                                          const PhantomSecretKey &from) const;

    // OBELISK addition (phantom-fhe-patch): sparse-secret encapsulation (SSE).
    // Zero randomly chosen nonzero coefficients of a freshly generated secret
    // until `hamming_weight` remain, the same procedure gen_secretkey applies
    // when the parameters carry a Hamming weight. Lets a sparse secret be made
    // under the main context without building a second PhantomContext, whose
    // constructor would replace the global default stream. Call right after
    // construction (no powers computed yet). Definition in src/secretkey_sse.cu.
    void sparsify_to_hamming_weight(const PhantomContext &context, size_t hamming_weight);

    [[nodiscard]] PhantomGaloisKey create_galois_keys(const PhantomContext &context) const;

    [[nodiscard]] PhantomGaloisKey create_galois_keys_from_elts(PhantomContext &context,const std::vector<uint32_t> &elts) const;

    [[nodiscard]] PhantomGaloisKey create_galois_keys_from_steps(PhantomContext &context, const std::vector<int> &steps) const; 

    /** Encrypt zero using the secret key, the ciphertext is in NTT form
     * @param[in] context PhantomContext
     * @param[inout] cipher The generated ciphertext
     * @param[in] chain_index The index of the context data
     * @param[in] is_ntt_form Whether the ciphertext needs to be in NTT form
     */
    void encrypt_zero_symmetric(const PhantomContext &context, PhantomCiphertext &cipher, const uint8_t *prng_seed_a,
                                size_t chain_index, bool is_ntt_form, const cudaStream_t &stream) const;

    /** Symmetric encryption, the plaintext and ciphertext are in NTT form
     * @param[in] context PhantomContext
     * @param[in] plain The data to be encrypted
     * @param[out] cipher The generated ciphertext
     */
    void
    encrypt_symmetric(const PhantomContext &context, const PhantomPlaintext &plain, PhantomCiphertext &cipher,
                      const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) const;

    /** decryption
     * @param[in] context PhantomContext
     * @param[in] cipher The ciphertext to be decrypted
     * @param[out] plain The plaintext
     */
    void decrypt(const PhantomContext &context, const PhantomCiphertext &cipher, PhantomPlaintext &plain,
                 const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // for python wrapper

    [[nodiscard]] inline PhantomCiphertext
    encrypt_symmetric(const PhantomContext &context, const PhantomPlaintext &plain,
                      const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) const {
        PhantomCiphertext cipher;
        encrypt_symmetric(context, plain, cipher, stream_wrapper);
        return cipher;
    }

    [[nodiscard]] inline PhantomPlaintext
    decrypt(const PhantomContext &context, const PhantomCiphertext &cipher,
            const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
        PhantomPlaintext plain;
        decrypt(context, cipher, plain, stream_wrapper);
        return plain;
    }

    /**
    Computes the invariant noise budget (in bits) of a ciphertext. The
    invariant noise budget measures the amount of room there is for the noise
    to grow while ensuring correct decryptions. This function works only with
    the BFV scheme.
    * @param[in] context PhantomContext
    * @param[in] cipher The ciphertext to be decrypted
    */
    [[nodiscard]] int invariant_noise_budget(const PhantomContext &context, const PhantomCiphertext &cipher,
                                             const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // Newly added for debugging purposes
    inline void load_secret_key(const PhantomContext &context, std::ifstream &sk_in) {
      std::string line;
      size_t total_line_count = 0;
    
      auto new_sk_array_data = new uint64_t[context.coeff_mod_size_ * context.poly_degree_];
    
      while (std::getline(sk_in, line)) {
        uint64_t value = std::stoull(line);
        new_sk_array_data[total_line_count] = value;
        total_line_count++;
      }
    
      if (total_line_count != context.coeff_mod_size_ * context.poly_degree_) {
        throw std::invalid_argument("Invalid secret key input.");
      }
    
      // Stream-ordered H2D (same hazard as the secretkey.cu hamming-weight
      // fix): keygen kernels touching secret_key_array_ run on the phantom
      // default stream, and a null-stream cudaMemcpy has no ordering vs that
      // stream under --default-stream per-thread. The device-sync covers
      // writers on any other stream; the stream-sync after makes the host
      // buffer safe to free and the sk visible to all later consumers.
      const auto &s = phantom::util::global_variables::default_stream->get_stream();
      cudaDeviceSynchronize();
      cudaMemcpyAsync(secret_key_array_.get(), new_sk_array_data,
                      context.coeff_mod_size_ * context.poly_degree_ * sizeof(uint64_t),
                      cudaMemcpyHostToDevice, s);
      cudaStreamSynchronize(s);
      delete[] new_sk_array_data;
    }

    // OBELISK addition (phantom-fhe-patch): dump the power-1 NTT-form secret
    // key (the first coeff_mod_size_ * poly_degree_ uint64 of secret_key_array_)
    // to a text stream, one value per line. Exact inverse of load_secret_key:
    //   gen → save_secret_key → (new process) gen → load_secret_key
    // yields an identical secret_key_array_, so ciphertexts produced under the
    // saved key decrypt/operate correctly under the loaded key. The derived
    // public/relin/galois keys do NOT need to be saved — they are regenerated
    // from this same sk in each process (fresh keygen noise is fine; only the
    // sk must match for correctness).
    inline void save_secret_key(const PhantomContext &context, std::ofstream &sk_out) const {
      const size_t n = context.coeff_mod_size_ * context.poly_degree_;
      auto *host = new uint64_t[n];
      // CRITICAL: sync before the D2H copy — phantom keygen / encode kernels
      // run on a non-blocking custom stream; without this the copy can race
      // with in-flight launches (same hazard fixed in obelisk ct_io).
      cudaDeviceSynchronize();
      cudaMemcpy(host, secret_key_array_.get(), n * sizeof(uint64_t),
                 cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < n; ++i) {
        sk_out << host[i] << '\n';
      }
      delete[] host;
    }

    // OBELISK addition (phantom-fhe-patch): CHAIN-INDEPENDENT secret-key transfer.
    //
    // save_secret_key above writes the power-1 NTT form over THIS context's
    // coeff_mod_size_ primes, so the file only loads back into a context with an
    // identical chain (load_secret_key checks the line count). A multi-alpha
    // schedule needs one secret shared by two DIFFERENT chains (different Q,
    // different alpha), which that format cannot express.
    //
    // The secret itself is chain-independent. gen_secretkey samples ONE ternary
    // polynomial (sample_ternary_poly, then the hamming-weight adjustment) in
    // COEFFICIENT form, replicated per RNS prime as {0, 1, q_i - 1}, and only
    // then NTTs it. So the portable object is those N signed coefficients; any
    // context can re-expand them against its own primes. That is what these two
    // move. Round-trip: A.save_ternary -> B.load_ternary gives B a secret_key_
    // array that is B's own NTT form of the same polynomial.
    inline void save_secret_key_ternary(const PhantomContext &context, std::ofstream &out) const {
        const size_t N = context.poly_degree_;
        const size_t L = context.coeff_mod_size_;
        const auto &s = phantom::util::global_variables::default_stream->get_stream();

        // Invert the NTT on a COPY -- the live array must stay in NTT form.
        auto tmp = phantom::util::make_cuda_auto_ptr<uint64_t>(L * N, s);
        cudaDeviceSynchronize();
        cudaMemcpyAsync(tmp.get(), secret_key_array_.get(), L * N * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, s);
        nwt_2d_radix8_backward_inplace(tmp.get(), context.gpu_rns_tables(), L, 0, s);
        std::vector<uint64_t> host(N);
        cudaMemcpyAsync(host.data(), tmp.get(), N * sizeof(uint64_t), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);

        const uint64_t q0 = context.key_context_data().parms().coeff_modulus()[0].value();
        for (size_t i = 0; i < N; ++i) {
            // {0, 1, q0-1} -> {0, +1, -1}. Anything else means the inverse NTT
            // did not land on the ternary polynomial; fail loudly rather than
            // silently writing a wrong key.
            int v;
            if (host[i] == 0ULL)          v = 0;
            else if (host[i] == 1ULL)     v = 1;
            else if (host[i] == q0 - 1ULL) v = -1;
            else throw std::runtime_error("save_secret_key_ternary: coefficient "
                                          + std::to_string(i) + " = " + std::to_string(host[i])
                                          + " is not ternary mod q0");
            out << v << '\n';
        }
    }

    inline void load_secret_key_ternary(const PhantomContext &context, std::ifstream &in) {
        const size_t N = context.poly_degree_;
        const size_t L = context.coeff_mod_size_;
        const auto &coeff_modulus = context.key_context_data().parms().coeff_modulus();

        std::vector<int> tern;
        tern.reserve(N);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            tern.push_back(std::stoi(line));
        }
        if (tern.size() != N) {
            throw std::invalid_argument("load_secret_key_ternary: expected "
                                        + std::to_string(N) + " coefficients, got "
                                        + std::to_string(tern.size()));
        }

        std::vector<uint64_t> host(L * N);
        for (size_t i = 0; i < L; ++i) {
            const uint64_t qi = coeff_modulus[i].value();
            for (size_t j = 0; j < N; ++j) {
                host[i * N + j] = tern[j] == 0 ? 0ULL : (tern[j] > 0 ? 1ULL : qi - 1ULL);
            }
        }
        const auto &s = phantom::util::global_variables::default_stream->get_stream();
        cudaDeviceSynchronize();
        cudaMemcpyAsync(secret_key_array_.get(), host.data(), L * N * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, s);
        nwt_2d_radix8_forward_inplace(secret_key_array_.get(), context.gpu_rns_tables(), L, 0, s);
        cudaStreamSynchronize(s);
        chain_index_ = 0;
        sk_max_power_ = 1;
        gen_flag_ = true;
    }

    // Return number of bytes allocated on device for this secret key
    [[nodiscard]] inline size_t device_bytes() const noexcept
    {
        size_t bytes = 0;
        bytes += data_rns_.get_n() * sizeof(uint64_t);
        bytes += secret_key_array_.get_n() * sizeof(uint64_t);
        return bytes;
    }
};

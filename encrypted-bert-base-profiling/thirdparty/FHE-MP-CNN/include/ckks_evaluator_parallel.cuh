#pragma once

#include <complex>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "phantom.h"

namespace fhe_mp_cnn {
using namespace std;
using namespace phantom;
using phantom::util::cuda_stream_wrapper;

// OBELISK: fast key for the scale-independent encode-template cache. The bootstrap
// re-encodes each FIXED diagonal at many runtime scales; the diagonal content is the
// template's identity (scale-independent). A strided sample (+ size + endpoints) is
// distinctive enough — a collision would fail the boot accuracy gate, which is checked.
static inline uint64_t obelisk_hash_complex_vec(const std::vector<std::complex<double>> &v) {
  // MurmurHash3-style over all bytes: strong avalanche so distinct diagonals get distinct
  // 64-bit keys (plain FNV-1a collided on these structured double patterns). At ~316
  // diagonals the residual collision probability is ~316^2/2^64 ~ 5e-15; the boot
  // accuracy gate is the backstop.
  uint64_t h = 1469598103934665603ULL ^ static_cast<uint64_t>(v.size());
  const uint64_t *p = reinterpret_cast<const uint64_t *>(v.data());
  const size_t total = v.size() * 2;  // 2 doubles per complex
  for (size_t i = 0; i < total; ++i) {
    uint64_t k = p[i];
    k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    h ^= k; h = (h << 27) | (h >> 37); h = h * 5 + 0x52dce729ULL;
  }
  h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33;
  return h;
}

class Encoder {
 private:
  PhantomContext *context;
  PhantomCKKSEncoder *encoder;

 public:
  Encoder() = default;

  Encoder(PhantomContext *context, PhantomCKKSEncoder *encoder) {
    this->context = context;
    this->encoder = encoder;
  }

  inline size_t slot_count() { return encoder->slot_count(); }

  inline void reset_sparse_slots() { encoder->reset_sparse_slots(); }

  // =============================
  // Encode with stream
  // =============================
  inline void encode(vector<double> values, size_t chain_index, double scale,
                     PhantomPlaintext &plain,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (values.size() == 1) {
      encode(values[0], chain_index, scale, plain, stream_wrapper);
      return;
    }
    values.resize(encoder->slot_count(), 0.0);
    encoder->encode(*context, values, scale, plain, chain_index, stream_wrapper);
  }

  inline void encode(vector<double> values, double scale, PhantomPlaintext &plain,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (values.size() == 1) {
      encode(values[0], scale, plain, stream_wrapper);
      return;
    }
    values.resize(encoder->slot_count(), 0.0);
    // 默认 chain_index = 1
    encoder->encode(*context, values, scale, plain, 1, stream_wrapper);
  }

  inline void encode(vector<complex<double>> complex_values, double scale, PhantomPlaintext &plain,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (complex_values.size() == 1) {
      encode(complex_values[0], scale, plain, stream_wrapper);
      return;
    }
    complex_values.resize(encoder->slot_count(), 0.0 + 0.0i);
    encoder->encode(*context, complex_values, scale, plain, 1, stream_wrapper);
  }

  // Value inputs (fill all slots with that value)
  inline void encode(double value, size_t chain_index, double scale, PhantomPlaintext &plain,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    vector<double> values(encoder->slot_count(), value);
    encoder->encode(*context, values, scale, plain, chain_index, stream_wrapper);
  }

  inline void encode(double value, double scale, PhantomPlaintext &plain,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    vector<double> values(encoder->slot_count(), value);
    encoder->encode(*context, values, scale, plain, 1, stream_wrapper);
  }

  inline void encode(complex<double> complex_value, double scale, PhantomPlaintext &plain,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    vector<complex<double>> complex_values(encoder->slot_count(), complex_value);
    encoder->encode(*context, complex_values, scale, plain, 1, stream_wrapper);
  }

  // =============================
  // Decode with stream
  // =============================
  template <typename T,
            typename = std::enable_if_t<std::is_same<std::remove_cv_t<T>, double>::value ||
                                        std::is_same<std::remove_cv_t<T>, std::complex<double>>::value>>
  inline void decode(PhantomPlaintext &plain, vector<T> &values,
                     const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    encoder->decode(*context, plain, values, stream_wrapper);
  }
};

class Encryptor {
 private:
  PhantomContext *context;
  PhantomPublicKey *encryptor;

 public:
  Encryptor() = default;

  Encryptor(PhantomContext *context, PhantomPublicKey *encryptor) {
    this->context = context;
    this->encryptor = encryptor;
  }

  inline void encrypt(PhantomPlaintext &plain, PhantomCiphertext &ct,
                      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper; // 暂未向下传递，预留参数
    encryptor->encrypt_asymmetric(*context, plain, ct, stream_wrapper);
  }
};

// Symmetric Encryptor
// class Encryptor {
//  private:
//   PhantomContext *context;
//   PhantomSecretKey *encryptor;
//
//  public:
//   Encryptor() = default;
//
//   Encryptor(PhantomContext *context, PhantomSecretKey *encryptor) {
//     this->context = context;
 //     this->encryptor = encryptor;
//   }
//
//   inline void encrypt(PhantomPlaintext &plain, PhantomCiphertext &ct,
//                       const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
//     (void)stream_wrapper;
//     encryptor->encrypt_symmetric(*context, plain, ct);
//   }
// };

class Evaluator {
 private:
  PhantomContext *context;
  PhantomCKKSEncoder *encoder;

 public:
  Evaluator() = default;
  Evaluator(PhantomContext *context, PhantomCKKSEncoder *encoder) {
    this->context = context;
    this->encoder = encoder;
  }

  // Mod switch
  inline void mod_switch_to_next_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::mod_switch_to_next_inplace(*context, ct);
  }

  inline void mod_switch_to_inplace(PhantomCiphertext &ct, size_t chain_index,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::mod_switch_to_inplace(*context, ct, chain_index);
  }

  inline void mod_switch_to_inplace(PhantomPlaintext &pt, size_t chain_index,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::mod_switch_to_inplace(*context, pt, chain_index);
  }

  inline void rescale_to_next_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::rescale_to_next_inplace(*context, ct, stream_wrapper);
  }

  // Relinearization
  inline void relinearize_inplace(PhantomCiphertext &ct, const PhantomRelinKey &relin_keys,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::relinearize_inplace(*context, ct, relin_keys);
  }

  // Multiplication
  inline void square(PhantomCiphertext &ct, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    multiply(ct, ct, dest, stream_wrapper);
  }

  inline void square_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    multiply_inplace(ct, ct, stream_wrapper);
  }

  inline void multiply(PhantomCiphertext &ct1, const PhantomCiphertext &ct2, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (&ct2 == &dest) {
      multiply_inplace(dest, ct1, stream_wrapper);
    } else {
      dest = ct1;
      multiply_inplace(dest, ct2, stream_wrapper);
    }
  }

  inline void multiply_inplace(PhantomCiphertext &ct1, const PhantomCiphertext &ct2,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::multiply_inplace(*context, ct1, ct2);
  }

  inline void multiply_plain(PhantomCiphertext &ct, PhantomPlaintext &plain, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::mod_switch_to_inplace(*context, plain, ct.params_id());
    dest = ct;
    ::multiply_plain_inplace(*context, dest, plain);
  }

  inline void multiply_plain_inplace(PhantomCiphertext &ct, PhantomPlaintext &plain,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::multiply_plain_inplace(*context, ct, plain);
  }

  // Addition
  inline void add_plain(const PhantomCiphertext &ct, PhantomPlaintext &plain, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    dest = ::add_plain(*context, ct, plain);
  }

  inline void add_plain_inplace(PhantomCiphertext &ct, PhantomPlaintext &plain,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::add_plain_inplace(*context, ct, plain);
  }

  inline void add(PhantomCiphertext &ct1, const PhantomCiphertext &ct2, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    dest = ::add(*context, ct1, ct2);
  }

  inline void add_inplace(PhantomCiphertext &ct1, const PhantomCiphertext &ct2,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::add_inplace(*context, ct1, ct2, stream_wrapper);
  }

  inline void add_many(vector<PhantomCiphertext> &cts, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    size_t size = cts.size();
    if (size < 2) throw invalid_argument("add_many requires at least 2 ciphertexts");

    add(cts[0], cts[1], dest, stream_wrapper);
    for (size_t i = 2; i < size; i++) {
      add_inplace(dest, cts[i], stream_wrapper);
    }
  }

  // Subtraction
  inline void sub_plain(PhantomCiphertext &ct, PhantomPlaintext &plain, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    sub_plain_inplace(dest, plain, stream_wrapper);
  }

  inline void sub_plain_inplace(PhantomCiphertext &ct, PhantomPlaintext &plain,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::sub_plain_inplace(*context, ct, plain);
  }

  inline void sub(PhantomCiphertext &ct1, const PhantomCiphertext &ct2, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (&ct2 == &dest) {
      sub_inplace(dest, ct1, stream_wrapper);
      negate_inplace(dest, stream_wrapper);
    } else {
      dest = ct1;
      sub_inplace(dest, ct2, stream_wrapper);
    }
  }

  inline void sub_inplace(PhantomCiphertext &ct1, const PhantomCiphertext &ct2,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::sub_inplace(*context, ct1, ct2);
  }

  // Rotation
  inline void rotate_vector(PhantomCiphertext &ct, int steps, PhantomGaloisKey &galois_keys, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    dest = ::rotate_vector(*context, ct, steps, galois_keys);
    cudaStreamSynchronize(ct.data_ptr().get_stream());  // 当前仍需要
  }

  inline void rotate_vector_inplace(PhantomCiphertext &ct, int steps, PhantomGaloisKey &galois_keys,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::rotate_vector_inplace(*context, ct, steps, galois_keys);
    cudaStreamSynchronize(ct.data_ptr().get_stream());  // 当前仍需要
  }

  // Negation
  inline void negate(PhantomCiphertext &ct, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    negate_inplace(dest, stream_wrapper);
  }

  inline void negate_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::negate_inplace(*context, ct);
  }

  // Galois
  inline void apply_galois(PhantomCiphertext &ct, uint32_t elt, PhantomGaloisKey &galois_keys, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    dest = ::apply_galois(*context, ct, elt, galois_keys);
  }

  inline void apply_galois_inplace(PhantomCiphertext &ct, int step, PhantomGaloisKey &galois_keys,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    auto elt = context->key_galois_tool_->get_elt_from_step(step);
    ::apply_galois_inplace(*context, ct, elt, galois_keys);
  }

  // Complex Conjugate
  inline void complex_conjugate(PhantomCiphertext &ct, const PhantomGaloisKey &galois_keys, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    complex_conjugate_inplace(dest, galois_keys, stream_wrapper);
  }

  inline void complex_conjugate_inplace(PhantomCiphertext &ct, const PhantomGaloisKey &galois_keys,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    ::complex_conjugate_inplace(*context, ct, galois_keys);
  }

  // Matrix Multiplication / NTT
  inline void transform_from_ntt(const PhantomCiphertext &ct, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    transform_from_ntt_inplace(dest, stream_wrapper);
  }

  inline void transform_from_ntt_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    auto rns_coeff_count = ct.poly_modulus_degree() * ct.coeff_modulus_size();

    const auto stream = ct.data_ptr().get_stream();

    for (size_t i = 0; i < ct.size(); i++) {
      uint64_t *ci = ct.data() + i * rns_coeff_count;
      nwt_2d_radix8_backward_inplace(ci, context->gpu_rns_tables(), ct.coeff_modulus_size(), 0, stream);
    }

    ct.set_ntt_form(false);
  }

  inline void transform_to_ntt(const PhantomCiphertext &ct, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    transform_to_ntt_inplace(dest, stream_wrapper);
  }

  inline void transform_to_ntt_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    auto rns_coeff_count = ct.poly_modulus_degree() * ct.coeff_modulus_size();
    const auto stream = ct.data_ptr().get_stream();

    for (size_t i = 0; i < ct.size(); i++) {
      uint64_t *ci = ct.data() + i * rns_coeff_count;
      nwt_2d_radix8_forward_inplace(ci, context->gpu_rns_tables(), ct.coeff_modulus_size(), 0, stream);
    }

    ct.set_ntt_form(true);
  }

  // 常量乘/加（会用到 Encoder）
  inline void multiply_const(const PhantomCiphertext &ct, double value, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    multiply_const_inplace(dest, value, stream_wrapper);
  }

  inline void multiply_const_inplace(PhantomCiphertext &ct, double value,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    PhantomPlaintext const_plain;

    vector<double> values(encoder->slot_count(), value);
    encoder->encode(*context, values, ct.scale(), const_plain, 1, stream_wrapper);
    mod_switch_to_inplace(const_plain, ct.params_id(), stream_wrapper);
    multiply_plain_inplace(ct, const_plain, stream_wrapper);
  }

  inline void add_const(PhantomCiphertext &ct, double value, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    add_const_inplace(dest, value, stream_wrapper);
  }

  inline void add_const_inplace(PhantomCiphertext &ct, double value,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    PhantomPlaintext const_plain;

    vector<double> values(encoder->slot_count(), value);
    encoder->encode(*context, values, ct.scale(), const_plain, 1, stream_wrapper);
    mod_switch_to_inplace(const_plain, ct.params_id(), stream_wrapper);
    add_plain_inplace(ct, const_plain, stream_wrapper);
  }

  inline void add_reduced_error(const PhantomCiphertext &ct1, const PhantomCiphertext &ct2, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (&ct2 == &dest) {
      add_inplace_reduced_error(dest, ct1, stream_wrapper);
    } else {
      dest = ct1;
      add_inplace_reduced_error(dest, ct2, stream_wrapper);
    }
  }

  void add_inplace_reduced_error(PhantomCiphertext &ct1, const PhantomCiphertext &ct2,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

  inline void sub_reduced_error(const PhantomCiphertext &ct1, const PhantomCiphertext &ct2, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct1;
    sub_inplace_reduced_error(dest, ct2, stream_wrapper);
  }

  void sub_inplace_reduced_error(PhantomCiphertext &ct1, const PhantomCiphertext &ct2,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

  inline void multiply_reduced_error(const PhantomCiphertext &ct1, const PhantomCiphertext &ct2, const PhantomRelinKey &relin_keys, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    if (&ct2 == &dest) {
      multiply_inplace_reduced_error(dest, ct1, relin_keys, stream_wrapper);
    } else {
      dest = ct1;
      multiply_inplace_reduced_error(dest, ct2, relin_keys, stream_wrapper);
    }
  }

  void multiply_inplace_reduced_error(PhantomCiphertext &ct1, const PhantomCiphertext &ct2, const PhantomRelinKey &relin_keys,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

  inline void double_inplace(PhantomCiphertext &ct,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) const {
    (void)stream_wrapper;
    ::add_inplace(*context, ct, ct);
  }

  template <typename T,
            typename = std::enable_if_t<std::is_same<std::remove_cv_t<T>, double>::value ||
                                        std::is_same<std::remove_cv_t<T>, std::complex<double>>::value>>
  inline void multiply_vector_reduced_error(PhantomCiphertext &ct, std::vector<T> &values, PhantomCiphertext &dest,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    dest = ct;
    multiply_vector_inplace_reduced_error(dest, values, stream_wrapper);
  }

  inline void multiply_vector_inplace_reduced_error(PhantomCiphertext &ct, vector<double> &values,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    PhantomPlaintext plain;

    values.resize(encoder->slot_count(), 0.0);
    encoder->encode(*context, values, ct.scale(), plain, 1, stream_wrapper);
    mod_switch_to_inplace(plain, ct.params_id(), stream_wrapper);
    multiply_plain_inplace(ct, plain, stream_wrapper);
  }

  inline void multiply_vector_inplace_reduced_error(PhantomCiphertext &ct, vector<complex<double>> &values,
      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    PhantomPlaintext plain;

    values.resize(encoder->slot_count(), 0.0 + 0.0i);

    // OBELISK scale-independent template encode (opt-in: OBELISK_ENCODE_TEMPLATE=1).
    // Bootstrap CoeffToSlot/SlotToCoeff re-encodes each fixed diagonal at many runtime
    // scales (ct.scale()); the IFFT part is scale-independent, so precompute it once per
    // diagonal (cached by content hash) and per-use do only scale-mult + decompose + NTT
    // (skips the IFFT AND the per-encode device->host max-coeff sync). Lossless
    // (bit-identical values, verified). DEFAULT ON (deployed single path, config D:
    // −7-8% layer latency for +~0.15 GiB cache; H200 23.96 / local 24.00 GiB peak).
    // Set OBELISK_ENCODE_TEMPLATE=0 on a strict-24 GiB card to reclaim the margin.
    static const bool obelisk_use_encode_template = [] {
      const char *e = std::getenv("OBELISK_ENCODE_TEMPLATE");
      return e == nullptr || std::string(e) != "0";
    }();
    if (obelisk_use_encode_template) {
      static std::unordered_map<uint64_t, PhantomCKKSEncodeTemplate> obelisk_tmpl_cache;
      const uint64_t key = obelisk_hash_complex_vec(values);
      auto it = obelisk_tmpl_cache.find(key);
      if (it == obelisk_tmpl_cache.end()) {
        PhantomCKKSEncodeTemplate templ;
        encoder->precompute_scale_independent_template(*context, values, templ, stream_wrapper.get_stream());
        it = obelisk_tmpl_cache.emplace(key, std::move(templ)).first;  // device buffer now owned by cache
      }
      encoder->encode_from_scale_independent_template(*context, it->second, ct.scale(), plain, 1,
                                                      stream_wrapper.get_stream());
    } else {
      encoder->encode(*context, values, ct.scale(), plain, 1, stream_wrapper);
    }
    mod_switch_to_inplace(plain, ct.params_id(), stream_wrapper);
    multiply_plain_inplace(ct, plain, stream_wrapper);
  }
};

class Decryptor {
 private:
  PhantomContext *context;
  PhantomSecretKey *decryptor;

 public:
  Decryptor() = default;
  Decryptor(PhantomContext *context, PhantomSecretKey *decryptor) {
    this->context = context;
    this->decryptor = decryptor;
  }

  inline void decrypt(PhantomCiphertext &ct, PhantomPlaintext &plain,
                      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    decryptor->decrypt(*context, ct, plain);
  }

  inline void create_galois_keys_from_steps(vector<int> &steps, PhantomGaloisKey &galois_keys,
                      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    galois_keys = decryptor->create_galois_keys_from_steps(*context, steps);
  }

  inline void create_galois_keys_from_elts(vector<uint32_t> &elts, PhantomGaloisKey &galois_keys,
                      const cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
    (void)stream_wrapper;
    galois_keys = decryptor->create_galois_keys_from_elts(*context, elts);
  }
};

class CKKSEvaluator {
 private:
  // Sign function coefficients
  vector<double> F4_COEFFS = {0, 315, 0, -420, 0, 378, 0, -180, 0, 35};
  int F4_SCALE = (1 << 7);
  vector<double> G4_COEFFS = {0, 5850, 0, -34974, 0, 97015, 0, -113492, 0, 46623};
  int G4_SCALE = (1 << 10);

  // Helper functions
  uint64_t get_modulus(PhantomCiphertext &x, int k);

  PhantomCiphertext init_guess(PhantomCiphertext x);
  PhantomCiphertext eval_line(PhantomCiphertext x, PhantomPlaintext m, PhantomPlaintext c);

  // Evaluation functions
  PhantomCiphertext newton_iter(PhantomCiphertext x, PhantomCiphertext res, int iter);
  pair<PhantomCiphertext, PhantomCiphertext> goldschmidt_iter(PhantomCiphertext v, PhantomCiphertext y, int d = 1);
  void eval_odd_deg9_poly(vector<double> &a, PhantomCiphertext &x, PhantomCiphertext &dest);

 public:
  // Memory managed outside of the evaluator
  PhantomContext *context;
  PhantomRelinKey *relin_keys;
  PhantomGaloisKey *galois_keys;
  std::vector<std::uint32_t> galois_elts;

  // Component classes
  Encoder encoder;
  Encryptor encryptor;
  Evaluator evaluator;
  Decryptor decryptor;

  size_t degree;
  double scale;
  size_t slot_count;

  CKKSEvaluator(PhantomContext *context, PhantomPublicKey *encryptor, PhantomSecretKey *decryptor,
                PhantomCKKSEncoder *encoder, PhantomRelinKey *relin_keys, PhantomGaloisKey *galois_keys,
                double scale, vector<uint32_t> galois_elts = {}) {
    this->context = context;
    this->relin_keys = relin_keys;
    this->galois_keys = galois_keys;
    this->galois_elts = galois_elts;

    this->scale = scale;
    this->slot_count = encoder->slot_count();
    this->degree = this->slot_count * 2;

    // Instantiate the component classes
    Encoder ckks_encoder(context, encoder);
    this->encoder = ckks_encoder;

    Encryptor ckks_encryptor(context, encryptor);
    this->encryptor = ckks_encryptor;

    Evaluator ckks_evaluator(context, encoder);
    this->evaluator = ckks_evaluator;

    Decryptor ckks_decryptor(context, decryptor);
    this->decryptor = ckks_decryptor;
  }

  // Helper functions
  vector<double> init_vec_with_value(double value);
  PhantomPlaintext init_plain_power_of_x(size_t exponent);

  void re_encrypt(PhantomCiphertext &ct);
  void print_decrypted_ct(PhantomCiphertext &ct, int num);
  void print_decoded_pt(PhantomPlaintext &pt, int num);

  // Evaluation functions
  PhantomCiphertext sgn_eval(PhantomCiphertext x, int d_g, int d_f, double sgn_factor = 0.5);
  PhantomCiphertext invert_sqrt(PhantomCiphertext x, int d_newt = 20, int d_gold = 1);
  PhantomCiphertext exp(PhantomCiphertext x);
  PhantomCiphertext inverse(PhantomCiphertext x, int iter = 4);

  // Metrics calcuation functions
  double calculate_MAE(vector<double> &y_true, PhantomCiphertext &ct, int N);
};

}  // namespace fhe_mp_cnn

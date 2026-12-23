// OBELISK addition (phantom-fhe-patch) — purely additive source (no vendored
// counterpart). Binary serialization of key-switching keys, so that the client
// generates every evaluation key once and the server loads them from disk
// without ever holding a secret key:
//
//   PhantomRelinKey::save / load    a key-switching key (relinearization,
//       rotation, or a sparse-secret encapsulation switch): dnum public keys,
//       each a size-2 ciphertext over the full QP basis stored as one buffer of
//       2 * size_QP * N uint64 (layout of generate_one_kswitch_key).
//   PhantomGaloisKey::save / load   the Galois elements of the context's
//       key_galois_tool_ (the elements the keys were generated for, in key
//       order), then one PhantomRelinKey per element. load rebuilds
//       key_galois_tool_ from the saved elements exactly as
//       create_galois_keys_from_elts does, so rotations map to the same keys.
//
// The words are copied verbatim: a loaded key is bit-identical to the saved one.

#include "secretkey.h"
#include "common.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace phantom;
using namespace phantom::util;

namespace {

constexpr char kRelinMagic[8]  = {'O', 'B', 'E', 'L', 'K', 'S', 'K', '1'};
constexpr char kGaloisMagic[8] = {'O', 'B', 'E', 'L', 'G', 'A', 'L', '1'};

void put(std::ostream &os, const void *p, size_t n) {
    os.write(reinterpret_cast<const char *>(p), static_cast<std::streamsize>(n));
    if (!os) throw std::runtime_error("key serialization: write failed");
}

void get(std::istream &is, void *p, size_t n) {
    is.read(reinterpret_cast<char *>(p), static_cast<std::streamsize>(n));
    if (!is) throw std::runtime_error("key serialization: read failed (truncated file?)");
}

// Pinned staging buffer, reused across the digits of one key.
struct PinnedBuffer {
    uint64_t *p = nullptr;
    size_t n = 0;
    void reserve(size_t words) {
        if (words <= n) return;
        if (p) cudaFreeHost(p);
        if (cudaMallocHost(reinterpret_cast<void **>(&p), words * sizeof(uint64_t)) != cudaSuccess)
            throw std::runtime_error("key serialization: cudaMallocHost failed");
        n = words;
    }
    ~PinnedBuffer() { if (p) cudaFreeHost(p); }
};

}  // namespace

void PhantomRelinKey::save(std::ostream &stream) const {
    // (gen_flag_ is not checked: the per-element keys inside a PhantomGaloisKey
    // are built without it.)
    if (public_keys_.empty())
        throw std::invalid_argument("PhantomRelinKey::save: key has not been generated");
    if (a_compressed_)
        throw std::invalid_argument("PhantomRelinKey::save: key is seed-compressed; regenerate it first");
    const auto &s = global_variables::default_stream->get_stream();
    put(stream, kRelinMagic, sizeof(kRelinMagic));
    const uint64_t dnum = public_keys_.size();
    put(stream, &dnum, sizeof(dnum));
    PinnedBuffer host;
    cudaDeviceSynchronize();   // keygen kernels run on a non-blocking stream
    for (const auto &pk : public_keys_) {
        const uint64_t words = pk.get_n();
        host.reserve(words);
        cudaMemcpyAsync(host.p, pk.get(), words * sizeof(uint64_t), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        put(stream, &words, sizeof(words));
        put(stream, host.p, words * sizeof(uint64_t));
    }
}

void PhantomRelinKey::load(const PhantomContext &context, std::istream &stream) {
    const auto &s = global_variables::default_stream->get_stream();
    char magic[8];
    get(stream, magic, sizeof(magic));
    if (std::memcmp(magic, kRelinMagic, sizeof(magic)) != 0)
        throw std::runtime_error("PhantomRelinKey::load: not a key-switching key file");

    const auto &parms = context.get_context_data(0).parms();
    const size_t N = parms.poly_modulus_degree();
    const size_t size_QP = parms.coeff_modulus().size();
    const size_t size_P = parms.special_modulus_size();
    const size_t size_Q = size_QP - size_P;
    const size_t expect_dnum = (size_Q + size_P - 1) / size_P;   // ceil, as in generate_one_kswitch_key
    const size_t expect_words = 2 * size_QP * N;

    uint64_t dnum = 0;
    get(stream, &dnum, sizeof(dnum));
    if (dnum != expect_dnum)
        throw std::runtime_error("PhantomRelinKey::load: key has " + std::to_string(dnum) +
                                 " digits, the context expects " + std::to_string(expect_dnum));

    public_keys_.clear();
    public_keys_.resize(dnum);
    PinnedBuffer host;
    for (size_t twr = 0; twr < dnum; ++twr) {
        uint64_t words = 0;
        get(stream, &words, sizeof(words));
        if (words != expect_words)
            throw std::runtime_error("PhantomRelinKey::load: digit size does not match the context");
        host.reserve(words);
        get(stream, host.p, words * sizeof(uint64_t));
        public_keys_[twr] = make_cuda_auto_ptr<uint64_t>(words, s);
        cudaMemcpyAsync(public_keys_[twr].get(), host.p, words * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);   // the staging buffer is reused for the next digit
    }
    std::vector<uint64_t *> ptrs(dnum);
    for (size_t twr = 0; twr < dnum; ++twr) ptrs[twr] = public_keys_[twr].get();
    public_keys_ptr_ = make_cuda_auto_ptr<uint64_t *>(dnum, s);
    cudaMemcpyAsync(public_keys_ptr_.get(), ptrs.data(), sizeof(uint64_t *) * dnum, cudaMemcpyHostToDevice, s);
    cudaStreamSynchronize(s);
    a_seeds_.clear();
    a_compressed_ = false;
    gen_flag_ = true;
}

void PhantomGaloisKey::save(const PhantomContext &context, std::ostream &stream) const {
    if (!gen_flag_)
        throw std::invalid_argument("PhantomGaloisKey::save: keys have not been generated");
    const auto &elts = context.key_galois_tool_->galois_elts();
    if (elts.size() != relin_keys_.size())
        throw std::invalid_argument("PhantomGaloisKey::save: the context's Galois elements (" +
                                    std::to_string(elts.size()) + ") are not the ones these " +
                                    std::to_string(relin_keys_.size()) + " keys were made for");
    put(stream, kGaloisMagic, sizeof(kGaloisMagic));
    const uint64_t n = elts.size();
    put(stream, &n, sizeof(n));
    put(stream, elts.data(), n * sizeof(uint32_t));
    for (const auto &rk : relin_keys_) rk.save(stream);
}

void PhantomGaloisKey::load(PhantomContext &context, std::istream &stream) {
    const auto &s = global_variables::default_stream->get_stream();
    char magic[8];
    get(stream, magic, sizeof(magic));
    if (std::memcmp(magic, kGaloisMagic, sizeof(magic)) != 0)
        throw std::runtime_error("PhantomGaloisKey::load: not a Galois key file");
    uint64_t n = 0;
    get(stream, &n, sizeof(n));
    if (n == 0 || n > (uint64_t(1) << 20))
        throw std::runtime_error("PhantomGaloisKey::load: implausible key count");
    std::vector<uint32_t> elts(n);
    get(stream, elts.data(), n * sizeof(uint32_t));

    // Same rebuild as create_galois_keys_from_elts.
    const int log_n = arith::get_power_of_two(context.poly_degree_);
    const bool is_bfv = (context.first_context_data().parms().scheme() == scheme_type::bfv);
    context.key_galois_tool_.reset();
    context.key_galois_tool_ = std::make_unique<PhantomGaloisTool>(elts, log_n, s, is_bfv);

    relin_keys_.clear();
    relin_keys_.resize(n);
    for (auto &rk : relin_keys_) rk.load(context, stream);
    gen_flag_ = true;
}

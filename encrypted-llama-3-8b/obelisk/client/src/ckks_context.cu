#include "ckks_context.cuh"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace obelisk {

void CkksContext::save_secret_key(const std::string& path) const {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream f(path, std::ios::trunc);
    if (!f) {
        throw std::runtime_error("CkksContext::save_secret_key: cannot open " + path);
    }
    secret_key_->save_secret_key(*context_, f);
    if (!f) {
        throw std::runtime_error("CkksContext::save_secret_key: write failed for " + path);
    }
}

void CkksContext::load_secret_key(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("CkksContext::load_secret_key: cannot open " + path
                                 + " (run --bert-keygen first?)");
    }
    // Overwrite the randomly-generated sk's coefficient buffer with the saved
    // one (phantom validates the line count matches coeff_mod_size * N).
    if (!secret_key_) secret_key_ = std::make_unique<PhantomSecretKey>(*context_);
    secret_key_->load_secret_key(*context_, f);
    secret_key_path_ = path;   // remember the host copy for reload after eviction

    // The public key was derived from the now-discarded random sk in the
    // constructor — regenerate it from the loaded sk. Relin/galois caches are
    // lazy and not yet populated at load time, but reset them defensively in
    // case load is ever called after a key was materialized.
    public_key_ = std::make_unique<PhantomPublicKey>(secret_key_->gen_publickey(*context_));
    relin_key_.reset();
    galois_key_.reset();
    galois_steps_.clear();
    injected_galois_key_ = nullptr;
}

void CkksContext::free_secret_key() const {
    if (!secret_key_) return;                 // already evicted
    if (secret_key_path_.empty()) return;     // random in-memory sk — no reload source, keep it
    secret_key_.reset();                      // release ~sk-sized VRAM; host file remains the copy
}

void CkksContext::reload_secret_key() const {
    if (secret_key_) return;                  // already resident
    if (secret_key_path_.empty()) {
        throw std::runtime_error("CkksContext::reload_secret_key: no persisted secret key to reload");
    }
    std::ifstream f(secret_key_path_);
    if (!f) {
        throw std::runtime_error("CkksContext::reload_secret_key: cannot open " + secret_key_path_);
    }
    // Fresh (random) buffer, then overwrite with the persisted coefficients.
    // relin/galois/public caches are intentionally left intact — they were
    // derived while sk was resident and stay valid; decrypt needs only sk.
    secret_key_ = std::make_unique<PhantomSecretKey>(*context_);
    secret_key_->load_secret_key(*context_, f);
}

PhantomSecretKey& CkksContext::secret_key() const {
    if (!secret_key_) reload_secret_key();    // auto-restore if evicted (safety net)
    return *secret_key_;
}

CkksContext::CkksContext(CkksParams params) : params_(std::move(params)) {
    if (params_.poly_modulus_degree == 0) {
        throw std::invalid_argument("CkksParams.poly_modulus_degree must be non-zero");
    }
    if (params_.coeff_modulus_bits.empty()) {
        throw std::invalid_argument("CkksParams.coeff_modulus_bits must be non-empty");
    }
    // Every context, whatever built its chain, passes the security bound.
    enforce_security_bound(params_);

    phantom::EncryptionParameters parms(phantom::scheme_type::ckks);
    parms.set_poly_modulus_degree(params_.poly_modulus_degree);
    parms.set_coeff_modulus(
        phantom::arith::CoeffModulus::Create(
            params_.poly_modulus_degree, params_.coeff_modulus_bits));

    // Optional BTS-only settings — apply when the caller asked for them.
    if (params_.sparse_slots != 0) {
        parms.set_sparse_slots(params_.sparse_slots);
    }
    if (params_.secret_key_hamming_weight != 0) {
        parms.set_secret_key_hamming_weight(params_.secret_key_hamming_weight);
    }
    if (params_.special_modulus_size != 0) {
        parms.set_special_modulus_size(params_.special_modulus_size);
    }

    context_     = std::make_unique<PhantomContext>(parms);
    encoder_     = std::make_unique<PhantomCKKSEncoder>(*context_);
    secret_key_  = std::make_unique<PhantomSecretKey>(*context_);
    public_key_  = std::make_unique<PhantomPublicKey>(secret_key_->gen_publickey(*context_));
}

std::size_t CkksContext::slot_count() const {
    return encoder_->slot_count();
}

PhantomRelinKey& CkksContext::relin_key() const {
    if (!relin_key_) {
        relin_key_ = std::make_unique<PhantomRelinKey>(secret_key_->gen_relinkey(*context_));
    }
    return *relin_key_;
}

PhantomGaloisKey& CkksContext::galois_key(const std::vector<int>& steps) const {
    if (injected_galois_key_) {
        // Caller-owned key (typically Bts's full default-elt set). We bypass
        // `create_galois_keys_from_steps` because that call resets phantom's
        // shared `key_galois_tool_` to ONLY the requested elts, which would
        // invalidate the injected key's elt → key-index mapping. Trust the
        // caller that `steps` is a subset of what the injected key covers
        // (Bts's default elts include all ±2^k rotations).
        return *injected_galois_key_;
    }
    if (!galois_key_) {
        galois_key_ = std::make_unique<PhantomGaloisKey>(
            secret_key_->create_galois_keys_from_steps(*context_, steps));
        galois_steps_ = steps;
    } else if (galois_steps_ != steps) {
        throw std::runtime_error(
            "CkksContext::galois_key: cached galois key was generated for a different "
            "set of rotation steps; re-keying is not supported. Compose all needed "
            "rotation steps before the first call.");
    }
    return *galois_key_;
}

}  // namespace obelisk

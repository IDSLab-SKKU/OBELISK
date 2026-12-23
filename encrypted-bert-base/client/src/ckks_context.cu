#include "ckks_context.cuh"

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace obelisk {

namespace {

const char* role_name(CkksContext::Role r) {
    return r == CkksContext::Role::server ? "server" : "client";
}

std::string key_file(const std::string& dir, const char* name) {
    return dir + "/" + name;
}

void write_key_file(const std::string& path, const std::function<void(std::ostream&)>& body) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("save_eval_keys: cannot open " + path);
    body(f);
    f.flush();
    if (!f) throw std::runtime_error("save_eval_keys: write failed for " + path);
}

std::ifstream open_key_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("load_eval_keys: cannot open " + path +
                                     " (run the client key generation first: --bert-keygen)");
    return f;
}

}  // namespace

void CkksContext::missing_key(const char* what) const {
    std::cerr << "[obelisk] FATAL: " << what << " requested in a " << role_name(role_)
              << "-role process that does not hold it.\n"
              << "          The server holds only the evaluation keys the client wrote; the\n"
              << "          secret key stays with the client, so decryption, encryption and\n"
              << "          key generation belong to a client step. Aborting.\n";
    std::abort();
}

void CkksContext::save_secret_key(const std::string& path) const {
    if (!secret_key_) missing_key("the secret key");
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
    if (role_ == Role::server) missing_key("loading the secret key");
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("CkksContext::load_secret_key: cannot open " + path
                                 + " (run --bert-keygen first?)");
    }
    // Overwrite the randomly-generated sk's coefficient buffer with the saved
    // one (phantom validates the line count matches coeff_mod_size * N).
    secret_key_->load_secret_key(*context_, f);

    // The public key was derived from the now-discarded random sk in the
    // constructor — regenerate it from the loaded sk, and drop any evaluation
    // key derived from the old one.
    public_key_ = std::make_unique<PhantomPublicKey>(secret_key_->gen_publickey(*context_));
    relin_key_.reset();
    galois_key_.reset();
    galois_steps_.clear();
    injected_galois_key_ = nullptr;
}

PhantomSecretKey& CkksContext::secret_key() const {
    if (!secret_key_) missing_key("the secret key");
    return *secret_key_;
}

PhantomPublicKey& CkksContext::public_key() const {
    if (!public_key_) missing_key("the public key");
    return *public_key_;
}

CkksContext::CkksContext(CkksParams params, Role role)
    : params_(std::move(params)), role_(role) {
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

    context_ = std::make_unique<PhantomContext>(parms);
    encoder_ = std::make_unique<PhantomCKKSEncoder>(*context_);
    if (role_ == Role::client) {
        secret_key_ = std::make_unique<PhantomSecretKey>(*context_);
        public_key_ = std::make_unique<PhantomPublicKey>(secret_key_->gen_publickey(*context_));
    }
}

std::size_t CkksContext::slot_count() const {
    return encoder_->slot_count();
}

PhantomRelinKey& CkksContext::relin_key() const {
    if (!relin_key_) {
        if (role_ == Role::server) missing_key("a relinearization key that was not loaded");
        relin_key_ = std::make_unique<PhantomRelinKey>(secret_key().gen_relinkey(*context_));
    }
    return *relin_key_;
}

PhantomGaloisKey& CkksContext::galois_key(const std::vector<int>& steps) const {
    if (injected_galois_key_) {
        // Caller-owned key (typically Bts's set). We bypass
        // `create_galois_keys_from_steps` because that call resets phantom's
        // shared `key_galois_tool_` to ONLY the requested elts, which would
        // invalidate the injected key's elt → key-index mapping. Trust the
        // caller that `steps` is covered (Bts's elts include the ±2^k
        // rotations; others are composed by NAF decomposition).
        return *injected_galois_key_;
    }
    if (loaded_galois_key_) return *loaded_galois_key_;
    if (!galois_key_) {
        if (role_ == Role::server) missing_key("a Galois key that was not loaded");
        galois_key_ = std::make_unique<PhantomGaloisKey>(
            secret_key().create_galois_keys_from_steps(*context_, steps));
        galois_steps_ = steps;
    } else if (galois_steps_ != steps) {
        throw std::runtime_error(
            "CkksContext::galois_key: cached galois key was generated for a different "
            "set of rotation steps; re-keying is not supported. Compose all needed "
            "rotation steps before the first call.");
    }
    return *galois_key_;
}

void CkksContext::save_eval_keys(const std::string& dir,
                                 const PhantomGaloisKey* galois,
                                 const PhantomRelinKey*  sse_to_sparse,
                                 const PhantomRelinKey*  sse_to_dense) const {
    if (role_ != Role::client) missing_key("evaluation-key generation");
    std::filesystem::create_directories(dir);
    std::ostringstream manifest;
    const bool sse = sse_to_sparse != nullptr && sse_to_dense != nullptr;
    manifest << "sse " << (sse ? 1 : 0) << "\n";
    auto record = [&](const char* name) {
        manifest << name << " " << std::filesystem::file_size(key_file(dir, name)) << "\n";
    };
    write_key_file(key_file(dir, "relin.key"), [&](std::ostream& os) { relin_key().save(os); });
    record("relin.key");
    if (galois) {
        write_key_file(key_file(dir, "galois.key"),
                       [&](std::ostream& os) { galois->save(*context_, os); });
        record("galois.key");
    }
    if (sse) {
        write_key_file(key_file(dir, "sse_to_sparse.key"),
                       [&](std::ostream& os) { sse_to_sparse->save(os); });
        record("sse_to_sparse.key");
        write_key_file(key_file(dir, "sse_to_dense.key"),
                       [&](std::ostream& os) { sse_to_dense->save(os); });
        record("sse_to_dense.key");
    }
    std::ofstream m(key_file(dir, "manifest.txt"), std::ios::trunc);
    m << manifest.str();
    if (!m) throw std::runtime_error("save_eval_keys: cannot write " + key_file(dir, "manifest.txt"));
}

std::size_t CkksContext::load_eval_keys(const std::string& dir, unsigned parts) {
    std::size_t bytes = 0;
    int manifest_sse = -1;
    {
        std::ifstream m(key_file(dir, "manifest.txt"));
        if (!m) throw std::runtime_error("load_eval_keys: no manifest in " + dir +
                                         " (run the client key generation first: --bert-keygen)");
        std::string name;
        long long v = 0;
        while (m >> name >> v)
            if (name == "sse") manifest_sse = static_cast<int>(v);
        if (manifest_sse < 0) throw std::runtime_error("load_eval_keys: malformed manifest in " + dir);
    }
    if (parts & kRelin) {
        auto f = open_key_file(key_file(dir, "relin.key"));
        auto k = std::make_unique<PhantomRelinKey>();
        k->load(*context_, f);
        relin_key_ = std::move(k);
        bytes += std::filesystem::file_size(key_file(dir, "relin.key"));
    }
    if (parts & kGalois) {
        auto f = open_key_file(key_file(dir, "galois.key"));
        auto k = std::make_unique<PhantomGaloisKey>();
        k->load(*context_, f);   // also rebuilds context().key_galois_tool_
        loaded_galois_key_ = std::move(k);
        galois_key_.reset();
        galois_steps_.clear();
        bytes += std::filesystem::file_size(key_file(dir, "galois.key"));
    }
    if (parts & kSse) {
        const bool want = sse_enabled();
        if ((manifest_sse == 1) != want) {
            throw std::runtime_error(
                std::string("load_eval_keys: the keys in ") + dir + " were made " +
                (manifest_sse == 1 ? "with" : "without") + " sparse-secret encapsulation, but "
                "OBELISK_SSE is " + (want ? "on" : "off") + "; regenerate them with the same setting");
        }
        if (want) {
            for (const char* name : {"sse_to_sparse.key", "sse_to_dense.key"}) {
                auto f = open_key_file(key_file(dir, name));
                auto k = std::make_unique<PhantomRelinKey>();
                k->load(*context_, f);
                (std::string(name) == "sse_to_sparse.key" ? sse_to_sparse_key_ : sse_to_dense_key_) =
                    std::move(k);
                bytes += std::filesystem::file_size(key_file(dir, name));
            }
        }
    }
    return bytes;
}

}  // namespace obelisk

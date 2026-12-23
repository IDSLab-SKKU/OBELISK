#pragma once

// CkksContext — owns the Phantom CKKS context and encoder built from a
// `CkksParams`, plus the keys of ONE side of the protocol:
//
//   Role::client  holds the secret key (fresh, or loaded with load_secret_key)
//                 and the public key. Encrypts, decrypts and generates
//                 evaluation keys. Relinearization and Galois keys are derived
//                 lazily on first use, which is what the single-process unit
//                 tests and harness checks under server/test/ rely on.
//   Role::server  never holds a secret key: none is generated or loaded, and
//                 secret_key() aborts. Every evaluation key comes from the files
//                 the client wrote (load_eval_keys); asking for a key that was
//                 not loaded aborts instead of deriving it.
//
// The cascade (run.sh) runs every encrypted layer in a server-role process; key
// generation, input encryption and every decryption are separate client-role
// processes.
//
// Caches are `mutable` so that a `const CkksContext&` can still trigger lazy
// generation in the client role — matches the pragmatic const policy on the
// other accessors (see comment block below).

#include "ckks_params.cuh"
#include "phantom.h"

#include <memory>
#include <string>
#include <vector>

namespace obelisk {

class CkksContext {
public:
    enum class Role { client, server };

    explicit CkksContext(CkksParams params, Role role = Role::client);

    Role role()      const { return role_; }
    bool is_server() const { return role_ == Role::server; }

    // Accessors. CkksContext owns lifecycle; we don't propagate const through
    // these refs because Phantom's own methods (decrypt, encoder.encode, ...)
    // are non-const even when they conceptually shouldn't mutate the key/encoder.
    // Trying to enforce const-correctness here would force every test to drop
    // const at the call site. Pragmatic choice: const CkksContext is fine,
    // but the inner phantom objects are exposed as mutable.
    const CkksParams&    params()      const { return params_; }
    PhantomContext&      context()     const { return *context_; }
    PhantomCKKSEncoder&  encoder()     const { return *encoder_; }
    // Client role only. In a server-role process (or any process without a
    // secret key) these print what was asked for and abort: nothing is ever
    // reloaded or derived behind the caller's back.
    PhantomSecretKey&    secret_key()  const;
    PhantomPublicKey&    public_key()  const;

    // --- Secret-key persistence (client role) ---------------------------------
    // Separate process invocations each construct their own CkksContext. The
    // client keeps one secret key for the whole cascade: --bert-keygen saves it
    // once, and every later client step (input encryption, decryption) loads it.
    // Phantom has no seeded keygen (it uses std::random_device), so
    // serialization is the only way to share it across processes.
    //
    // save_secret_key: dump this context's sk to `path` (overwrites).
    // load_secret_key: overwrite this context's random sk with the one at `path`
    //   and regenerate the public key from it. Call right after construction.
    //   Aborts in the server role.
    void save_secret_key(const std::string& path) const;
    void load_secret_key(const std::string& path);

    // --- Evaluation keys ----------------------------------------------------
    // relin_key(): the loaded key, else (client role) generated on first call.
    PhantomRelinKey&  relin_key()  const;

    // First call generates the key set for `steps` and caches it (client role).
    // A later call with a step set equal to the first one returns the cached
    // key. Calling with a different step set throws — re-keying is not
    // supported. Plan all rotation amounts the pipeline will use, request once.
    //
    // If Galois keys were loaded (load_eval_keys) or injected
    // (set_galois_key_ref), that key is returned regardless of `steps` — it
    // covers every rotation the pipeline requests (rotations without a direct
    // key are composed by phantom's NAF decomposition).
    PhantomGaloisKey& galois_key(const std::vector<int>& steps) const;

    // Inject an externally-owned PhantomGaloisKey for the rest of this
    // CkksContext's lifetime. Non-owning — the referenced key must outlive
    // every `galois_key()` call. Intended for Bts→pipeline key sharing.
    void set_galois_key_ref(PhantomGaloisKey& key) const { injected_galois_key_ = &key; }

    // --- Evaluation keys on disk (client writes, server reads) ---------------
    // Directory layout (all binary, see thirdparty/phantom-fhe/src/secretkey_io.cu):
    //   relin.key          relinearization key
    //   galois.key         the Galois elements and their rotation keys: the
    //                      bootstrap set, which also serves every rotation of
    //                      the encoder layer
    //   sse_to_sparse.key  sparse-secret encapsulation, main -> sparse secret,
    //                      rows q0 and P only (SSE=1)
    //   sse_to_dense.key   sparse-secret encapsulation, sparse -> main secret (SSE=1)
    //   manifest.txt       "sse 0|1" and the byte size of each file
    // save_eval_keys (client role) writes relin from this context plus the
    // given keys; null pointers are skipped.
    void save_eval_keys(const std::string& dir,
                        const PhantomGaloisKey* galois,
                        const PhantomRelinKey*  sse_to_sparse,
                        const PhantomRelinKey*  sse_to_dense) const;

    // load_eval_keys installs the selected parts (bit mask of EvalKeyPart) and
    // returns the bytes read. Throws if a selected file is missing or does not
    // match this context. kSse loads the two switching keys only when the
    // manifest says sse 1; the manifest must agree with OBELISK_SSE.
    enum EvalKeyPart : unsigned { kRelin = 1u, kGalois = 2u, kSse = 4u };
    std::size_t load_eval_keys(const std::string& dir, unsigned parts);

    // Loaded keys (null if not loaded).
    PhantomGaloisKey*      loaded_galois_key() const { return loaded_galois_key_.get(); }
    const PhantomRelinKey* sse_to_sparse_key() const { return sse_to_sparse_key_.get(); }
    const PhantomRelinKey* sse_to_dense_key()  const { return sse_to_dense_key_.get(); }

    std::size_t slot_count() const;

private:
    [[noreturn]] void missing_key(const char* what) const;

    CkksParams                                params_;
    Role                                      role_;
    std::unique_ptr<PhantomContext>           context_;
    std::unique_ptr<PhantomCKKSEncoder>       encoder_;
    std::unique_ptr<PhantomSecretKey>         secret_key_;   // client role only
    std::unique_ptr<PhantomPublicKey>         public_key_;   // client role only

    // Lazy-filled (client) or loaded (server). `mutable` so const-method
    // accessors above can fill them on first call.
    mutable std::unique_ptr<PhantomRelinKey>  relin_key_;
    mutable std::unique_ptr<PhantomGaloisKey> galois_key_;
    mutable std::vector<int>                  galois_steps_;
    mutable PhantomGaloisKey*                 injected_galois_key_ = nullptr;
    std::unique_ptr<PhantomGaloisKey>         loaded_galois_key_;
    std::unique_ptr<PhantomRelinKey>          sse_to_sparse_key_;
    std::unique_ptr<PhantomRelinKey>          sse_to_dense_key_;
};

}  // namespace obelisk

#pragma once

// CkksContext — owns the Phantom CKKS context, encoder, secret/public keys,
// and (lazily) relinearization + Galois keys built from a `CkksParams`.
// Blocks/pipelines never construct this themselves; callers (tests, models)
// build one and pass it down.
//
// Lazy keys: relin/galois are not needed by every consumer (e.g., residual_add
// doesn't multiply, doesn't rotate). The first call to `relin_key()` /
// `galois_key(steps)` generates and caches; subsequent calls return the cached
// reference. Caches are `mutable` so that a `const CkksContext&` can still
// trigger lazy generation — matches the pragmatic const policy on the other
// accessors (see comment block below).

#include "ckks_params.cuh"
#include "phantom.h"

#include <memory>
#include <string>
#include <vector>

namespace obelisk {

class CkksContext {
public:
    explicit CkksContext(CkksParams params);

    // Accessors. CkksContext owns lifecycle; we don't propagate const through
    // these refs because Phantom's own methods (decrypt, encoder.encode, ...)
    // are non-const even when they conceptually shouldn't mutate the key/encoder.
    // Trying to enforce const-correctness here would force every test to drop
    // const at the call site. Pragmatic choice: const CkksContext is fine,
    // but the inner phantom objects are exposed as mutable.
    const CkksParams&    params()      const { return params_; }
    PhantomContext&      context()     const { return *context_; }
    PhantomCKKSEncoder&  encoder()     const { return *encoder_; }
    // secret_key() lazily reloads from host storage if it has been evicted from
    // VRAM (see free_secret_key). Defined out-of-line for that reason.
    PhantomSecretKey&    secret_key()  const;
    PhantomPublicKey&    public_key()  const { return *public_key_; }

    // --- Secret-key persistence (cross-process HE cascade) -------------------
    // Separate process invocations each construct their own CkksContext, which
    // generates a FRESH random secret key. To operate on / decrypt a ciphertext
    // saved by another process, the secret key MUST be identical across runs.
    //
    // Approach: SERIALIZE the secret key once, then load it in every later
    // process. The public/relin/galois keys are NOT serialized — they are
    // re-derived from the loaded sk in each process (fresh keygen noise is
    // harmless; only the sk must match for ct correctness). Phantom has no
    // seeded/deterministic keygen (it uses std::random_device), so serialization
    // is the only viable mechanism.
    //
    // save_secret_key: dump THIS context's sk to `path` (overwrites). Call once
    //   in a dedicated keygen step.
    // load_secret_key: overwrite THIS context's randomly-generated sk with the
    //   one at `path`, then REGENERATE the public key from it. Must be called
    //   immediately after construction, before any encrypt/decrypt/keygen so the
    //   stale random sk is never used. Throws if the file is missing/malformed.
    void save_secret_key(const std::string& path) const;
    void load_secret_key(const std::string& path);

    // --- Secret-key VRAM eviction (deployment fidelity) ----------------------
    // The secret key is a CLIENT secret: a real inference server never holds it.
    // It is only needed by client-side ops — key derivation, input encryption,
    // and output decryption — never by the encrypted layer compute that drives
    // the memory peak. These let a caller evict sk from device memory after
    // key setup and pull it back from host storage only for the moment of a
    // decrypt/encrypt, then drop it again.
    //
    // free_secret_key:   release sk from VRAM. No-op if already evicted, or if
    //   there is no persisted copy to reload from (a random in-memory sk that
    //   was never load_secret_key'd is kept, since it could not be restored).
    // reload_secret_key: reconstruct sk in VRAM from the file it was loaded
    //   from (host DDR-backed). No-op if already resident. The relin/galois/
    //   public caches are left intact — they were derived earlier and decrypt
    //   needs only sk. Throws if there is no persisted copy.
    void free_secret_key()   const;
    void reload_secret_key() const;
    bool secret_key_resident() const { return secret_key_ != nullptr; }

    // RAII scope: make sk resident for a client-side op, then evict it again if
    // (and only if) this scope is what loaded it. Nesting-safe — an inner scope
    // whose sk is already resident leaves it for the outer scope to drop.
    struct SecretKeyScope {
        const CkksContext& ctx;
        const bool         loaded_here;
        explicit SecretKeyScope(const CkksContext& c)
            : ctx(c), loaded_here(!c.secret_key_resident()) {
            if (loaded_here) c.reload_secret_key();
        }
        ~SecretKeyScope() { if (loaded_here) ctx.free_secret_key(); }
        SecretKeyScope(const SecretKeyScope&)            = delete;
        SecretKeyScope& operator=(const SecretKeyScope&) = delete;
    };

    // --- Lazy keys -----------------------------------------------------------
    // First call generates and caches. Subsequent calls return cached.
    PhantomRelinKey&  relin_key()  const;

    // First call generates the key set for `steps` and caches it. A later call
    // with a step set equal to the first one returns the cached key. Calling
    // with a different step set throws — re-keying is not supported. Plan all
    // rotation amounts the pipeline will use, request once.
    //
    // Special case: if `set_galois_key_ref` has been called, the injected ref
    // is returned regardless of `steps` — caller is responsible for ensuring
    // the injected key covers all rotations the pipeline will request. This
    // path exists so Bts (which materializes keys for the full default-elt set
    // via `create_galois_keys(context)`) can be reused by the pipeline without
    // a second `create_galois_keys_from_steps` call resetting phantom's shared
    // `key_galois_tool_` and invalidating Bts's already-built keys.
    PhantomGaloisKey& galois_key(const std::vector<int>& steps) const;

    // Inject an externally-owned PhantomGaloisKey for the rest of this
    // CkksContext's lifetime. Non-owning — the referenced key must outlive
    // every `galois_key()` call. Intended for Bts→pipeline key sharing.
    void set_galois_key_ref(PhantomGaloisKey& key) const { injected_galois_key_ = &key; }

    std::size_t slot_count() const;

private:
    CkksParams                                params_;
    std::unique_ptr<PhantomContext>           context_;
    std::unique_ptr<PhantomCKKSEncoder>       encoder_;
    // mutable: free/reload_secret_key are const (called from const accessors and
    // const-ref decrypt paths) but rebuild this device handle. secret_key_path_
    // records the host file to reload from after an eviction.
    mutable std::unique_ptr<PhantomSecretKey> secret_key_;
    std::string                               secret_key_path_;
    std::unique_ptr<PhantomPublicKey>         public_key_;

    // Lazy-filled caches. `mutable` so const-method accessors above can fill
    // them on first call.
    mutable std::unique_ptr<PhantomRelinKey>  relin_key_;
    mutable std::unique_ptr<PhantomGaloisKey> galois_key_;
    mutable std::vector<int>                  galois_steps_;
    mutable PhantomGaloisKey*                 injected_galois_key_ = nullptr;
};

}  // namespace obelisk

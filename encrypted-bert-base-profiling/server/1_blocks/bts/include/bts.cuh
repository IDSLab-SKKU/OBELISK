#pragma once

// obelisk::Bts — OBELISK-facing API for CKKS bootstrap.
//
// Wraps the heavyweight Bootstrapper from thirdparty/fhe-mp-cnn behind an
// obelisk:: surface so blocks/pipeline/tests/main don't have to deal with
// vendored types or `using namespace fhe_mp_cnn/phantom/...` pollution.
//
// Lives in obelisk/blocks/bts/ as a leaf block, but its setup is intimately tied
// to keys and context: it prepares the minimax polynomial and the
// linear-transform coefficients, and binds the evaluation keys. Keys come from
// the context: in the server role, the files the client wrote
// (CkksContext::load_eval_keys); in the client role (single-process unit tests
// and harness checks), generate_keys() derives them from the context's secret
// key. The actual `apply()` call is fast — construct once per process and call
// apply() many times.
//
// pImpl pattern keeps the heavy fhe-mp-cnn headers (which `using namespace`
// at file scope into the including translation unit) confined to bts.cu.
// Consumers of this header see only forward-declared `Impl`.

#include "ckks_context.cuh"
#include "phantom.h"

#include <memory>

namespace obelisk {

// Tuning parameters for Bootstrapper. Pair with a CkksParams whose chain
// supports the resulting depth (e.g. CkksParams::default_preset()).
struct BtsParams {
    long loge          = 0;
    long logn          = 0;
    long logNh         = 0;     // typically logN - 1
    long total_level   = 0;     // remaining_level + boot_level (must match CkksParams chain)
    long boundary_K    = 0;
    long sin_cos_deg   = 0;
    long scale_factor  = 0;
    long inverse_deg   = 0;

    // OBELISK's default Bootstrapper tuning. Must be paired with
    // CkksParams::default_preset() — the two presets assume each other's
    // logn / total_level / scale.
    static BtsParams default_preset();
};

// Every key the bootstrap needs beyond relinearization. The Galois set also
// serves every rotation of the encoder layer (the pipeline reuses it through
// CkksContext::set_galois_key_ref).
struct BtsKeys {
    PhantomGaloisKey galois;
    // Sparse-secret encapsulation (OBELISK_SSE=1), empty otherwise:
    // main -> sparse secret, restricted to rows q0 and P, and sparse -> main.
    bool             sse = false;
    PhantomRelinKey  sse_to_sparse;
    PhantomRelinKey  sse_to_dense;
};

class Bts {
public:
    // Client side: generate the bootstrap keys from `ctx`'s secret key (client
    // role only; aborts in a server process). Selects the Galois elements
    // (deployed set, or OBELISK_BTS_KEY_PRUNE / KEY_DROP / KEY_ADD), leaves
    // ctx.context().key_galois_tool_ on that set, and with SSE draws a fresh
    // sparse secret (Hamming weight 64) only to build the two switching keys,
    // then discards it.
    static BtsKeys generate_keys(CkksContext& ctx);

    // Construct + run all one-time setup (minimax polynomial, linear-transform
    // coefficients) and bind the keys: the ones loaded into `ctx`
    // (load_eval_keys) if any — required in the server role — else, in the
    // client role, keys from generate_keys(ctx). Expensive — construct once per
    // process, call apply() many times.
    Bts(CkksContext& ctx, const BtsParams& params);
    ~Bts();

    // Move-only (owns heavy state via Impl).
    Bts(Bts&&) noexcept;
    Bts& operator=(Bts&&) noexcept;
    Bts(const Bts&)            = delete;
    Bts& operator=(const Bts&) = delete;

    // Refresh a ciphertext. Input is consumed unchanged; output is a fresh
    // ciphertext at the higher modulus level produced by bootstrap.
    PhantomCiphertext apply(const PhantomCiphertext& ct);

    // The Galois key set the bootstrap uses (loaded or generated) — covers
    // every ±2^k rotation. Exposed so the pipeline can reuse this key (via
    // `CkksContext::set_galois_key_ref`) instead of generating a separate one,
    // which would reset phantom's `key_galois_tool_` and break the elt→index
    // mapping of THIS key.
    PhantomGaloisKey& galois_keys();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ── Boot census (measurement-only; OBELISK_BOOT_CENSUS=1). ──────────────────
// Attributes every subsequent Bts::apply() (each one a single-ciphertext
// bootstrap, full-width BTS being 768 of them) to `tag`, accumulating count +
// device-synced latency per tag, and prints one `[boot-census]` row per tag at
// process exit. Supplies the per-operation table's bootstrap rows, which the
// OBELISK_TABLE3 profiler does not split out. fused_layer.cu sets the tag per
// region; boots outside any tagged region land in "other" (README.md).
//
// INERT unless OBELISK_BOOT_CENSUS is set — no sync, no timing, no output, so
// the default path is byte-identical. Measurement only: never changes what is
// computed (the syncs it adds change timing, so do not time a layer with it on).
void bts_census_tag(const char* tag);

}  // namespace obelisk

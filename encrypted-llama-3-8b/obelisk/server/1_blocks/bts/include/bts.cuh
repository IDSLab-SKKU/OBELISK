#pragma once

// obelisk::Bts — OBELISK-facing API for CKKS bootstrap.
//
// Wraps the heavyweight Bootstrapper from thirdparty/fhe-mp-cnn behind an
// obelisk:: surface so blocks/pipeline/tests/main don't have to deal with
// vendored types or `using namespace moai/phantom/...` pollution.
//
// Lives in obelisk/blocks/bts/ as a leaf block, but its setup is intimately tied
// to keys and context: it computes the rotation-step set the linear-transform
// machinery needs, generates the galois key, and prepares the minimax
// polynomial. The actual `apply()` call is fast — cost is dominated by setup
// (galois key gen, LT coefficients, minimax polynomial), so construct once
// per process and call apply() many times.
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

    // LLaMA Phase-3 R1 tuning — default_preset() with total_level = 30 to match
    // CkksParams::decoder_preset() (+1 remaining/compute prime). ADDITIVE.
    static BtsParams decoder_preset();
};

class Bts {
public:
    // Construct + run all one-time setup (minimax polynomial, galois steps,
    // galois key generation, linear-transform coefficients). Expensive —
    // construct once per process, call apply() many times.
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

    // Internal galois-key handle. Materialized over the full default-elt set
    // (`get_elts_all`) during ctor — covers every ±2^k rotation. Exposed so the
    // pipeline can reuse this key (via `CkksContext::set_galois_key_ref`)
    // instead of generating a separate one, which would reset phantom's
    // `key_galois_tool_` and break the elt→index mapping of THIS key.
    PhantomGaloisKey& galois_keys();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ── Boot census (measurement-only; OBELISK_BOOT_CENSUS=1). ──────────────────
// Attributes every subsequent Bts::apply() (each one a SINGLE-ct partial
// bootstrap) to `tag`, accumulating count + device-synced latency per tag, and
// prints one `[boot-census]` row per tag at process exit. Supplies the Table-3
// `partial BTS` rows, which the OBELISK_TABLE3 per-op profiler does not split
// out. Callers set the tag around a region (see fused_layer.cu); boots outside
// any tagged region land in "other".
//
// INERT unless OBELISK_BOOT_CENSUS is set — no sync, no timing, no output, so
// the deploy path is byte-identical. Measurement only: never changes what is
// computed.
void bts_census_tag(const char* tag);

}  // namespace obelisk

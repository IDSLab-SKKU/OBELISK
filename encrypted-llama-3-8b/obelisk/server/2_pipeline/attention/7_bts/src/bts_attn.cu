#include "bts_attn.cuh"

#include "evaluate_int_scalar.cuh"  // multiply_int_scalar_inplace (0-level)
#include "phantom.h"   // mod_switch_to_next_inplace
#include "complex_pairing.cuh"  // obelisk::primitives pack/unpack/imult/flag
#include "encode_scalar.cuh"    // primitives::encode_scalar (DC table)
#include "npy.cuh"              // io::load_npy_f64 (DC table)
#include <cuda_runtime.h>       // cudaMemPoolTrimTo (per-pair BTS churn release)

#include <cmath>       // std::llround
#include <iomanip>
#include <iostream>
#include <cstdint>
#include <cstdlib>     // std::getenv, std::atof
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk::pipeline {

namespace {

void modswitch_to_lowest(const PhantomContext& pctx, PhantomCiphertext& ct) {
    while (ct.coeff_modulus_size() > 1) {
        mod_switch_to_next_inplace(pctx, ct);
    }
}

// Read OBELISK_BTS1_PRESCALE env once.  Returns 1.0 (no-op) when unset or ≤0.
double read_prescale() {
    static const double val = [] {
        const char* e = std::getenv("OBELISK_BTS1_PRESCALE");
        if (!e) return 1.0;
        const double v = std::atof(e);
        return (v > 0.0) ? v : 1.0;
    }();
    return val;
}

// BTS #1 probe (decrypt-only, default OFF). OBELISK_BTS1_DIAG="180,181,308,309"
// decrypts those channels at the boot input (value res/P) and after the ×P restore,
// and prints the boot-input DC (slot mean) and max, plus the boot-induced error
// (post − pre·P): its mean (a per-channel offset common to all slots) and rms.
std::vector<std::size_t> bts1_diag_channels() {
    static std::vector<std::size_t> ch;
    static bool loaded = false;
    if (!loaded) {
        loaded = true;
        if (const char* v = std::getenv("OBELISK_BTS1_DIAG")) {
            std::string s(v);
            std::size_t pos = 0;
            while (pos < s.size()) {
                std::size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                if (c > pos) ch.push_back(static_cast<std::size_t>(std::stoul(s.substr(pos, c - pos))));
                pos = c + 1;
            }
        }
    }
    return ch;
}
// Per-layer per-channel DC table (OBELISK_BTS1_DC_TABLE, [12, 768]); see bts_attn.cuh.
constexpr std::size_t kNoLayer = static_cast<std::size_t>(-1);
std::size_t g_bts1_layer = kNoLayer;
bool bts1_dc_row(std::vector<double>& out) {
    static bool loaded = false;
    static std::vector<double> table;
    if (!loaded) {
        loaded = true;
        if (const char* path = std::getenv("OBELISK_BTS1_DC_TABLE")) {
            try {
                auto arr = io::load_npy_f64(path);
                if (!arr.data.empty() && arr.data.size() % 768 == 0) {
                    table = arr.data;
                    std::cout << "  [bts_attn] loaded BTS#1 DC table " << path << " ("
                              << table.size() / 768 << " x 768)\n";
                } else {
                    std::cerr << "[bts_attn] WARN — OBELISK_BTS1_DC_TABLE size " << arr.data.size()
                              << " is not layers x 768; ignored\n";
                }
            } catch (const std::exception& e) {
                std::cerr << "[bts_attn] WARN — OBELISK_BTS1_DC_TABLE load failed: " << e.what() << "\n";
            }
        }
    }
    if (table.empty() || g_bts1_layer == kNoLayer || (g_bts1_layer + 1) * 768 > table.size()) return false;
    out.assign(table.begin() + g_bts1_layer * 768, table.begin() + (g_bts1_layer + 1) * 768);
    return true;
}
std::vector<double> bts1_decrypt(CkksContext& ctx, const PhantomCiphertext& ct) {
    PhantomPlaintext pt;
    ctx.secret_key().decrypt(ctx.context(), ct, pt);
    std::vector<double> v;
    ctx.encoder().decode(ctx.context(), pt, v);
    return v;
}

}  // namespace

void set_bts1_layer(std::size_t layer_id) { g_bts1_layer = layer_id; }

Tensor bts_attn(CkksContext& ctx,
                Bts&         bts_engine,
                Tensor       X) {
    if (X.empty()) return X;

    const auto&  pctx            = ctx.context();
    const double canonical_scale = ctx.params().scale;
    const double prescale        = read_prescale();
    const bool   do_prescale     = (prescale != 1.0);

    const bool paired        = (obelisk::primitives::bts_paired_enabled() && !(std::getenv("OBELISK_BTS_PAIRED_ATTN") && std::string(std::getenv("OBELISK_BTS_PAIRED_ATTN")) == "0"))  /* per-site FLB toggle (mechanism A/B 2026-07-05) */;
    const long P_int         = do_prescale ? std::llround(prescale) : 1;
    const bool even_prescale = do_prescale && (P_int % 2 == 0);

    // Drain + scale-snap every ct to L=1 (BTS entry).
    // Paired needs to absorb the unpack's eventual ×2, level-free. Two cases:
    //   CASE A (even prescale, deployed P=8): input arrives at L=1; the ×2 is
    //     absorbed AFTER BTS by ×(P/2) (level-free integer multiply).
    //   CASE B (no/odd prescale, e.g. --single-layer P=1): input arrives at L≥2,
    //     so halve the INPUT here by folding ×0.5 into the FINAL drain step
    //     (×0.5 + rescale replaces one modswitch → level-neutral). unpack's ×2
    //     then restores the original magnitude; no post-BTS ½ needed.
    const bool halve_input = paired && !even_prescale;
    for (std::size_t c = 0; c < X.size(); ++c) {
        if (halve_input) {
            while (X[c].coeff_modulus_size() > 2) mod_switch_to_next_inplace(pctx, X[c]);
            if (X[c].coeff_modulus_size() == 2) {
                obelisk::primitives::multiply_by_half_inplace(ctx, X[c]);  // L=2 → L=1, ×0.5
            } else {
                throw std::runtime_error(
                    "bts_attn paired: input at L=1 with no even prescale; cannot absorb "
                    "pairing ×2 level-free (need input L>=2 or even OBELISK_BTS1_PRESCALE)");
            }
        } else if (X[c].coeff_modulus_size() > 1) {
            modswitch_to_lowest(pctx, X[c]);
        }
        X[c].set_scale(canonical_scale);
    }

    // DC subtraction (OBELISK_BTS1_DC_TABLE): boot input is res·f, f = 1/P (or 1/(2P)
    // when the pairing ×2 was folded into the input); remove DC·f, add DC after.
    std::vector<double> dc_row;
    const bool dc_sub = bts1_dc_row(dc_row);
    const double dc_f = (halve_input ? 0.5 : 1.0) / prescale;
    constexpr double kDcMin = 0.02;   // boot units; below this the shift is < 1e-7
    if (dc_sub) {
        for (std::size_t c = 0; c < X.size(); ++c) {
            if (std::abs(dc_row[c] * dc_f) < kDcMin) continue;
            auto pt = obelisk::primitives::encode_scalar(ctx, -dc_row[c] * dc_f,
                                                         X[c].chain_index(), X[c].scale());
            add_plain_inplace(pctx, X[c], pt);
        }
    }
    auto dc_restore = [&]() {
        if (!dc_sub) return;
        for (std::size_t c = 0; c < X.size(); ++c) {
            if (std::abs(dc_row[c] * dc_f) < kDcMin) continue;
            auto pt = obelisk::primitives::encode_scalar(ctx, dc_row[c],
                                                         X[c].chain_index(), X[c].scale());
            add_plain_inplace(pctx, X[c], pt);
        }
    };

    const auto diag_ch = bts1_diag_channels();
    std::vector<std::vector<double>> diag_expect(diag_ch.size());
    for (std::size_t k = 0; k < diag_ch.size(); ++k) {
        if (diag_ch[k] >= X.size()) continue;
        std::vector<double> v = bts1_decrypt(ctx, X[diag_ch[k]]);
        double dc = 0.0, mx = 0.0;
        for (double x : v) { dc += x; mx = std::max(mx, std::abs(x)); }
        dc /= static_cast<double>(v.size());
        std::cout << "  [bts1-diag] ch " << diag_ch[k] << " P " << prescale << std::scientific
                  << std::setprecision(4) << "  boot-in DC=" << dc << "  max|in|=" << mx
                  << std::defaultfloat << "\n";
        for (double& x : v) x *= (halve_input ? 2.0 : 1.0) * prescale;
        diag_expect[k] = std::move(v);
    }
    auto diag_post = [&]() {
        for (std::size_t k = 0; k < diag_ch.size(); ++k) {
            if (diag_expect[k].empty()) continue;
            const std::vector<double> v = bts1_decrypt(ctx, X[diag_ch[k]]);
            double m = 0.0, ss = 0.0, mx = 0.0;
            for (std::size_t i = 0; i < v.size(); ++i) {
                const double e = v[i] - diag_expect[k][i];
                m += e; ss += e * e; mx = std::max(mx, std::abs(e));
            }
            const double n = static_cast<double>(v.size());
            std::cout << "  [bts1-diag] ch " << diag_ch[k] << std::scientific << std::setprecision(4)
                      << "  boot err (res units): mean=" << m / n << "  rms=" << std::sqrt(ss / n)
                      << "  max=" << mx << std::defaultfloat << "\n";
        }
    };

    if (paired) {
        // 768 → 384 boots.
        const std::size_t nPairs = X.size() / 2;
        // OBELISK_BTS_PAIRED_STREAM=1 → process one pair at a time (pack → boot →
        // unpack → free), so only ONE paired complex ct is resident. The batched
        // path (below) holds all nPairs bootstrapped ct at L16 (≈5.5 GiB) which
        // co-resides with X during unpack, inflating the BTS peak. Pairs are
        // independent ⇒ per-pair ordering is byte-identical.
        static const bool stream_pairs = [] {
            const char* v = std::getenv("OBELISK_BTS_PAIRED_STREAM");
            return v == nullptr || std::string(v) != "0";   // DEFAULT ON (deployed); =0 disables
        }();
        static const bool pair_trim = [] {
            const char* v = std::getenv("OBELISK_BTS_PAIR_TRIM");
            return v == nullptr || std::string(v) != "0";   // DEFAULT ON (deployed); =0 disables
        }();
        if (stream_pairs) {
            for (std::size_t p = 0; p < nPairs; ++p) {
                PhantomCiphertext z =
                    obelisk::primitives::pack_pair(ctx, X[2*p], X[2*p+1]);
                z.set_scale(canonical_scale);
                z = bts_engine.apply(z);
                z.set_scale(canonical_scale);
                obelisk::primitives::unpack_pair(ctx, z, bts_engine.galois_keys(),
                                                 X[2*p], X[2*p+1]);
                if (pair_trim) {
                    cudaDeviceSynchronize();
                    cudaMemPool_t pool;
                    cudaDeviceGetDefaultMemPool(&pool, 0);
                    cudaMemPoolTrimTo(pool, 0);
                }
            }
        } else {
            std::vector<PhantomCiphertext> Z(nPairs);
            for (std::size_t p = 0; p < nPairs; ++p)
                Z[p] = obelisk::primitives::pack_pair(ctx, X[2*p], X[2*p+1]);
            for (auto& z : Z) {
                z.set_scale(canonical_scale);
                z = bts_engine.apply(z);
                z.set_scale(canonical_scale);
            }
            for (std::size_t p = 0; p < nPairs; ++p)
                obelisk::primitives::unpack_pair(ctx, Z[p], bts_engine.galois_keys(),
                                                 X[2*p], X[2*p+1]);
        }

        for (std::size_t c = 0; c < X.size(); ++c) {
            X[c].set_scale(canonical_scale);
            if (even_prescale) {
                // CASE A: ×(P/2) absorbs unpack ×2 (level-free).  unpack ×2 · P/2 = ×P.
                multiply_int_scalar_inplace(pctx, X[c], static_cast<std::uint64_t>(P_int / 2));
            } else if (do_prescale) {
                // CASE B with odd P>1: input was halved; just restore ×P.
                multiply_int_scalar_inplace(pctx, X[c], static_cast<std::uint64_t>(P_int));
            }
            // CASE B, P=1: input halved, unpack restored → no post multiply.
            X[c].set_scale(canonical_scale);
        }
        if (!diag_ch.empty()) diag_post();
        dc_restore();
        return X;
    }

    // Plain path (unchanged behaviour unless OBELISK_BTS_REAL_PROJECT=1).
    const bool project = obelisk::primitives::bts_real_project_enabled() && even_prescale;
    for (std::size_t c = 0; c < X.size(); ++c) {
        X[c] = bts_engine.apply(X[c]);
        X[c].set_scale(canonical_scale);
        if (project) {
            // r + conj(r) = 2*Re(r): strip the boot's imaginary seed; the *2 is
            // absorbed by *(P/2) exactly like the paired unpack path.
            obelisk::primitives::real_project_double_inplace(ctx, X[c], bts_engine.galois_keys());
            multiply_int_scalar_inplace(pctx, X[c], static_cast<std::uint64_t>(P_int / 2));
            X[c].set_scale(canonical_scale);
        } else if (do_prescale) {
            const auto P_int2 = static_cast<std::uint64_t>(std::llround(prescale));
            multiply_int_scalar_inplace(pctx, X[c], P_int2);
            X[c].set_scale(canonical_scale);
        }
    }
    dc_restore();
    return X;
}

}  // namespace obelisk::pipeline

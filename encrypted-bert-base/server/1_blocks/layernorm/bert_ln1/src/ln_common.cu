// Common LayerNorm helpers (encode_scalar, newton_iter for 1/√x).
// Used by BERT LN1 and LN2 variants.

#include "ln_common.cuh"

#include "phantom.h"
#include "encode_scalar.cuh"   // primitives::encode_scalar
#include "modswitch.cuh"       // primitives::modswitch_to_match_inplace
#include "npy.cuh"             // io::load_npy_f64

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk::blocks::ln_common {

// Thin wrapper preserving the ln_common:: interface (used across the LN
// variants); the encode logic lives in 0_primitives/encode_scalar.
PhantomPlaintext encode_scalar(CkksContext& ctx,
                               double value,
                               std::size_t chain_index,
                               double scale) {
    return obelisk::primitives::encode_scalar(ctx, value, chain_index, scale);
}

// One Newton iteration for 1/√x:  r ← 1.5·r − 0.5·x·r³
//
// Output at r.level − 3 (the longer res_x branch (-0.5·x)·r·r² is three
// sequential ct multiplies; the parallel 1.5·r branch ends at r.level − 1
// and gets aligned down via mod_switch before the final add).
PhantomCiphertext newton_iter(CkksContext& ctx,
                              const PhantomRelinKey& relin,
                              PhantomCiphertext r,
                              PhantomCiphertext x,
                              double canonical_scale,
                              double out_scale) {
    const auto& pctx = ctx.context();
    if (r.chain_index() != x.chain_index()) {
        throw std::runtime_error(
            "ln_common::newton_iter: r/x level mismatch r.L=" +
            std::to_string(r.coeff_modulus_size()) +
            " x.L=" + std::to_string(x.coeff_modulus_size()));
    }

    // res_sq = r²  (1 level)
    PhantomCiphertext res_sq = r;
    {
        const PhantomCiphertext op = res_sq;
        multiply_inplace(pctx, res_sq, op);
        relinearize_inplace(pctx, res_sq, relin);
        rescale_to_next_inplace(pctx, res_sq);
        res_sq.set_scale(canonical_scale);
    }

    // res_x = (-0.5·out_scale) · x  (1 level)
    // The Newton result is out_scale·(1.5r − 0.5·x·r³); folding out_scale into
    // BOTH the −0.5 (here) and the 1.5 (res branch below) scales the whole
    // expression with zero extra level cost.
    PhantomCiphertext res_x = x;
    {
        auto neg_half_pt = encode_scalar(ctx, -0.5 * out_scale,
                                         x.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, res_x, neg_half_pt);
        rescale_to_next_inplace(pctx, res_x);
        res_x.set_scale(canonical_scale);
    }

    // res_x · r  (mod-switch r down, then ct·ct + rescale)
    PhantomCiphertext r_aligned = r;
    obelisk::primitives::modswitch_to_match_inplace(pctx, r_aligned, res_x);
    multiply_inplace(pctx, res_x, r_aligned);
    relinearize_inplace(pctx, res_x, relin);
    rescale_to_next_inplace(pctx, res_x);
    res_x.set_scale(canonical_scale);

    // res_x · res_sq  (drop res_sq to res_x's level if higher)
    obelisk::primitives::modswitch_to_match_inplace(pctx, res_sq, res_x);
    multiply_inplace(pctx, res_x, res_sq);
    relinearize_inplace(pctx, res_x, relin);
    rescale_to_next_inplace(pctx, res_x);
    res_x.set_scale(canonical_scale);

    // res = (1.5·out_scale) · r  (parallel branch, then align to res_x and add)
    PhantomCiphertext res = r;
    {
        auto three_half_pt = encode_scalar(ctx, 1.5 * out_scale,
                                           r.chain_index(), canonical_scale);
        multiply_plain_inplace(pctx, res, three_half_pt);
        rescale_to_next_inplace(pctx, res);
        res.set_scale(canonical_scale);
    }
    obelisk::primitives::modswitch_to_match_inplace(pctx, res, res_x);

    add_inplace(pctx, res, res_x);
    return res;
}

// ── Per-dim LN2 u-BTS uscale table ──────────────────────────────────────────
//
// Loaded once from the env path OBELISK_LN2_USCALE_TABLE (a [768] float64 .npy)
// and cached. The restore path is a level-free integer multiply, so each value
// is rounded to the nearest integer and floored at 1. Returns false (→ scalar
// fallback) when the env is unset, the file is missing/malformed, or the length
// is not 768.
bool ln2_uscale_table(std::vector<long>& out) {
    static bool              s_loaded = false;
    static bool              s_have   = false;
    static std::vector<long> s_table;

    if (!s_loaded) {
        s_loaded = true;
        const char* path = std::getenv("OBELISK_LN2_USCALE_TABLE");
        if (path && *path) {
            try {
                auto arr = io::load_npy_f64(path);
                if (arr.data.size() != 768) {
                    std::cerr << "[ln_common] WARN — OBELISK_LN2_USCALE_TABLE "
                              << path << " has " << arr.data.size()
                              << " elems (expected 768); scalar fallback\n";
                } else {
                    s_table.resize(768);
                    for (std::size_t d = 0; d < 768; ++d) {
                        long v = static_cast<long>(std::llround(arr.data[d]));
                        if (v < 1) v = 1;
                        s_table[d] = v;
                    }
                    s_have = true;
                    long mn = s_table[0], mx = s_table[0];
                    for (long v : s_table) { mn = v < mn ? v : mn; mx = v > mx ? v : mx; }
                    std::cout << "  [ln_common] loaded per-dim LN2 uscale table from "
                              << path << " (768 dims, int range [" << mn << ","
                              << mx << "])\n";
                }
            } catch (const std::exception& e) {
                std::cerr << "[ln_common] WARN — OBELISK_LN2_USCALE_TABLE "
                          << path << " load failed (" << e.what()
                          << "); scalar fallback\n";
            }
        }
    }

    if (!s_have) return false;
    out = s_table;
    return true;
}

// ── BTS #2 DC subtraction ───────────────────────────────────────────────────
namespace {
constexpr std::size_t kNoLayer = static_cast<std::size_t>(-1);
std::size_t g_ln2_layer = kNoLayer;

bool ln2_dc_row(std::vector<double>& out) {
    static bool loaded = false;
    static std::vector<double> table;
    if (!loaded) {
        loaded = true;
        if (const char* path = std::getenv("OBELISK_LN2_DC_TABLE")) {
            try {
                auto arr = io::load_npy_f64(path);
                if (!arr.data.empty() && arr.data.size() % 768 == 0) {
                    table = arr.data;
                    std::cout << "  [ln_common] loaded LN2 DC table " << path << " ("
                              << table.size() / 768 << " x 768)\n";
                } else {
                    std::cerr << "[ln_common] WARN — OBELISK_LN2_DC_TABLE size " << arr.data.size()
                              << " is not layers x 768; ignored\n";
                }
            } catch (const std::exception& e) {
                std::cerr << "[ln_common] WARN — OBELISK_LN2_DC_TABLE load failed: " << e.what() << "\n";
            }
        }
    }
    if (table.empty() || g_ln2_layer == kNoLayer || (g_ln2_layer + 1) * 768 > table.size()) return false;
    out.assign(table.begin() + g_ln2_layer * 768, table.begin() + (g_ln2_layer + 1) * 768);
    return true;
}
std::vector<double> g_dc_row;
std::vector<double> g_dc_us;
constexpr double kDcMin = 0.02;   // boot units; below this the shift is < 1e-7
}  // namespace

void set_ln2_layer(std::size_t layer_id) { g_ln2_layer = layer_id; }

void ln2_dc_subtract(CkksContext& ctx, std::vector<PhantomCiphertext>& u,
                     const std::vector<long>& us) {
    g_dc_row.clear();
    if (!ln2_dc_row(g_dc_row)) return;
    g_dc_us.assign(us.begin(), us.end());
    for (std::size_t h = 0; h < u.size() && h < g_dc_row.size(); ++h) {
        const double c = g_dc_row[h] / static_cast<double>(us[h]);
        if (std::abs(c) < kDcMin) continue;
        auto pt = encode_scalar(ctx, -c, u[h].chain_index(), u[h].scale());
        add_plain_inplace(ctx.context(), u[h], pt);
    }
}

void ln2_dc_restore(CkksContext& ctx, std::vector<PhantomCiphertext>& u) {
    if (g_dc_row.empty()) return;
    for (std::size_t h = 0; h < u.size() && h < g_dc_row.size(); ++h) {
        if (std::abs(g_dc_row[h] / g_dc_us[h]) < kDcMin) continue;
        auto pt = encode_scalar(ctx, g_dc_row[h], u[h].chain_index(), u[h].scale());
        add_plain_inplace(ctx.context(), u[h], pt);
    }
    g_dc_row.clear();
}

}  // namespace obelisk::blocks::ln_common

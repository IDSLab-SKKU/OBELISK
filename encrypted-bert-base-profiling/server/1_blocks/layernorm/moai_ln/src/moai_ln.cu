// moai_ln — MOAI LayerNorm, 20 levels, no partial bootstrap. See moai_ln.cuh.

#include "moai_ln.cuh"
#include "ln_common.cuh"   // ln_common::encode_scalar

#include "phantom.h"
#include "modswitch.cuh"   // primitives::modswitch_to_match_inplace

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace obelisk::blocks::moai_ln {

namespace common = obelisk::blocks::ln_common;

namespace {

// MOAI initGuess (layernorm.cuh l.708): linear fit valid for var up to ~1000.
constexpr double kInitA = -1.29054537e-04;
constexpr double kInitB =  1.29054537e-01;
constexpr int    kNewton = 4;
constexpr int    kGold   = 2;

// OBELISK_INH_LN_VSCALE=c inverts var/c and folds 1/√c into the output multiply.
// MOAI's linear init is accurate for var in about [8, 920] and turns negative at
// 1000; this checkpoint's LN2 reaches H·σ² ≈ 6700 at layers 0–1, so c = 8 is what
// lets the cosine check compare against a finite reference. The constants change,
// the operations and levels do not. Unset = 1 = MOAI as published.
double vscale() {
    static const double v = [] {
        if (const char* e = std::getenv("OBELISK_INH_LN_VSCALE")) {
            const double c = std::atof(e);
            if (c > 0.0) return c;
        }
        return 1.0;
    }();
    return v;
}

bool trace_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("OBELISK_LN_TRACE");
        return v && *v && std::string(v) != "0";
    }();
    return on;
}
void trace(const char* tag, const PhantomCiphertext& ct) {
    if (trace_enabled())
        std::cout << "  [moai_ln] " << tag << "  L=" << ct.coeff_modulus_size() << "\n";
}

void mul_plain_rescale(CkksContext& ctx, PhantomCiphertext& ct, double c, double canonical) {
    const auto& pctx = ctx.context();
    PhantomPlaintext pt = common::encode_scalar(ctx, c, ct.chain_index(), canonical);
    multiply_plain_inplace(pctx, ct, pt);
    rescale_to_next_inplace(pctx, ct);
    ct.set_scale(canonical);
}

PhantomCiphertext mul_rescale(CkksContext& ctx, const PhantomRelinKey& relin,
                              const PhantomCiphertext& a, const PhantomCiphertext& b,
                              double canonical) {
    const auto& pctx = ctx.context();
    PhantomCiphertext out = multiply(pctx, a, b);
    relinearize_inplace(pctx, out, relin);
    rescale_to_next_inplace(pctx, out);
    out.set_scale(canonical);
    return out;
}

// MOAI newtonIter, one step (2 levels): res ← 1.5·res + (−0.5·x·res)·res².
PhantomCiphertext newton_step(CkksContext& ctx, const PhantomRelinKey& relin,
                              PhantomCiphertext res, const PhantomCiphertext& x,
                              double canonical) {
    const auto& pctx = ctx.context();
    PhantomCiphertext res_sq = mul_rescale(ctx, relin, res, res, canonical);   // ℓ−1

    // −0.5·x at one level above res (x waits higher), so the product lands on res.
    PhantomCiphertext res_x = x;
    while (res_x.coeff_modulus_size() > res.coeff_modulus_size() + 1)
        mod_switch_to_next_inplace(pctx, res_x);
    mul_plain_rescale(ctx, res_x, -0.5, canonical);
    obelisk::primitives::modswitch_align_inplace(pctx, res_x, res);
    res_x = mul_rescale(ctx, relin, res_x, res, canonical);                    // ℓ−1
    obelisk::primitives::modswitch_align_inplace(pctx, res_x, res_sq);
    res_x = mul_rescale(ctx, relin, res_x, res_sq, canonical);                 // ℓ−2

    mul_plain_rescale(ctx, res, 1.5, canonical);                               // ℓ−1
    obelisk::primitives::modswitch_to_match_inplace(pctx, res, res_x);
    add_inplace(pctx, res, res_x);
    return res;
}

// MOAI goldSchmidtIter(v, y, d): returns 2·h with h → 1/(2√v).
PhantomCiphertext goldschmidt(CkksContext& ctx, const PhantomRelinKey& relin,
                              const PhantomCiphertext& v, PhantomCiphertext y,
                              int d, double canonical) {
    const auto& pctx = ctx.context();
    PhantomCiphertext va = v;
    obelisk::primitives::modswitch_to_match_inplace(pctx, va, y);
    PhantomCiphertext x = mul_rescale(ctx, relin, va, y, canonical);           // m−1
    PhantomCiphertext h = std::move(y);
    mul_plain_rescale(ctx, h, 0.5, canonical);                                 // m−1

    for (int i = 0; i < d; ++i) {
        PhantomCiphertext r = mul_rescale(ctx, relin, x, h, canonical);        // k−1
        negate_inplace(pctx, r);
        PhantomPlaintext half = common::encode_scalar(ctx, 0.5, r.chain_index(), canonical);
        add_plain_inplace(pctx, r, half);                                      // r = 0.5 − x·h

        obelisk::primitives::modswitch_to_match_inplace(pctx, x, r);
        PhantomCiphertext tx = mul_rescale(ctx, relin, x, r, canonical);       // k−2
        obelisk::primitives::modswitch_to_match_inplace(pctx, x, tx);
        add_inplace(pctx, x, tx);

        obelisk::primitives::modswitch_to_match_inplace(pctx, h, r);
        PhantomCiphertext th = mul_rescale(ctx, relin, h, r, canonical);
        obelisk::primitives::modswitch_to_match_inplace(pctx, h, th);
        add_inplace(pctx, h, th);
    }
    mul_plain_rescale(ctx, h, 2.0, canonical);
    return h;
}

}  // namespace

Tensor layernorm(CkksContext& ctx,
                 Tensor       x,
                 double       eps,
                 double       out_scale) {
    if (x.empty()) throw std::runtime_error("moai_ln: empty input");
    const std::size_t H = x.size();
    const auto& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const double canonical = ctx.params().scale;
    const double Hd = static_cast<double>(H);

    const std::size_t L_in = x[0].coeff_modulus_size();
    if (L_in < kMoaiLnLevelCost + 1)
        throw std::runtime_error("moai_ln: input L=" + std::to_string(L_in) +
                                 " < " + std::to_string(kMoaiLnLevelCost + 1));
    for (auto& ct : x) {
        if (ct.coeff_modulus_size() != L_in)
            throw std::runtime_error("moai_ln: input level mismatch");
        ct.set_scale(canonical);
    }

    // S = Σ x_h, then d_h = H·x_h − S (x is overwritten in place).
    PhantomCiphertext S = x[0];
    for (std::size_t h = 1; h < H; ++h) add_inplace(pctx, S, x[h]);
    for (auto& ct : x) mul_plain_rescale(ctx, ct, Hd, canonical);
    obelisk::primitives::modswitch_to_match_inplace(pctx, S, x[0]);
    for (auto& ct : x) sub_inplace(pctx, ct, S);
    trace("d = H·x − S", x[0]);

    // var = Σ d_h² / H² + H·eps. Squares are summed before one relinearization.
    PhantomCiphertext var;
    for (std::size_t h = 0; h < H; ++h) {
        PhantomCiphertext sq = multiply(pctx, x[h], x[h]);
        if (h == 0) var = std::move(sq);
        else        add_inplace(pctx, var, sq);
    }
    relinearize_inplace(pctx, var, relin);
    rescale_to_next_inplace(pctx, var);
    var.set_scale(canonical);
    const double vs = vscale();
    mul_plain_rescale(ctx, var, 1.0 / (Hd * Hd * vs), canonical);
    {
        PhantomPlaintext e = common::encode_scalar(ctx, Hd * eps / vs, var.chain_index(), canonical);
        add_plain_inplace(pctx, var, e);
    }
    trace("var", var);

    // r ≈ 1/√var: linear init, Newton ×4, Goldschmidt ×2.
    PhantomCiphertext r = var;
    mul_plain_rescale(ctx, r, kInitA, canonical);
    {
        PhantomPlaintext b = common::encode_scalar(ctx, kInitB, r.chain_index(), canonical);
        add_plain_inplace(pctx, r, b);
    }
    trace("init r", r);
    for (int i = 0; i < kNewton; ++i) r = newton_step(ctx, relin, std::move(r), var, canonical);
    trace("Newton", r);
    r = goldschmidt(ctx, relin, var, std::move(r), kGold, canonical);
    trace("Goldschmidt", r);

    // n_h = d_h · r · (out_scale/√H)  (MOAI multiplies γ_h/√H here; γ is folded).
    const double c = out_scale / std::sqrt(Hd * vs);
    for (auto& ct : x) {
        obelisk::primitives::modswitch_to_match_inplace(pctx, ct, r);
        ct = mul_rescale(ctx, relin, ct, r, canonical);
        mul_plain_rescale(ctx, ct, c, canonical);
    }
    trace("n", x[0]);
    if (x[0].coeff_modulus_size() + kMoaiLnLevelCost != L_in)
        throw std::runtime_error("moai_ln: level count != 20 (got " +
                                 std::to_string(L_in - x[0].coeff_modulus_size()) + ")");
    return x;
}

}  // namespace obelisk::blocks::moai_ln

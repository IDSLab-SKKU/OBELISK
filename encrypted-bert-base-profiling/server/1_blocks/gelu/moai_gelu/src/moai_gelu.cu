// moai_gelu — MOAI gelu_v2, 7 levels. See moai_gelu.cuh and spec.md.
//
// The body follows gelu_other.cuh::gelu_v2 line by line (MOAI line numbers in
// the comments). x_n[k] holds t^k with t = 0.1·x.

#include "moai_gelu.cuh"

#include "encode_scalar.cuh"   // primitives::encode_scalar
#include "poly_eval.cuh"       // primitives::rescale_prime
#include "phantom.h"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk::blocks::moai_gelu {

namespace {

bool snap_mode() {
    static const bool on = [] {
        const char* v = std::getenv("OBELISK_INH_MOAI_GELU_SNAP");
        return v && *v && std::string(v) != "0";
    }();
    return on;
}

// evaluator.square(a, dest) + relinearize_inplace + rescale_to_next_inplace.
PhantomCiphertext square_relin_rescale(const PhantomContext& pctx, const PhantomRelinKey& relin,
                                       const PhantomCiphertext& a) {
    PhantomCiphertext d = a;
    multiply_inplace(pctx, d, a);
    relinearize_inplace(pctx, d, relin);
    rescale_to_next_inplace(pctx, d);
    return d;
}

// evaluator.mod_switch_to_inplace(lo, hi.params_id()); multiply(lo, hi, dest);
// relinearize_inplace; rescale_to_next_inplace. `lo` is switched in place, as in MOAI.
PhantomCiphertext switch_mul_relin_rescale(const PhantomContext& pctx, const PhantomRelinKey& relin,
                                           PhantomCiphertext& lo, const PhantomCiphertext& hi) {
    if (lo.chain_index() != hi.chain_index())
        mod_switch_to_inplace(pctx, lo, hi.chain_index());
    PhantomCiphertext d = lo;
    multiply_inplace(pctx, d, hi);
    relinearize_inplace(pctx, d, relin);
    rescale_to_next_inplace(pctx, d);
    return d;
}

}  // namespace

PhantomCiphertext gelu_one(CkksContext&             ctx,
                           const PhantomCiphertext& x,
                           double                   in_scale,
                           double                   out_scale) {
    const auto&  pctx      = ctx.context();
    const auto&  relin     = ctx.relin_key();
    const double canonical = ctx.params().scale;
    const std::size_t L_in = x.coeff_modulus_size();
    if (L_in < kMoaiGeluLevelCost + 1)
        throw std::runtime_error("moai_gelu: input L=" + std::to_string(L_in) + " < " +
                                 std::to_string(kMoaiGeluLevelCost + 1));
    if (!(in_scale > 0.0)) throw std::runtime_error("moai_gelu: in_scale must be > 0");

    // l.24–29, l.40–47: coefficients of t^k = (0.1x)^k are c_k·10^k (k = 1..24);
    // c_0 stays. out_scale is folded into all of them.
    double coeff[kMoaiGeluDegree + 1];
    for (int i = 0; i <= kMoaiGeluDegree; ++i) coeff[i] = kMoaiGeluCoeffHighToLow[i];
    {
        const double inv_s0 = 1.0 / kMoaiGeluS0;
        double temps0 = inv_s0;
        for (int i = kMoaiGeluDegree - 1; i >= 0; --i) {
            coeff[i] *= temps0;
            temps0 *= inv_s0;
        }
    }
    for (double& c : coeff) c *= out_scale;

    std::vector<PhantomCiphertext> x_n(kMoaiGeluDegree + 1);

    // l.32–38: x_n[1] = x·s0 (here x holds in_scale·x, so multiply by s0/in_scale).
    x_n[1] = x;
    {
        PhantomPlaintext inv_e = primitives::encode_scalar(
            ctx, kMoaiGeluS0 / in_scale, x_n[1].chain_index(), x_n[1].scale());
        multiply_plain_inplace(pctx, x_n[1], inv_e);
        rescale_to_next_inplace(pctx, x_n[1]);
    }

    // l.49–64: x^2, x^4, x^8, x^16.
    x_n[2]  = square_relin_rescale(pctx, relin, x_n[1]);
    x_n[4]  = square_relin_rescale(pctx, relin, x_n[2]);
    x_n[8]  = square_relin_rescale(pctx, relin, x_n[4]);
    x_n[16] = square_relin_rescale(pctx, relin, x_n[8]);

    // l.68–76: x^3, x^5, x^9, x^17.
    for (int i = 2; i < 17; i *= 2) x_n[i + 1] = switch_mul_relin_rescale(pctx, relin, x_n[1], x_n[i]);
    // l.78–86: x^6, x^10, x^18.
    for (int i = 4; i < 17; i *= 2) x_n[i + 2] = switch_mul_relin_rescale(pctx, relin, x_n[2], x_n[i]);
    // l.88–96: x^7, x^11, x^19.
    for (int i = 4; i < 17; i *= 2) x_n[i + 3] = switch_mul_relin_rescale(pctx, relin, x_n[3], x_n[i]);
    // l.98–106: x^12, x^20.
    for (int i = 8; i < 17; i *= 2) x_n[i + 4] = switch_mul_relin_rescale(pctx, relin, x_n[4], x_n[i]);
    // l.108–115: x^13, x^21.
    for (int i = 8; i < 17; i *= 2) x_n[i + 5] = switch_mul_relin_rescale(pctx, relin, x_n[5], x_n[i]);
    // l.117–124: x^14, x^22.
    for (int i = 8; i < 17; i *= 2) x_n[i + 6] = switch_mul_relin_rescale(pctx, relin, x_n[6], x_n[i]);
    // l.126–133: x^15, x^23.
    for (int i = 8; i < 17; i *= 2) x_n[i + 7] = switch_mul_relin_rescale(pctx, relin, x_n[7], x_n[i]);
    // l.135–139: x^24.
    x_n[24] = switch_mul_relin_rescale(pctx, relin, x_n[8], x_n[16]);

    // l.159–217: res = Σ_{i=1..24} coeff[24−i]·x^i, each term rescaled once.
    const std::size_t top_chain = x_n[24].chain_index();
    const double      q_last    = primitives::rescale_prime(pctx, top_chain);
    const bool        snap      = snap_mode();
    PhantomCiphertext res;
    for (int i = 1; i <= kMoaiGeluDegree; ++i) {
        if (x_n[i].chain_index() != top_chain) mod_switch_to_inplace(pctx, x_n[i], top_chain);
        // MOAI encodes at x_n[i].scale() and then overwrites the rescaled scale
        // (snap). Exact mode encodes at canonical·q/scale so the term lands on
        // the canonical scale for real.
        const double pt_scale = snap ? x_n[i].scale() : canonical * q_last / x_n[i].scale();
        PhantomPlaintext c = primitives::encode_scalar(ctx, coeff[kMoaiGeluDegree - i], top_chain, pt_scale);
        multiply_plain_inplace(pctx, x_n[i], c);
        rescale_to_next_inplace(pctx, x_n[i]);
        x_n[i].set_scale(canonical);
        if (i == 1) res = std::move(x_n[i]);
        else        add_inplace(pctx, res, x_n[i]);
    }

    // l.221–224: res += coeff[24].
    {
        PhantomPlaintext c0 = primitives::encode_scalar(ctx, coeff[kMoaiGeluDegree], res.chain_index(), res.scale());
        add_plain_inplace(pctx, res, c0);
    }

    if (res.coeff_modulus_size() + kMoaiGeluLevelCost != L_in)
        throw std::runtime_error("moai_gelu: level count != 7 (got " +
                                 std::to_string(L_in - res.coeff_modulus_size()) + ")");
    return res;
}

Tensor gelu(CkksContext& ctx, const Tensor& input, double in_scale, double out_scale) {
    if (input.empty()) throw std::runtime_error("moai_gelu: empty input");
    const std::size_t chain = input[0].chain_index();
    for (std::size_t h = 1; h < input.size(); ++h)
        if (input[h].chain_index() != chain)
            throw std::runtime_error("moai_gelu: input level mismatch at h=" + std::to_string(h));
    Tensor out(input.size());
    for (std::size_t h = 0; h < input.size(); ++h)
        out[h] = gelu_one(ctx, input[h], in_scale, out_scale);
    return out;
}

}  // namespace obelisk::blocks::moai_gelu

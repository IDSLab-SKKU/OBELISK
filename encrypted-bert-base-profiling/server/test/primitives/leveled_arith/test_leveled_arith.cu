// Contract gate for primitives/leveled_arith.
// Encrypts random a, b; drops b one level to force a level mismatch; checks
// multiply_aligned ≈ a*b, square_with_relin ≈ a*a, add_aligned_inplace ≈ a+b.
// Exits 0 on pass, 1 on fail.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "leveled_arith.cuh"
#include "modswitch.cuh"
#include "phantom.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr double kCosineThreshold = 0.9999;
constexpr double kLInfThreshold   = 1e-2;

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0.0, nx = 0.0, ny = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        dot += x[i] * y[i]; nx += x[i] * x[i]; ny += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}

double l_inf(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

}  // namespace

int main() {
    obelisk::CkksContext ctx(obelisk::CkksParams::test_minimal());
    const PhantomContext& pctx = ctx.context();
    const auto& relin = ctx.relin_key();
    const std::size_t slots = ctx.slot_count();
    const double scale = ctx.params().scale;

    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(slots), b(slots), exp_mul(slots), exp_sq(slots), exp_add(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        a[i] = dist(rng); b[i] = dist(rng);
        exp_mul[i] = a[i] * b[i];
        exp_sq[i]  = a[i] * a[i];
        exp_add[i] = a[i] + b[i];
    }

    PhantomPlaintext pa, pb;
    PhantomCiphertext ca, cb;
    ctx.encoder().encode(pctx, a, scale, pa);
    ctx.encoder().encode(pctx, b, scale, pb);
    ctx.secret_key().encrypt_symmetric(pctx, pa, ca);
    ctx.secret_key().encrypt_symmetric(pctx, pb, cb);

    // Force a level mismatch: drop b one level below a.
    obelisk::primitives::modswitch_inplace(pctx, cb, cb.coeff_modulus_size() - 1);

    auto decode_ct = [&](const PhantomCiphertext& c) {
        PhantomPlaintext p; std::vector<double> v;
        ctx.secret_key().decrypt(pctx, c, p);
        ctx.encoder().decode(pctx, p, v);
        v.resize(slots);
        return v;
    };

    bool ok = true;

    // multiply_aligned ≈ a*b
    PhantomCiphertext cmul =
        obelisk::primitives::multiply_aligned(pctx, relin, ca, cb, scale);
    auto vmul = decode_ct(cmul);
    double mul_cos = cosine(vmul, exp_mul), mul_linf = l_inf(vmul, exp_mul);
    std::cout << "[leveled_arith] multiply_aligned cosine=" << mul_cos
              << " L_inf=" << mul_linf << "\n";
    ok = ok && (mul_cos >= kCosineThreshold) && (mul_linf <= kLInfThreshold);

    // square_with_relin ≈ a*a
    PhantomCiphertext csq = ca;
    obelisk::primitives::square_with_relin(pctx, relin, csq, scale);
    auto vsq = decode_ct(csq);
    double sq_cos = cosine(vsq, exp_sq), sq_linf = l_inf(vsq, exp_sq);
    std::cout << "[leveled_arith] square_with_relin cosine=" << sq_cos
              << " L_inf=" << sq_linf << "\n";
    ok = ok && (sq_cos >= kCosineThreshold) && (sq_linf <= kLInfThreshold);

    // add_aligned_inplace ≈ a+b (b is one level lower)
    PhantomCiphertext cadd = ca;
    obelisk::primitives::add_aligned_inplace(pctx, cadd, cb);
    auto vadd = decode_ct(cadd);
    double add_cos = cosine(vadd, exp_add), add_linf = l_inf(vadd, exp_add);
    std::cout << "[leveled_arith] add_aligned_inplace cosine=" << add_cos
              << " L_inf=" << add_linf << "\n";
    ok = ok && (add_cos >= kCosineThreshold) && (add_linf <= kLInfThreshold);

    std::cout << "[leveled_arith] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

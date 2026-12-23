// Contract + accuracy gate for primitives::complex_pairing.
//
// The primitive had no standalone gate — it was only exercised indirectly
// through the BTS / FLB probes. The
// contract is pure arithmetic on complex slot values, so the reference is
// computed inline and exact (no BERT fixture).
//
// Uses default_preset (multiply_by_i needs params().sparse_slots, which
// test_minimal leaves at 0) mod-switched to L=14: 32768 slots, ~14 RNS primes.
//
// Fixture: mt19937_64(0), uniform(-0.5,0.5), a then b per index.
//
// PASS: max|err| <= 1e-3 on every check, plus the level/scale contracts.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "complex_pairing.cuh"
#include "modswitch.cuh"
#include "phantom.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double      kTol     = 1e-3;
constexpr std::size_t kTargetL = 14;
int failures = 0;

void expect(bool ok, const std::string& what) {
    std::cout << (ok ? "  [ok]   " : "  [FAIL] ") << what << "\n";
    if (!ok) ++failures;
}
void check(double err, const std::string& what) {
    const bool ok = err <= kTol;
    std::cout << (ok ? "  [ok]   " : "  [FAIL] ") << what << "  max|err|=" << err << "\n";
    if (!ok) ++failures;
}

}  // namespace

int main() {
    obelisk::CkksContext ctx(obelisk::CkksParams::default_preset());
    const std::size_t slots = ctx.params().sparse_slots;
    std::cout << "[complex_pairing] phantom slots=" << slots
              << " target L=" << kTargetL << "\n";

    // step 0 is the conjugation element (complex_conjugate_inplace uses
    // get_elt_from_step(0)), so this one key covers unpack/real_project.
    auto& gkey = ctx.galois_key({0});

    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    std::vector<double> a(slots), b(slots);
    for (std::size_t i = 0; i < slots; ++i) { a[i] = dist(rng); b[i] = dist(rng); }

    auto encrypt_real = [&](const std::vector<double>& v) {
        PhantomPlaintext  pt;
        PhantomCiphertext ct;
        ctx.encoder().encode(ctx.context(), v, ctx.params().scale, pt);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
        obelisk::primitives::modswitch_inplace(ctx, ct, kTargetL);
        return ct;
    };
    auto dec = [&](const PhantomCiphertext& ct) {
        PhantomPlaintext pt;
        std::vector<std::complex<double>> o;
        ctx.secret_key().decrypt(ctx.context(), ct, pt);
        ctx.encoder().decode(ctx.context(), pt, o);
        o.resize(slots);
        return o;
    };

    PhantomCiphertext ct_a = encrypt_real(a);
    PhantomCiphertext ct_b = encrypt_real(b);

    // --- xi -----------------------------------------------------------------
    {
        PhantomCiphertext t = ct_a;
        const std::size_t l_in = t.coeff_modulus_size();
        const double      s_in = t.scale();
        obelisk::primitives::multiply_by_i_inplace(ctx, t);
        expect(t.coeff_modulus_size() == l_in, "xi preserves level");
        expect(t.scale() == s_in,              "xi preserves scale");
        auto o = dec(t);
        double e = 0;
        for (std::size_t i = 0; i < slots; ++i)
            e = std::max(e, std::abs(o[i] - std::complex<double>(0.0, a[i])));
        check(e, "xi value");
    }

    // --- pack_pair ----------------------------------------------------------
    PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, ct_a, ct_b);
    {
        auto o = dec(z);
        double e = 0;
        for (std::size_t i = 0; i < slots; ++i)
            e = std::max(e, std::abs(o[i] - std::complex<double>(a[i], b[i])));
        check(e, "pack_pair -> complex(a, b)");
        expect(z.coeff_modulus_size() == kTargetL, "pack_pair preserves level");
    }

    // --- unpack_pair --------------------------------------------------------
    {
        PhantomCiphertext p, q;
        obelisk::primitives::unpack_pair(ctx, z, gkey, p, q);
        expect(p.coeff_modulus_size() == kTargetL && q.coeff_modulus_size() == kTargetL,
               "unpack preserves level (key-switch only)");
        auto op = dec(p), oq = dec(q);
        double ep = 0, eq = 0;
        for (std::size_t i = 0; i < slots; ++i) {
            ep = std::max(ep, std::abs(op[i].real() - 2.0 * a[i]));
            eq = std::max(eq, std::abs(oq[i].real() - 2.0 * b[i]));
        }
        check(ep, "unpack p == 2a");
        check(eq, "unpack q == 2b");
    }

    // --- x0.5 ---------------------------------------------------------------
    {
        PhantomCiphertext t = ct_a;
        const std::size_t l_in = t.coeff_modulus_size();
        obelisk::primitives::multiply_by_half_inplace(ctx, t);
        expect(t.coeff_modulus_size() == l_in - 1, "x0.5 drops exactly one level");
        expect(t.scale() == ctx.params().scale,    "x0.5 lands on canonical scale");
        auto o = dec(t);
        double e = 0;
        for (std::size_t i = 0; i < slots; ++i)
            e = std::max(e, std::abs(o[i].real() - 0.5 * a[i]));
        check(e, "x0.5 value");
    }

    // --- real_project -------------------------------------------------------
    {
        PhantomCiphertext t = z;
        obelisk::primitives::real_project_double_inplace(ctx, t, gkey);
        auto o = dec(t);
        double e = 0;
        for (std::size_t i = 0; i < slots; ++i)
            e = std::max(e, std::abs(o[i] - std::complex<double>(2.0 * a[i], 0.0)));
        check(e, "real_project == 2*Re(z), imaginary stripped");
    }

    // --- cost: xi and unpack --------------------------------------------
    {
        constexpr int kWarm = 3, kRep = 50;
        // NB: no per-iteration ciphertext copy — allocating a fresh
        // PhantomCiphertext each pass would time the allocator (2727 us), not
        // the operation. xi is level/scale preserving so it can be applied
        // repeatedly to the same ct; only the value cycles.
        PhantomCiphertext u = ct_a;
        for (int i = 0; i < kWarm; ++i) obelisk::primitives::multiply_by_i_inplace(ctx, u);
        cudaDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kRep; ++i) obelisk::primitives::multiply_by_i_inplace(ctx, u);
        cudaDeviceSynchronize();
        const double us_i = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()*1e6/kRep;

        PhantomCiphertext p2, q2;
        for (int i = 0; i < kWarm; ++i) obelisk::primitives::unpack_pair(ctx, z, gkey, p2, q2);
        cudaDeviceSynchronize();
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kRep; ++i) obelisk::primitives::unpack_pair(ctx, z, gkey, p2, q2);
        cudaDeviceSynchronize();
        const double us_u = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()*1e6/kRep;
        std::cout << "  [cost] xi         = " << us_i << " us/ct\n"
                  << "  [cost] unpack_pair = " << us_u << " us/ct\n";
    }

    std::cout << "[complex_pairing] GATE: " << (failures == 0 ? "PASS" : "FAIL")
              << " (" << failures << " failure(s))\n";
    return failures == 0 ? 0 : 1;
}

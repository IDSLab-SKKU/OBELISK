// --flb-range-probe — Free-Lane-Bootstrapping range + imaginary-lane diagnostic.
//
// Question 1 (range, run 1): why does the PAIRED bootstrap (pack_pair →
// Bts::apply → unpack_pair) tolerate slot magnitudes ≫ boundary_K≈25 while the
// PLAIN real-ct bootstrap of the same values produces garbage in production?
//   Answer from run 1: it doesn't — pairing has no range advantage. The real
//   bound is per-encoded-coefficient vs q0 (wrap at q0/2; sine error ~(m/q0)³),
//   i.e. it depends on the slot vector's spectral concentration, not max|v|.
//
// Question 2 (imag lane): production 2×2 shows pairing at either
// BTS site rescues the cascade while input-halving does not. Hypothesis: a plain
// real boot leaves a spurious IMAGINARY component ε in the ct — invisible to
// real-only metrics but corrupting later squarings ((u+iε)² = u²−ε²+2iuε) —
// while the paired unpack's conjugate projection (z'+z̄')/2 removes it exactly.
//
// For M ∈ {5, 20, 50, 116, 150}, deterministic slot vectors max|v| ≈ M enter
// bts.apply at L=1, canonical scale. Paths (same Bts::apply everywhere):
//   (A) plain, ramp       : bts.apply(ct_a)
//   (B) paired, ramp      : z = pack_pair(a,b); apply; unpack → 2a, 2b
//   (C) zero-pair, ramp   : pack_pair(a, enc(0)) — partner-content isolation
//   (D) plain, DC-vector  : v ≈ M constant — coefficient-concentration probe
//   (E) paired, DC-vector : pack of two DC vectors
//   (F) plain + conj-proj : bts.apply(ct_a), then (r + conj(r))·0.5 — the
//                           unpack's real-projection applied to a PLAIN boot
// All outputs are decoded to COMPLEX slots; each row reports the real-lane
// error (max|e|, cos) AND the imaginary lane (max|imag|, rms(imag)).
// set_scale placement mirrors bert_ln2_l2.cu:158-195 faithfully.
//
// Integrity: report whatever the imag lane shows — the hypothesis predicts
// imag(A) ≫ imag(B/C/F); if not observed, that refutes the mechanism.

#include "bts_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "complex_pairing.cuh"
#include "phantom.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {

namespace {

struct Stats {
    double max_err  = 0.0;   // real lane vs reference
    double cos      = 0.0;
    double dec_min  = 0.0;
    double dec_max  = 0.0;
    double max_imag = 0.0;   // imaginary lane
    double rms_imag = 0.0;
    bool   finite   = true;
};

// dec: complex decode of the output (already ×0.5 where the path yields 2v).
Stats compare(const std::vector<std::complex<double>>& dec,
              const std::vector<double>& ref, std::size_t n) {
    Stats s;
    double dot = 0, nx = 0, ny = 0, imag_sq = 0;
    s.dec_min = dec[0].real();
    s.dec_max = dec[0].real();
    for (std::size_t i = 0; i < n; ++i) {
        const double re = dec[i].real();
        const double im = dec[i].imag();
        if (!std::isfinite(re) || !std::isfinite(im)) s.finite = false;
        s.max_err  = std::max(s.max_err, std::abs(re - ref[i]));
        s.dec_min  = std::min(s.dec_min, re);
        s.dec_max  = std::max(s.dec_max, re);
        s.max_imag = std::max(s.max_imag, std::abs(im));
        imag_sq   += im * im;
        dot += re * ref[i];
        nx  += re * re;
        ny  += ref[i] * ref[i];
    }
    s.cos      = (nx > 0 && ny > 0) ? dot / (std::sqrt(nx) * std::sqrt(ny)) : 0.0;
    s.rms_imag = std::sqrt(imag_sq / static_cast<double>(n));
    return s;
}

void print_row(double M, const std::string& path, const Stats& s,
               double rel_tol_frac) {
    // Verdict is on the REAL lane only (imag columns are the new measurement).
    const bool ok = s.finite && s.cos >= 0.999 && s.max_err <= rel_tol_frac * std::max(M, 1.0);
    std::cout << "  " << std::setw(5) << std::fixed << std::setprecision(0) << M
              << "  " << std::setw(21) << std::left << path << std::right
              << "  max|e|=" << std::scientific << std::setprecision(3) << s.max_err
              << "  cos=" << std::fixed << std::setprecision(6) << s.cos
              << "  max|im|=" << std::scientific << std::setprecision(3) << s.max_imag
              << "  rms(im)=" << s.rms_imag
              << "  " << (s.finite ? "" : "NONFINITE ")
              << (ok ? "OK" : "GARBAGE") << "\n";
}

void dump_samples(const std::string& tag,
                  const std::vector<std::complex<double>>& dec,
                  const std::vector<double>& ref,
                  const std::vector<std::size_t>& idx) {
    std::cout << "    " << tag << ":\n";
    for (std::size_t i : idx) {
        std::cout << "      slot " << std::setw(5) << i
                  << "  expected=" << std::setw(12) << std::scientific
                  << std::setprecision(4) << ref[i]
                  << "  re=" << std::setw(12) << dec[i].real()
                  << "  err=" << std::setw(12) << dec[i].real() - ref[i]
                  << "  im=" << std::setw(12) << dec[i].imag() << "\n";
    }
}

}  // namespace

bool run_flb_range_probe() {
    std::cout << "================================================================\n"
              << "  flb-range-probe — plain vs paired BTS: range + imaginary lane\n"
              << "  boundary_K=" << BtsParams::default_preset().boundary_K
              << " (documented bound)   q0/scale = 2^(51-46) = 32\n"
              << "================================================================\n";

    CkksContext ctx(CkksParams::default_preset());
    const std::size_t slots = ctx.slot_count();
    const double      scale = ctx.params().scale;

    std::cout << "[flb-probe] constructing Bts (heavy setup)...\n";
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();   // mirror the bert cascade context setup

    // Encrypt v (length slots) at canonical scale, then mod-switch to L=1 —
    // the LN2 u-BTS entry point (u enters bts.apply at L=1, scale canonical).
    auto encrypt_L1 = [&](const std::vector<double>& v) {
        PhantomPlaintext  pt;
        PhantomCiphertext ct;
        ctx.encoder().encode(ctx.context(), v, scale, pt);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
        while (ct.coeff_modulus_size() > 1) {
            mod_switch_to_next_inplace(ctx.context(), ct);
        }
        return ct;
    };

    // Complex decode — both lanes of every slot.
    auto decrypt_c = [&](const PhantomCiphertext& ct) {
        PhantomPlaintext pt;
        std::vector<std::complex<double>> out;
        ctx.secret_key().decrypt(ctx.context(), ct, pt);
        ctx.encoder().decode(ctx.context(), pt, out);
        return out;
    };

    // Deterministic vectors, max|v| ≈ M (spread-spectrum after the canonical
    // embedding's slot permutation). v_a mean-centered ramp; v_b sine.
    auto make_va = [&](double M) {
        std::vector<double> v(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            v[i] = M * (-1.0 + 2.0 * static_cast<double>(i)
                                  / static_cast<double>(slots - 1));
        }
        return v;
    };
    auto make_vb = [&](double M) {
        std::vector<double> v(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            v[i] = M * std::sin(2.0 * M_PI * 7.0 * static_cast<double>(i)
                                    / static_cast<double>(slots) + 0.5);
        }
        return v;
    };
    // DC-heavy vector — BERT outlier-dim proxy (near-constant across slots).
    auto make_dc = [&](double M, double phase) {
        std::vector<double> v(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            v[i] = M * (0.95 + 0.05 * std::sin(2.0 * M_PI * 3.0
                        * static_cast<double>(i) / static_cast<double>(slots)
                        + phase));
        }
        return v;
    };

    const std::vector<double> Ms = {5.0, 20.0, 50.0, 116.0, 150.0};
    const std::vector<std::size_t> sample_idx = {0, 5461, 10922, 16384, 21845, 32767};
    constexpr double kRelTol = 1e-2;   // verdict: max|e| ≤ 1e-2·M and cos ≥ 0.999

    std::cout << "\n  columns: real lane (max|e|, cos vs reference) + imaginary "
                 "lane (max|im|, rms(im)).\n"
                 "  outputs of paired paths compared AFTER the unpack ×2 is "
                 "divided out (complex value ×0.5).\n"
                 "  'pre-BTS rt' = encrypt→L=1→decrypt round-trip WITHOUT "
                 "bootstrap (noise floor for both lanes).\n\n";

    for (double M : Ms) {
        const auto v_a  = make_va(M);
        const auto v_b  = make_vb(M);
        const auto v_da = make_dc(M, 0.25);
        const auto v_db = make_dc(M, 2.25);
        const std::vector<double> v_zero(slots, 0.0);

        // ── pre-BTS representation + imag noise floor at L=1 (no bootstrap) ─
        {
            const auto rt = decrypt_c(encrypt_L1(v_a));
            const Stats s = compare(rt, v_a, slots);
            std::cout << "  M=" << std::fixed << std::setprecision(0) << M
                      << "  pre-BTS rt @L=1 (ramp):  max|e|=" << std::scientific
                      << std::setprecision(3) << s.max_err
                      << "   max|im|=" << s.max_imag
                      << "   rms(im)=" << s.rms_imag << "\n";
        }

        // ── (A) plain real bootstrap, ramp ──────────────────────────────────
        {
            PhantomCiphertext ct_a = encrypt_L1(v_a);
            auto t0 = std::chrono::system_clock::now();
            PhantomCiphertext r = bts.apply(ct_a);
            const double dt = std::chrono::duration<double>(
                                  std::chrono::system_clock::now() - t0).count();
            r.set_scale(scale);                      // ln2 plain path: set_scale after apply
            const auto dec = decrypt_c(r);
            const Stats s = compare(dec, v_a, slots);
            print_row(M, "A plain ramp", s, kRelTol);
            if (M == 116.0) dump_samples("A plain (re/im vs v_a)", dec, v_a, sample_idx);
            if (M == Ms.front()) {
                std::cout << "    (boot latency ~" << std::fixed
                          << std::setprecision(1) << dt << " s per apply)\n";
            }
        }

        // ── (B) paired bootstrap, ramp: z = a + i·b ─────────────────────────
        {
            PhantomCiphertext ct_a = encrypt_L1(v_a);
            PhantomCiphertext ct_b = encrypt_L1(v_b);
            PhantomCiphertext z = primitives::pack_pair(ctx, ct_a, ct_b);
            z.set_scale(scale);                      // mirror bert_ln2_l2.cu:168
            z = bts.apply(z);
            z.set_scale(scale);                      // mirror bert_ln2_l2.cu:170
            PhantomCiphertext oa, ob;
            primitives::unpack_pair(ctx, z, bts.galois_keys(), oa, ob);
            oa.set_scale(scale);                     // mirror bert_ln2_l2.cu:176
            ob.set_scale(scale);
            auto dec_a = decrypt_c(oa);
            auto dec_b = decrypt_c(ob);
            for (auto& x : dec_a) x *= 0.5;          // unpack yields 2a / 2b
            for (auto& x : dec_b) x *= 0.5;
            const Stats sa = compare(dec_a, v_a, slots);
            const Stats sb = compare(dec_b, v_b, slots);
            print_row(M, "B paired ramp (a-ch)", sa, kRelTol);
            print_row(M, "B paired ramp (b-ch)", sb, kRelTol);
            if (M == 116.0) dump_samples("B paired a-ch (re/im, dec/2 vs v_a)",
                                         dec_a, v_a, sample_idx);
        }

        // ── (C) paired with an all-zero partner, ramp ───────────────────────
        {
            PhantomCiphertext ct_a = encrypt_L1(v_a);
            PhantomCiphertext ct_0 = encrypt_L1(v_zero);
            PhantomCiphertext z = primitives::pack_pair(ctx, ct_a, ct_0);
            z.set_scale(scale);
            z = bts.apply(z);
            z.set_scale(scale);
            PhantomCiphertext oa, ob;
            primitives::unpack_pair(ctx, z, bts.galois_keys(), oa, ob);
            oa.set_scale(scale);
            ob.set_scale(scale);
            auto dec_a = decrypt_c(oa);
            auto dec_b = decrypt_c(ob);
            for (auto& x : dec_a) x *= 0.5;
            for (auto& x : dec_b) x *= 0.5;
            const Stats sa = compare(dec_a, v_a, slots);
            double zero_max = 0.0;
            for (std::size_t i = 0; i < slots; ++i)
                zero_max = std::max(zero_max, std::abs(dec_b[i]));
            print_row(M, "C zero-partner (a-ch)", sa, kRelTol);
            std::cout << "    C zero channel: max|dec/2| = " << std::scientific
                      << std::setprecision(3) << zero_max << "\n";
        }

        // ── (D) plain real bootstrap, DC-heavy vector ───────────────────────
        {
            PhantomCiphertext ct = encrypt_L1(v_da);
            PhantomCiphertext r = bts.apply(ct);
            r.set_scale(scale);
            const auto dec = decrypt_c(r);
            const Stats s = compare(dec, v_da, slots);
            print_row(M, "D plain DC", s, kRelTol);
        }

        // ── (E) paired bootstrap, DC-heavy pair ─────────────────────────────
        {
            PhantomCiphertext ct_a = encrypt_L1(v_da);
            PhantomCiphertext ct_b = encrypt_L1(v_db);
            PhantomCiphertext z = primitives::pack_pair(ctx, ct_a, ct_b);
            z.set_scale(scale);
            z = bts.apply(z);
            z.set_scale(scale);
            PhantomCiphertext oa, ob;
            primitives::unpack_pair(ctx, z, bts.galois_keys(), oa, ob);
            oa.set_scale(scale);
            ob.set_scale(scale);
            auto dec_a = decrypt_c(oa);
            for (auto& x : dec_a) x *= 0.5;
            const Stats sa = compare(dec_a, v_da, slots);
            print_row(M, "E paired DC (a-ch)", sa, kRelTol);
        }

        // ── (F) plain boot + explicit conjugate real-projection ─────────────
        // The unpack's projection applied to a PLAIN boot: r' = (r + conj(r))·0.5.
        // conj is the same Galois op unpack_pair uses (complex_conjugate with
        // Bts::galois_keys()); ×0.5 via multiply_by_half_inplace (costs one
        // level — plenty available post-boot).
        {
            PhantomCiphertext ct_a = encrypt_L1(v_a);
            PhantomCiphertext r = bts.apply(ct_a);
            r.set_scale(scale);
            PhantomCiphertext conj =
                complex_conjugate(ctx.context(), r, bts.galois_keys());
            add_inplace(ctx.context(), r, conj);     // 2·Re(boot_out)
            primitives::multiply_by_half_inplace(ctx, r);
            const auto dec = decrypt_c(r);
            const Stats s = compare(dec, v_a, slots);
            print_row(M, "F plain+conj-proj", s, kRelTol);
            if (M == 116.0) dump_samples("F plain+conj-proj (re/im vs v_a)",
                                         dec, v_a, sample_idx);
        }
        std::cout << "\n";
    }

    std::cout << "[flb-probe] diagnostic complete (always exits PASS; read the "
                 "table, not the exit code)\n";
    return true;
}

}  // namespace obelisk

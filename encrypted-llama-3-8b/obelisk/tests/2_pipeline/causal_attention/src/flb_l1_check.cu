// --flb-l1 — Free-Lane-Bootstrapping L1-input pairing gate (see flb_l1_check.cuh).
//
// The new L1-input paired path in boot_tensor (causal_attention.cu) lets the
// POST-SM (probs@L1) and BOUNDARY (post_res1@L1) hidden-wide boots PAIR (2 real
// cts → 1 complex boot) instead of falling back to the slow per-ct boot. Because
// the L1 input has no level to pre-×0.5, the ×2 from unpack_pair is absorbed by a
// POST-boot ×0.5 (multiply_by_half on the refreshed ceiling ct: L16→L15), keeping
// the output at CANONICAL scale (what sm_v / rmsnorm expect) at L15.
//
// This gate boots a small even-count set of L1 cts through the public
// boot_tensor_to_ceiling with OBELISK_BTS_PAIRED=1 and checks:
//   (1) paired-L1 vs plaintext           cosine ≥ 0.999   (boot ≈ identity)
//   (2) paired-L1 vs unpaired per-ct boot cosine ≥ 0.999   (same numerics, 2× faster)
//   (3) output level == ceiling − 1       (post-boot ×0.5 spent exactly one level)
//   (4) output scale == canonical
// plus an L2-input control that must still take the UNCHANGED L≥2 paired path:
//   (5) paired-L2 vs plaintext            cosine ≥ 0.999
//   (6) output level == ceiling           (pre-×0.5 path, no extra level spent)

#include "flb_l1_check.cuh"

#include "causal_attention.cuh"   // obelisk::pipeline::boot_tensor_to_ceiling
#include "bts.cuh"                // obelisk::Bts
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"              // obelisk::Tensor
#include "phantom.h"              // mod_switch_to_next_inplace

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// cosine over the real lane of a set of decoded ciphertexts vs the plaintext refs.
double cosine(const std::vector<std::vector<double>>& got,
              const std::vector<std::vector<double>>& ref, std::size_t slots) {
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t k = 0; k < ref.size(); ++k)
        for (std::size_t i = 0; i < slots; ++i) {
            dot += got[k][i] * ref[k][i];
            ng  += got[k][i] * got[k][i];
            nr  += ref[k][i] * ref[k][i];
        }
    return (ng > 0.0 && nr > 0.0) ? dot / (std::sqrt(ng) * std::sqrt(nr)) : 0.0;
}

}  // namespace

bool run_flb_l1_check() {
    // Enable FLB pairing BEFORE the first bts_paired_enabled() (cached static).
    setenv("OBELISK_BTS_PAIRED", "1", /*overwrite=*/1);

    std::cout << "================================================================\n"
              << "  flb-l1 — L1-input FLB pairing for boot_tensor (POST-SM/BOUNDARY)\n"
              << "================================================================\n";

    CkksContext ctx(CkksParams::default_preset());
    const std::size_t slots = ctx.slot_count();
    const double      scale = ctx.params().scale;

    std::cout << "[flb-l1] constructing Bts (heavy setup)...\n";
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();   // mirror the cascade context setup

    // ── Deterministic, distinct, small-magnitude reference vectors (|v| ≲ 1,
    //    like post-softmax probs / normed residuals). Even count so it pairs. ──
    const std::size_t N = 4;
    std::vector<std::vector<double>> refs(N, std::vector<double>(slots));
    for (std::size_t k = 0; k < N; ++k)
        for (std::size_t i = 0; i < slots; ++i)
            refs[k][i] = 0.6 * std::sin(2.0 * M_PI * (k + 1.0)
                             * static_cast<double>(i) / static_cast<double>(slots)
                             + 0.3 * (k + 1.0))
                       + 0.2 * std::cos(2.0 * M_PI * (2.0 * k + 1.0)
                             * static_cast<double>(i) / static_cast<double>(slots));

    // Encrypt refs[k] at canonical scale, then modswitch down to target level L.
    auto encrypt_at_L = [&](const std::vector<double>& v, std::size_t L) {
        PhantomPlaintext  pt;
        PhantomCiphertext ct;
        ctx.encoder().encode(ctx.context(), v, scale, pt);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
        while (ct.coeff_modulus_size() > L) mod_switch_to_next_inplace(ctx.context(), ct);
        return ct;
    };
    auto decode_real = [&](const PhantomCiphertext& ct) {
        PhantomPlaintext pt;
        std::vector<std::complex<double>> c;
        ctx.secret_key().decrypt(ctx.context(), ct, pt);
        ctx.encoder().decode(ctx.context(), pt, c);
        std::vector<double> out(slots);
        for (std::size_t i = 0; i < slots; ++i) out[i] = c[i].real();
        return out;
    };

    // ── Unpaired per-ct boot of the SAME L1 cts (numeric reference) ─────────
    std::size_t ceil_L = 0;
    std::vector<std::vector<double>> dec_unpaired(N);
    for (std::size_t k = 0; k < N; ++k) {
        PhantomCiphertext ct = encrypt_at_L(refs[k], 1);
        PhantomCiphertext r  = bts.apply(ct);
        r.set_scale(scale);
        ceil_L = r.coeff_modulus_size();           // boot ceiling (same for all)
        dec_unpaired[k] = decode_real(r);
    }
    std::cout << "[flb-l1] boot ceiling L = " << ceil_L << "\n";

    // ── PAIRED L1 path via the public wrapper (OBELISK_BTS_PAIRED=1) ────────
    Tensor X_l1(N);
    for (std::size_t k = 0; k < N; ++k) X_l1[k] = encrypt_at_L(refs[k], 1);
    obelisk::pipeline::boot_tensor_to_ceiling(ctx, bts, X_l1);
    const std::size_t l1_out_L     = X_l1[0].coeff_modulus_size();
    const double      l1_out_scale = X_l1[0].scale();
    std::vector<std::vector<double>> dec_paired_l1(N);
    for (std::size_t k = 0; k < N; ++k) dec_paired_l1[k] = decode_real(X_l1[k]);

    // ── L2 control: must take the UNCHANGED L≥2 paired path ─────────────────
    Tensor X_l2(N);
    for (std::size_t k = 0; k < N; ++k) X_l2[k] = encrypt_at_L(refs[k], 2);
    obelisk::pipeline::boot_tensor_to_ceiling(ctx, bts, X_l2);
    const std::size_t l2_out_L = X_l2[0].coeff_modulus_size();
    std::vector<std::vector<double>> dec_paired_l2(N);
    for (std::size_t k = 0; k < N; ++k) dec_paired_l2[k] = decode_real(X_l2[k]);

    // ── Metrics ─────────────────────────────────────────────────────────────
    const double cos_l1_plain = cosine(dec_paired_l1, refs,         slots);
    const double cos_l1_unpr  = cosine(dec_paired_l1, dec_unpaired, slots);
    const double cos_unpr_pl  = cosine(dec_unpaired,  refs,         slots);
    const double cos_l2_plain = cosine(dec_paired_l2, refs,         slots);

    std::cout << std::fixed << std::setprecision(6)
              << "\n  paired-L1 output:  L=" << l1_out_L
              << "  scale/canon=" << std::setprecision(3) << (l1_out_scale / scale)
              << std::setprecision(6) << "\n"
              << "  cos(paired-L1 , plaintext)  = " << cos_l1_plain << "\n"
              << "  cos(paired-L1 , unpaired)   = " << cos_l1_unpr  << "\n"
              << "  cos(unpaired  , plaintext)  = " << cos_unpr_pl  << "\n"
              << "\n  paired-L2 output:  L=" << l2_out_L << "  (L≥2 path, unchanged)\n"
              << "  cos(paired-L2 , plaintext)  = " << cos_l2_plain << "\n\n";

    bool ok = true;
    auto gate = [&](const std::string& name, bool cond) {
        std::cout << "  [" << (cond ? "PASS" : "FAIL") << "] " << name << "\n";
        ok &= cond;
    };
    gate("L1-paired output level == ceiling-1 (post-boot ×0.5)",
         ceil_L >= 1 && l1_out_L == ceil_L - 1);
    gate("L1-paired output scale == canonical", std::abs(l1_out_scale / scale - 1.0) < 1e-9);
    gate("cos(paired-L1, plaintext) >= 0.999",  cos_l1_plain >= 0.999);
    gate("cos(paired-L1, unpaired)  >= 0.999",  cos_l1_unpr  >= 0.999);
    gate("L2-paired output level == ceiling (L>=2 path intact)", l2_out_L == ceil_L);
    gate("cos(paired-L2, plaintext) >= 0.999",  cos_l2_plain >= 0.999);

    std::cout << "\n[flb-l1] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace obelisk

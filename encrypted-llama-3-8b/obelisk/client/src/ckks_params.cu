#include "ckks_params.cuh"

#include <cmath>
#include <cstdlib>   // std::getenv, std::atoi (decoder schedule knob), std::abort
#include <iostream>
#include <string>

namespace obelisk {

CkksParams CkksParams::test_minimal() {
    return CkksParams{
        /*poly_modulus_degree=*/ 1u << 15,           // N = 32768 → 16384 CKKS slots
        /*coeff_modulus_bits=*/ {60, 40, 40, 60},    // 4 primes, ~2 levels of multiplication budget
        /*scale=*/              static_cast<double>(1ULL << 40),
        /*sparse_slots=*/             0,             // not needed
        /*secret_key_hamming_weight=*/ 0,            // phantom default
        /*special_modulus_size=*/     0,             // phantom default (= 1)
    };
}

CkksParams CkksParams::default_preset() {
    // OBELISK's default CKKS preset (bootstrap-capable), sized for full
    // transformer-layer inference:
    //   logN = 16, logn = 15, sparse_slots = 1 << 15,
    //   logp = 46, logq = 51, log_special_prime = 58,
    //   remaining_level = 15, boot_level = 14, total_level = 29,
    //   secret_key_hamming_weight = 192 (SSE=0 only; SSE, the default, draws the
    //   main secret with weight 4096 and an ephemeral one with weight 64),
    //   special_modulus_size (α) = 5.
    // Coeff chain = [logq] + [logp] x remaining + [logq] x boot + [special] x α
    //             = 1 + 15 + 14 + 5 = 35 primes.
    constexpr int logp                = 46;
    constexpr int logq                = 51;
    constexpr int log_special_prime   = 58;
    constexpr int boot_level          = 14;

    // --- α-L sweep (BTS cost study) -----------------------------------------
    // OBELISK_SWEEP_ALPHA overrides the special-modulus count α; the value of
    // OBELISK_SWEEP_REMAINING overrides remaining_level (= L-1) with boot_level
    // held at 14, so total_level = remaining + 14 varies with L. BOTH UNSET =
    // deployed default (α=5, remaining=15, total_level=29) → byte-identical.
    int remaining_level    = 15;
    if (const char* e = std::getenv("OBELISK_SWEEP_REMAINING")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 24) remaining_level = v;   // L-1; L can dip below 13 for the full BTS-cost frontier
    }
    int num_special_primes = 5;
    if (const char* e = std::getenv("OBELISK_SWEEP_ALPHA")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 20) num_special_primes = v;
    }

    std::vector<int> bits;
    bits.reserve(1 + remaining_level + boot_level + num_special_primes);
    bits.push_back(logq);
    for (int i = 0; i < remaining_level;    ++i) bits.push_back(logp);
    for (int i = 0; i < boot_level;         ++i) bits.push_back(logq);
    for (int i = 0; i < num_special_primes; ++i) bits.push_back(log_special_prime);

    // OBELISK_SSE=1 (sparse-secret encapsulation): the main secret has Hamming
    // weight kSseMainHammingWeight (4096) and the bootstrap raises the modulus under
    // an ephemeral sparse secret (Hamming weight 64) reached only through the key
    // switches set up in bts.cu. Unset = the sparse main secret, Hamming weight 192.
    // Key generation and every later step must use the same setting.
    //
    // Why 4096 and not dense: with the encryption mask drawn uniformly, rescale and
    // key-switch rounding adds r1*s to every result, so the noise grows with the
    // secret's weight. Bootstrap round-trip rms error (ephemeral h = 64): 3.4e-6 at
    // h = 192, 4.2e-6 at 512, 1.1e-5 at 4096, 1.4e-5 at 16384, 2.9e-5 dense. The
    // lattice estimator at log QP = 1745 gives 128.20 / 130.13 bits (MATZOV /
    // BDGL16) at h = 4096, against 128.22 for the dense secret.
    const bool sse = sse_enabled();

    return CkksParams{
        /*poly_modulus_degree=*/ 1u << 16,
        /*coeff_modulus_bits=*/ std::move(bits),
        /*scale=*/              std::pow(2.0, logp),
        /*sparse_slots=*/        std::size_t(1) << 15,
        /*secret_key_hamming_weight=*/ sse ? static_cast<int>(kSseMainHammingWeight) : 192,
        /*special_modulus_size=*/ std::size_t(num_special_primes),
    };
}

CkksParams CkksParams::decoder_preset() {
    // Decoder chain: one prime moves from bootstrapping to compute, so the chain
    // stays 35 primes long (total_level = 29, as in default_preset) and the
    // vendored Bootstrapper precompute, which assumes that layout, stays valid.
    //   remaining_level = 16 (was 15), boot_level = 13 (was 14), total_level = 29,
    //   Coeff chain = [logq] + [logp] x 16 + [logq] x 13 + [special] x 5
    //               = 1 + 16 + 13 + 5 = 35 primes (SAME count as default_preset).
    // The extra compute level carries the causal attention, whose RoPE takes one
    // level more than the BERT attention (schedule of Appendix I). Bootstrapping
    // keeps one prime less for its modular reduction (boot_level = 13).
    // Pair with BtsParams::default_preset() (total_level = 29).
    constexpr int logp                = 46;
    constexpr int logq                = 51;
    constexpr int log_special_prime   = 58;
    constexpr int num_special_primes  = 5;
    // The decoder_layer schedule experiment (R1/R2) needs the compute↔boot split
    // configurable: OBELISK_DECODER_REMAINING re-allocates further (remaining +
    // boot ALWAYS = 29 so total_level and chain length 35 are INVARIANT — the
    // boot precompute stays valid; only the logp/logq split shifts). Default 16
    // (the validated causal_attention config). Higher remaining ⇒ lower boot_level
    // ⇒ verify boot accuracy (self-test) before use.
    int remaining_level = 16;
    if (const char* e = std::getenv("OBELISK_DECODER_REMAINING")) {
        const int v = std::atoi(e);
        if (v >= 12 && v <= 20) remaining_level = v;
    }
    const int boot_level = 29 - remaining_level;   // total_level = 29 INVARIANT

    std::vector<int> bits;
    bits.reserve(1 + remaining_level + boot_level + num_special_primes);
    bits.push_back(logq);
    for (int i = 0; i < remaining_level;    ++i) bits.push_back(logp);
    for (int i = 0; i < boot_level;         ++i) bits.push_back(logq);
    for (int i = 0; i < num_special_primes; ++i) bits.push_back(log_special_prime);

    // OBELISK_SSE=1: the same main secret as default_preset() (Hamming weight
    // kSseMainHammingWeight); this chain is 1 + 16 + 13 + 5 primes, log QP = 1740
    // at the default split (enforce_security_bound allows up to 1745). A smaller
    // OBELISK_DECODER_REMAINING lengthens the chain by 5 bits per step and is refused
    // under SSE. Unset = Hamming weight 192.
    const bool sse = sse_enabled();

    return CkksParams{
        /*poly_modulus_degree=*/ 1u << 16,
        /*coeff_modulus_bits=*/ std::move(bits),
        /*scale=*/              std::pow(2.0, logp),
        /*sparse_slots=*/        std::size_t(1) << 15,
        /*secret_key_hamming_weight=*/ sse ? static_cast<int>(kSseMainHammingWeight) : 192,
        /*special_modulus_size=*/ std::size_t(num_special_primes),
    };
}

bool sse_enabled() {
    const char* e = std::getenv("OBELISK_SSE");
    return e != nullptr && e[0] != '\0' && std::string(e) != "0";
}

int log_qp_bits(const CkksParams& p) {
    int bits = 0;
    for (int b : p.coeff_modulus_bits) bits += b;
    return bits;
}

void enforce_security_bound(const CkksParams& p) {
    // Lattice-estimator figures for N = 2^16.
    constexpr std::size_t kN16           = std::size_t(1) << 16;
    constexpr int         kMaxLogQpDense = 1745;   // 128.2 bits, dense ternary secret
    if (p.poly_modulus_degree != kN16) return;
    const int log_qp = log_qp_bits(p);
    // Hamming weight 0 (dense) or >= kSseMainHammingWeight (the SSE main secret): both
    // reach 128.2 bits at log QP = 1745 and fewer on a longer chain.
    if (p.secret_key_hamming_weight == 0 ||
        p.secret_key_hamming_weight >= static_cast<int>(kSseMainHammingWeight)) {
        if (log_qp > kMaxLogQpDense) {
            std::cerr << "[obelisk] refusing the CKKS parameters: log QP = " << log_qp
                      << " bits exceeds " << kMaxLogQpDense << " at N = 2^16.\n"
                      << "          With the SSE main secret (Hamming weight " << p.secret_key_hamming_weight
                      << ") the lattice estimator gives\n"
                      << "          128.2 bits at log QP = " << kMaxLogQpDense
                      << "; a longer chain falls below 128 bits.\n"
                      << "          Shorten the chain (check any environment override of the levels).\n";
            std::abort();
        }
        return;
    }
    static bool warned = false;
    if (warned) return;
    warned = true;
    std::cerr << "[obelisk] warning: sparse main secret (Hamming weight " << p.secret_key_hamming_weight
              << ") without sparse-secret encapsulation is below 128 bits at log QP = "
              << kMaxLogQpDense << " by the lattice estimator"
              << (log_qp > kMaxLogQpDense ? ", and fewer for this longer chain (log QP = " +
                                                std::to_string(log_qp) + ")"
                                          : std::string(" (this chain: log QP = ") +
                                                std::to_string(log_qp) + ")")
              << ". SSE=1 uses a main secret of Hamming weight " << kSseMainHammingWeight << ": 128.2 bits.\n";
}

}  // namespace obelisk

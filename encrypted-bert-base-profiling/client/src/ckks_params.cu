#include "ckks_params.cuh"

#include <cmath>
#include <cstdlib>   // std::getenv, std::abort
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

    // Budget switches for the timing ladder (README.md). OBELISK_SWEEP_REMAINING
    // sets remaining_level (= L - 1) with boot_level held at 14, so total_level =
    // remaining + 14; OBELISK_SWEEP_ALPHA sets the special-prime count alpha. Both
    // unset (the default) keep remaining 15, alpha 5. Key generation, input
    // encryption, every step and every decryption must use the same values, and
    // BtsParams::default_preset() follows OBELISK_SWEEP_REMAINING. Every chain still
    // passes enforce_security_bound (with SSE=1 a chain above log QP = 1745 is
    // refused); the (4,21,1) budget is remaining 20, alpha 1: log QP = 1743.
    int remaining_level = 15;
    if (const char* e = std::getenv("OBELISK_SWEEP_REMAINING")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 24) remaining_level = v;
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
    // an ephemeral sparse secret reached only through the key switches the client
    // makes (Bts::generate_keys). SSE=0: a sparse main secret of Hamming
    // weight 192. Key generation and every later step must use the same setting.
    //
    // Why 4096 and not dense: rescale and
    // key-switch rounding adds r1*s to every result, so the noise grows with the
    // secret's weight. Bootstrap round-trip rms error (ephemeral h = 64): 3.4e-6 at
    // h = 192, 4.2e-6 at 512, 1.1e-5 at 4096, 1.4e-5 at 16384, 2.9e-5 dense. The
    // lattice estimator at log QP = 1745 gives 128.20 / 130.13 bits
    // (MATZOV / BDGL16) at h = 4096, against 128.22 for the dense secret.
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
    return e == nullptr || std::string(e) != "0";
}

int log_qp_bits(const CkksParams& p) {
    int bits = 0;
    for (int b : p.coeff_modulus_bits) bits += b;
    return bits;
}

void enforce_security_bound(const CkksParams& p) {
    // Lattice-estimator figures for N = 2^16 (Appendix A of the paper).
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

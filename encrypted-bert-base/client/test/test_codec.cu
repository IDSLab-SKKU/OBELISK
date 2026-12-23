// client/test/test_codec.cu — encrypt_tensor / decrypt_tensor roundtrip.
//
// Calls the src codec functions and verifies decrypt(encrypt(X)) ≈ X.
// No packing logic here — the slot mapping lives in codec.cu only.
//
// CkksParams::test_minimal() (N = 2^15 → 16384 slots, no bootstrap) keeps the
// runtime in seconds; batch × seq fills the slot count exactly (128 × 128),
// hidden = 8 ct (packing is identical per-ct, 8 columns prove what 768 would).
// Gate: max|diff| ≤ 1e-6 (CKKS noise at scale 2^40 is ~1e-9; margin without
// hiding real bugs).
//
// Exit 0 = PASS, 1 = FAIL.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr std::size_t kBatch  = 128;
    constexpr std::size_t kSeq    = 128;   // 128*128 = 16384 = full slot count
    constexpr std::size_t kHidden = 8;
    constexpr double      kTol    = 1e-6;

    obelisk::CkksContext ctx(obelisk::CkksParams::test_minimal());

    // Deterministic plaintext in ~[-1, 1].
    std::vector<double> X(kBatch * kSeq * kHidden);
    for (std::size_t i = 0; i < X.size(); ++i) {
        X[i] = ((static_cast<double>(i * 2654435761u % 100003)) / 50001.5) - 1.0;
    }

    const obelisk::Tensor cts = obelisk::encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
    const auto Y = obelisk::decrypt_tensor(ctx, cts, kBatch, kSeq);

    if (cts.size() != kHidden || Y.size() != X.size()) {
        std::fprintf(stderr, "[test_codec] FAIL — shape mismatch\n");
        return 1;
    }
    double max_diff = 0.0;
    for (std::size_t i = 0; i < X.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(X[i] - Y[i]));
    }
    std::printf("[test_codec] roundtrip max|diff| = %.3e (tol %.0e)\n", max_diff, kTol);
    if (max_diff > kTol) {
        std::fprintf(stderr, "[test_codec] FAIL — roundtrip exceeds tolerance\n");
        return 1;
    }
    std::printf("[test_codec] PASS\n");
    return 0;
}

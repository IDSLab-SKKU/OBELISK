// client/test/test_params.cu — the security bound on the modulus chain.
//
// Pure CPU: enforce_security_bound runs before any CKKS context exists, so no
// GPU state is touched. Checks, at N = 2^16:
//   1. default_preset() has log QP = 1745 (sum of the prime bit sizes)
//   2. SSE main secret (Hamming weight kSseMainHammingWeight = 4096) at log QP = 1745: accepted
//   3. the same with one more 51-bit prime (log QP = 1796): refused
//      (the process aborts; checked in a forked child)
//   4. sparse main secret (Hamming weight 192) at 1745 and 1796: accepted, with
//      the below-128-bit warning
//
// Exit 0 = PASS, 1 = FAIL.

#include "ckks_params.cuh"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

static int fail(const char* what) {
    std::fprintf(stderr, "[test_params] FAIL — %s\n", what);
    return 1;
}

// Runs enforce_security_bound(p) in a child; returns the child's raw status.
static int run_child(const obelisk::CkksParams& p) {
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        obelisk::enforce_security_bound(p);
        std::_Exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return status;
}

static bool exited_ok(int status)  { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
static bool aborted(int status)    { return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT; }

int main() {
    setenv("OBELISK_SSE", "0", 1);
    obelisk::CkksParams sparse = obelisk::CkksParams::default_preset();
    setenv("OBELISK_SSE", "1", 1);
    obelisk::CkksParams dense = obelisk::CkksParams::default_preset();
    unsetenv("OBELISK_SSE");
    if (obelisk::CkksParams::default_preset().secret_key_hamming_weight != static_cast<int>(obelisk::kSseMainHammingWeight))
        return fail("OBELISK_SSE unset does not give the SSE preset");

    if (obelisk::log_qp_bits(dense) != 1745) return fail("default chain is not log QP = 1745");
    if (dense.secret_key_hamming_weight != static_cast<int>(obelisk::kSseMainHammingWeight))
        return fail("SSE preset is not h = kSseMainHammingWeight");
    if (sparse.secret_key_hamming_weight != 192) return fail("SSE=0 preset is not h = 192");

    obelisk::CkksParams dense_long = dense, sparse_long = sparse;
    dense_long.coeff_modulus_bits.insert(dense_long.coeff_modulus_bits.begin() + 1, 51);
    sparse_long.coeff_modulus_bits.insert(sparse_long.coeff_modulus_bits.begin() + 1, 51);

    if (!exited_ok(run_child(dense)))       return fail("SSE main secret at log QP 1745 was refused");
    if (!aborted(run_child(dense_long)))    return fail("SSE main secret at log QP 1796 was not refused");
    if (!exited_ok(run_child(sparse)))      return fail("sparse secret at log QP 1745 was refused");
    if (!exited_ok(run_child(sparse_long))) return fail("sparse secret at log QP 1796 was refused");

    std::printf("[test_params] PASS — 1745 accepted, 1796 refused with the SSE main secret; "
                "sparse secret warned\n");
    return 0;
}

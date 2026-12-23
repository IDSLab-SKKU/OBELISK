// client/test/test_ct_io.cu — ciphertext serialization gates.
//
// Thin runner over the two sanity checks that ship inside the client library
// (encrypt_inputs.cuh) — logic lives there, this file only sequences them:
//
//   1. run_ct_io_roundtrip_check      — encrypt → save → load → decrypt must
//      match the in-memory decrypt (catches parms_id / byte-order / NTT-state
//      serialization bugs).
//   2. run_ct_io_ctct_roundtrip_check — save→load must also preserve the state
//      needed for downstream ct·ct multiplication, not just decryption.
//
// NOTE: builds a default_preset() context (N = 2^16, 35-prime chain) — needs
// a real GPU and takes noticeably longer than the other client tests. Both
// checks write a temp .ctbin under the current working directory and remove
// it afterwards.
//
// Exit 0 = PASS, 1 = FAIL.

#include "encrypt_inputs.cuh"

#include <cstdio>

int main() {
    if (!obelisk::run_ct_io_roundtrip_check()) {
        std::fprintf(stderr, "[test_ct_io] FAIL — decrypt roundtrip\n");
        return 1;
    }
    if (!obelisk::run_ct_io_ctct_roundtrip_check()) {
        std::fprintf(stderr, "[test_ct_io] FAIL — ct·ct state preservation\n");
        return 1;
    }
    std::printf("[test_ct_io] PASS\n");
    return 0;
}

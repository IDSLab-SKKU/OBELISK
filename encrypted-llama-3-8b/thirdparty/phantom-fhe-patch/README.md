# phantom-fhe-patch/

This project's changes to the vendored Phantom library (`../phantom-fhe/`; three files there are changed in place, see `../README.md`). `CMakeLists.txt` builds the `Phantom` target: a file here at the same relative path as a vendored file replaces it, and all other sources come from `../phantom-fhe/`.

Files replaced or added:

- `include/ckks.h`, `src/ckks.cu`: scale-independent template encoding, so encoded bootstrapping diagonals are reused across scales.
- `include/evaluate.cuh`, `src/evaluate.cu`: evaluation changes and optional instrumentation (operation and Galois-key usage counters, NVTX ranges), each enabled by an environment variable.
- `include/evaluate_int_scalar.cuh`, `src/evaluate_int_scalar.cu`: in-place ciphertext × integer-scalar multiplication.
- `src/eval_key_switch.cu`, `src/ntt/{fntt_2d,intt_2d,ntt_moddown,ntt_modup}.cu`: optional instrumentation hooks (key-switch level and sub-step counters, NTT timing), inert unless enabled.
- `include/secretkey.h`, `src/secretkey.cu`, `src/secretkey_ragged_digit.cu`: key generation when the special-modulus size α does not divide the number of ciphertext primes (a short last digit key instead of a dropped one).
- `src/secretkey_seed_compress.cu`: PRNG-seed compression of the uniform half of evaluation keys.
- `src/secretkey_sse.cu`: sparse-secret encapsulation (`OBELISK_SSE=1`): key switches between the main secret and an ephemeral sparse secret, set up by `obelisk/server/1_blocks/bts`.
- `src/secretkey.cu`: also draws the kept positions of a sparse secret from `std::random_device`, one index at a time.
- `include/phantom.h`: umbrella header.

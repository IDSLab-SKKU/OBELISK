# phantom-fhe (OBELISK port)

CUDA CKKS library. This is a **single tree**: the latest
[encryptorion-lab/phantom-fhe](https://github.com/encryptorion-lab/phantom-fhe)
with the SEAL-compatible API extensions OBELISK needs and our own patches
already folded in (no patch-overlay mechanism — edit this tree directly).

## Provenance

| Layer | Source |
|---|---|
| git base | upstream HEAD `1f4a198` ("Fix #15") |
| fork point | `464ec21` ("Fix bug #8 in apply_galois") — where the preceding fork diverged (HEAD − 30 commits) |
| SEAL-compatible extensions | from the Phantom vendored by [MOAI_GPU](https://github.com/dtc2025ag/MOAI_GPU) (MIT, `../../LICENSE-MOAI`); the API surface the FHE-MP-CNN bootstrap port requires: `params_id`, `create_galois_keys_from_steps`, the `sparse_slots` family, `set_secret_key_hamming_weight`, stream APIs |
| OBELISK patches | `evaluate_int_scalar`, secret-key serialization (`save/load_secret_key`, client side), evaluation-key serialization (`PhantomRelinKey`/`PhantomGaloisKey` `save/load`, `src/secretkey_io.cu`), seed compression, 24 GiB-fit work in evaluate / eval_key_switch, NTT fixes, debug dumps disabled, keygen stream-ordering fix |
| upstream structure | `util/` → `host/` relocation, native `save`/`load` for ciphertext/plaintext/public key, CMake option cleanup |

## Notes

- **Never hardcode `CMAKE_CUDA_ARCHITECTURES`:** this tree respects the
  consumer's setting and defaults to `native`.
- Upstream's `examples/ benchmark/ test/ python/ doc/` were removed: they are
  not maintained against the restored legacy API. Pull them from upstream if
  you need them.
- The legacy include path `util/numth.h` forwards to `host/numth.h` for
  OBELISK's consumers.

## License

GPLv3, as upstream — see `LICENSE`.

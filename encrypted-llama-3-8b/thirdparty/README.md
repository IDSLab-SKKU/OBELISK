# thirdparty/

Two vendored libraries and the files this project changes in them.

| Directory | Contents |
|---|---|
| `phantom-fhe/` | The GPU CKKS library Phantom, as vendored by the public MOAI GPU implementation. Phantom is GPLv3 (`phantom-fhe/LICENSE`); the copy keeps the Microsoft SEAL MIT notice it carries (`phantom-fhe/MIT_LICENSE`), and MOAI's additions are MIT (`../LICENSE-MOAI`). Three files carry this project's changes in place: `src/prng.cu` draws the public part `a` of every RLWE sample uniformly modulo each prime; `src/rns.cu` rounds in rescale under `OBELISK_RESCALE_ROUND=1`; `src/rns_bconv.cu` uses the exact centered conversion in key-switch ModDown under `OBELISK_MODDOWN_EXACT=1`. |
| `phantom-fhe-patch/` | This project's changes to Phantom (see its README). The build compiles `Phantom` from here. |
| `fhe-mp-cnn/` | The RNS-CKKS bootstrapping of Lee et al. (ICML 2022, FHE-MP-CNN), in the CUDA port shipped with the MOAI GPU implementation (MIT, `../LICENSE-MOAI`). Unchanged apart from one comment translated to English (`source/bootstrapping/common/PolyUpdate.cu`). Please cite that paper if you use the bootstrapping. |
| `fhe-mp-cnn-patch/` | This project's changes to that bootstrapping (see its README). |

Override rule: a file under `<lib>-patch/` at the same relative path as a file under `<lib>/` replaces it in the build; every other file is compiled from the vendored tree. Apart from the three Phantom files above, `<lib>-patch/` holds every modification.

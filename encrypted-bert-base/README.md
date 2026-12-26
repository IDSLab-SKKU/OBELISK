# Encrypted BERT-base

BERT-base inference over CKKS fully homomorphic encryption on one GPU. The client encrypts a batch of 256 inputs, the server runs all 12 encoder layers on ciphertext, and the client decrypts the result and applies the classification head. With no switch set, `run.sh` runs the paper's configuration.

| Path | Content |
|---|---|
| `client/` | CKKS context and parameters, key handling, encoding, ciphertext I/O; the client's key flow is in `client/data/keys/README.md` |
| `server/` | The encrypted pipeline: primitives (`0_primitives`), blocks (`1_blocks`: softmax, LayerNorm, GELU, bootstrapping, ...), attention and FFN pipelines (`2_pipeline`), the BERT layer (`3_models`), the entry points (`test/`, binary `obelisk`), and the Python generators for fixtures, calibration tables and plaintext references (`data/generator/`) |
| `thirdparty/` | CUDA ports of Phantom (CKKS) and of the RNS-CKKS bootstrapping of FHE-MP-CNN, with this project's changes folded in |
| `run.sh` | Build, one batch (`cascade`), a whole split (`full`), the full validation (`fullval`) |
| `fullval/` | The full-validation driver: all four tasks under one client key set, on one or more GPU hosts |

## Requirements

- An NVIDIA GPU with 24 GiB or more. The default configuration ran on RTX 4090, RTX 5090, L40S, RTX 3090 and RTX PRO 6000 cards. A layer needs about 22.2 GiB of GPU memory: the run prints the memory pool's peak, 21.2 GiB, and the CUDA context and allocations outside the pool make up the rest.
- CUDA 12 or newer, CMake 3.20 or newer, a C++ compiler `nvcc` accepts, NTL and GMP from the system packages.
- Python 3 with numpy, torch, transformers and datasets (the client and the generators; the first run downloads the public checkpoints and the GLUE data).
- About 40 GiB of free disk per batch directory (`server/data/<batch>/he_chain`: 6.6 GiB of evaluation keys, the encrypted input, and two layers' outputs of 12.1 GB each).

```bash
sudo apt install build-essential cmake libntl-dev libgmp-dev python3-pip
pip install numpy==2.5.3 torch==2.13.0 transformers==4.57.6 datasets==5.0.1
```

## Run

```bash
./run.sh build
python3 server/data/generator/provision.py --task sst2      # once per task: checkpoint, data, plaintext reference

./run.sh cascade sst2   # first 256 validation inputs, one GPU, about 2 h on an RTX 4090
./run.sh full sst2      # the whole split: every batch in turn, then scored together
```

Tasks are `sst2`, `qnli`, `rte` and `mrpc` (4, 22, 2 and 2 batches of 256). `cascade` and `full` use one key set per batch directory, drawn on its first run and reused when the same directory runs again. A run prints each layer's server time, memory-pool peak and key-loading time, then the accuracy of the encrypted model against the plaintext model.

`./run.sh fullval --hosts hosts.txt --out runs/final` runs the full validation of all four tasks under one key set, spread over one or more GPUs (`fullval/hosts.example`). Running the same command again resumes, `--dry-run` checks the hosts and the plan without GPU work, and `python3 fullval/fullval.py --help` lists the options.

## Expected results

Correct predictions with the default configuration:

| Task | First 256 | Full split | Plaintext (float64), full split | Same prediction as plaintext |
|---|---:|---:|---:|---:|
| SST-2 | 235 | 804 / 872 | 806 | 866 |
| QNLI | 240 | 5,005 / 5,463 | 5,001 | 5,447 |
| RTE | 183 | 200 / 277 | 201 | 274 |
| MRPC | 224 | 360 / 408 (F1 91.67) | 358 (F1 91.35) | 406 |

Keys are random, so another run can differ on a few inputs. Server time per layer (median): 1,009 s on an RTX 3090, 522 to 591 s on an RTX 4090, 558 s on an L40S, 312 to 319 s on an RTX 5090, 314 s on an RTX PRO 6000.

## Client and server

Only the client holds the secret key. Each server step is a separate process that loads the evaluation keys from files, never generates, loads or derives a secret key, and aborts if any code asks for one.

| Side | Step (binary `build/bin/obelisk`) | What it does |
|---|---|---|
| client | `--bert-keygen` | Draws the secret key (kept in `he_chain/keys/`) and writes the evaluation keys the server needs to `he_chain/eval_keys/` (6.56 GiB). No public key is written: the server encrypts nothing |
| client | `--bert-encrypt-input` | Encrypts the layer-0 input of one batch |
| server | `--bert-step i`, i = 0..11 | Loads the evaluation keys and runs layer i on the previous layer's ciphertext |
| client | `--bert-decrypt-layer i` | Decrypts layer i's output and checks it. Only layer 11's output is needed for the result; the per-layer decryption is a check, and the next server step does not depend on it |

The server receives the evaluation keys, the encrypted inputs, the plaintext model weights and the plaintext attention padding mask, which tells it each input's token count.

## Configuration

| Switch | Default in `run.sh` | Effect |
|---|---|---|
| `GD` | 1 | Scale-exact GELU, bootstrap slot-mean tables from training data, LN2 variance prescale |
| `SM2FIX` | 1 | Layer-2 softmax polynomial fitted for its single update pass (training data) |
| `SSE` | 1 | Sparse-secret encapsulation: main secret of Hamming weight 4096; each bootstrap raises its modulus under an ephemeral secret of weight 64. `=0` is below the paper's security level and is for development only |
| `HEAD=1` | off | Pooler, tanh and classifier on ciphertext too, so the client decrypts only two logits |
| `SK_LOCK=1` | off | Makes the client's key directory unreadable while each server step runs |

`run.sh` also sets the engine switches (`OBELISK_*`) of the paper's configuration, and `./run.sh print-env <task>` prints the exact environment of a run. Every process checks the modulus chain: with `SSE=1`, a chain longer than log QP = 1745 at N = 2^16 is refused.

## Security

N = 2^16, a chain of q0 (51 bits), 15 compute primes (46), 14 bootstrapping primes (51) and α = 5 special primes (58): log QP = 1745. With the lattice estimator (MATZOV / BDGL16 cost models):

| Key | Bits |
|---|---|
| Main secret of Hamming weight 4096 (relinearization, rotation and s′ → s keys, encryptions), log QP 1745 | 128.20 / 130.13 |
| s → s′ switching key under the ephemeral secret of weight 64, modulus q0·P (341 bits) | 201.4 / 202.0 |

Appendix A of the paper gives the full analysis.

## Calibration tables

Every table a run reads ships with the code and comes from training data only; none uses a validation input or label.

| Table | Rebuild |
|---|---|
| `server/data/<task>/softmax_exp_c.npy` (per layer and head) | `server/data/generator/calibrate_softmax_exp_c.py` (plaintext) or `he_calib_on_train.sh` (encrypted); see each script's header |
| `server/data/gd_tables/` (GD) | `python3 server/data/generator/dump_gd_tables.py --task <task>` |
| `server/data/sm2fix/` (SM2FIX) | `python3 server/data/generator/dump_sm2fix.py --tasks <task ...>` |
| `server/data/<task>/tanh_window.npy`, `tanh_coeffs.npy` (`HEAD=1`) | `python3 server/data/generator/calibrate_tanh_window.py` |
| `server/data/guard_bounds.json` (client guard) | `python3 server/data/generator/dump_guard_bounds.py` |

A rebuilt softmax table is close to, but not identical to, the shipped one: rebuilt tables give 235 / 240 / 183 / 223 correct on the first 256 inputs of SST-2 / QNLI / RTE / MRPC (shipped: 235 / 240 / 183 / 224). The rebuild scripts write to `--out` and leave the shipped tables untouched.

## License

GPLv3 (`LICENSE`). `thirdparty/` holds CUDA ports of Phantom and of the RNS-CKKS bootstrapping of Lee et al. (ICML 2022); please cite that paper if you use the bootstrapping. `COPYRIGHT` records both.

# Encrypted BERT-base: profiling build

The engine of [`encrypted-bert-base/`](../encrypted-bert-base/) with default-off switches for measurement and for stepping from MOAI's configuration to OBELISK one technique at a time. The paper's time and peak-memory numbers were measured with this tree, and its accuracy numbers with `encrypted-bert-base/`.

With no added switch, `./run.sh cascade <task>` runs the paper's configuration: the budget (B, L, α) = (2, 16, 5), PiP, HRC and sparse-secret encapsulation. Two details differ from `encrypted-bert-base/`: the second LayerNorm uses the narrow variant on layers 0, 1 and 11 here (there: layers 0 and 1), and a chain whose α does not divide the number of ciphertext primes runs only there.

## Build

The requirements are those of `encrypted-bert-base/`. From this directory:

```bash
CMAKE_CUDA_ARCHITECTURES=90 ./run.sh build              # 90 H200, 80 A100, 120 RTX PRO 6000, 89 RTX 4090
python3 server/data/generator/provision.py --task mrpc  # checkpoint, MRPC data, folded weights, plaintext reference
```

## Measure time and memory

Two measurement switches, both off by default and both adding device synchronizations:

- `OBELISK_TABLE3=1` prints a `[table3]` row per operation: time, live peak, and HMul, HRot and key-switch counts.
- `OBELISK_BOOT_CENSUS=1` counts and times every single-ciphertext bootstrap per region.

```bash
eval "$(./ladder_env.sh R8 mrpc)"; export OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1 OMP_NUM_THREADS=1
./run.sh cascade mrpc
```

Time per input is the mean server time per layer × 12 / 256. The peak is the largest `[table3]` live value over the 12 layers, where live means the allocations outside the memory pool plus the pool's high-water mark. On an H200 this gives 21.9 s per input and 22.2 GiB.

## From MOAI's configuration to OBELISK (`ladder_env.sh`)

`eval "$(./ladder_env.sh R<n> mrpc)"` sets the environment of one row. Its first line unsets every `OBELISK_*` variable, so rows never leak into each other. R8 equals `./run.sh print-env mrpc`, and each lower row turns one more technique off:

| Row | Configuration | Budget (B, L, α) | Peak memory |
|---|---|---|---|
| R1 | MOAI: its LayerNorm, GELU and softmax, four full-width bootstraps per layer, textbook matmul, one-shot rotations | (4, 21, 1) | — (not reported) |
| R2 | + fused plaintext–ciphertext matmul kernel | (4, 21, 1) | 108.8 GiB |
| R3 | + cumulative stride key | (4, 21, 1) | 98.3 GiB |
| R4 | + cached bootstrap encoding | (4, 21, 1) | 98.3 GiB |
| R5 | + OBELISK's operators, two full-width bootstraps | (2, 21, 1) | 103.1 GiB |
| R6 | + cost-model budget | (2, 16, 5) | 68.2 GiB |
| R7 | + PiP | (2, 16, 5) | 23.0 GiB |
| R8 | + HRC (= OBELISK) | (2, 16, 5) | 22.2 GiB |

A row's time is taken without `OBELISK_TABLE3`: key generation and encryption under the row's environment, then one `--bert-step` process per layer for layers 0 and 1, and the faster layer × 12 / 256. R1 to R4 use MOAI's LayerNorm with its published input range, which MRPC's values leave, so time these rows with direct `--bert-step` calls (as `scripts/h200_session.sh` does): `run.sh` stops at the client's divergence check. `LADDER_SWITCHES.tsv` lists every `OBELISK_*` switch the code reads, its default, and the rows that set it.

## Scripts behind the paper's runs

| Paper item | Command (from this directory) |
|---|---|
| Tables 1–3, H200 | `bash scripts/h200_session.sh step 02_build`, then `bash scripts/h200_session.sh step 17_table12` |
| Tables 1–2, A100 | `bash scripts/a100_chain.sh`, then `bash scripts/a100_table12.sh` |
| Table 2, RTX PRO 6000 and RTX 4090 | `bash scripts/rtxpro6000_table2.sh build`, then `run`; `bash scripts/rtx4090_table2.sh build`, then `run` |
| Table 3 | `bash scripts/tab3_h200.sh` |
| Table 4 times | `bash scripts/h200_session.sh step 09_L1` … `step 15_L7` (rows R2 … R8) |
| Table 4 peaks | `bash scripts/h200_session.sh step 06_check_d` (R2), `ROW_LAYERS=0 bash scripts/h200_session.sh step 22_perop_L2` … `22_perop_L6` (R3 … R7) |
| Figure 5 | `bash scripts/fig5_h200.sh` |
| Figure 6b, A100 | `bash scripts/a100_chain.sh` |
| Appendix A, cost of the encapsulation | `bash scripts/h200_session.sh step 21_L7_nosse` |

The scripts take the tree from their own location and write under this directory (`results_*`, `work/`) unless `RES`, `OUT`, `WORK` or `BUILD_DIR` say otherwise. The MOAI rows of the paper were measured with MOAI's own released code, which is not part of this repository.

## License

GPLv3 (`LICENSE`); `COPYRIGHT` records the vendored third-party code.

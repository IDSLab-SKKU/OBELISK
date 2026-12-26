<p align="center">
  <a href="https://www.skku.edu/eng/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/skku-signature-en-white.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/skku-signature-en-black.svg">
      <img src="assets/skku-signature-en-white.svg" alt="Sungkyunkwan University" height="96">
    </picture>
  </a>
</p>

<h1 align="center">OBELISK</h1>

<p align="center"><b>Fully encrypted Transformer inference in a fraction of the GPU memory</b></p>
<p align="center">Encrypted BERT-base in 22.2 GiB, small enough for a 24 GiB RTX 4090 &nbsp;·&nbsp; 6.5× faster than MOAI with 5.8× less memory</p>

<p align="center">
  <a href="https://openreview.net/forum?id=xvp4bV32jk">📄 <b>Paper (ICLR 2027)</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#citation">📑 <b>BibTeX</b></a>
</p>
<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#encrypted-bert-base">BERT-base</a> ·
  <a href="#time-and-memory">Time and memory</a> ·
  <a href="#encrypted-llama-3-8b">LLaMA-3-8B</a> ·
  <a href="#citation">Citation</a>
</p>

OBELISK runs every layer of a Transformer on encrypted inputs. The client encrypts under CKKS fully homomorphic encryption, the server computes on ciphertexts it cannot read, and the client decrypts the result. With the packing layout fixed, OBELISK co-designs how the encrypted dataflow is executed: the level budget, how long intermediate ciphertexts stay in memory, and whether each operation runs on real or complex slots.

<p align="center">
  <img src="assets/table-compare-dark.png" alt="Fully encrypted 12-layer BERT-base, 128-token inputs, 128-bit security, one GPU. Time per input and peak memory. NEXUS (NDSS 2025), four A100s, batch 32: 37.3 s, the sum of its per-operation benchmarks, peak memory not reported. THOR (CCS 2025), A100, batch 1: 599.6 s, 62.7 GiB. Powerformer (ACL 2025), A100, batch 1: 344.3 s, 72.1 GiB. MOAI (ICLR 2026), H200, batch 256: 141.3 s, 129.3 GiB. Euston (S&P 2026), RTX 6000 Ada, batch 32: 46 s read from its runtime figure, peak memory not reported, under a threat model in which the server receives part of the input in plaintext. Cerium (SOSP 2026), batch 1: 66.1 s on A100, 36.1 s on H100, peak memory not reported. STIP (ePrint 2026), A100, batch 256: 126.3 s, peak memory not reported. Perseus (arXiv 2026), RTX PRO 6000, batch 1: 7.22 s, 57.9 GiB, from its public repository (8.6 s in its arXiv paper). Powerformer and STIP replace softmax and fine-tune the model. OBELISK (ICLR 2027), batch 256, at most 22.2 GiB on every GPU: 31.4 s on A100, 21.9 s on H200, 18.45 s on RTX PRO 6000 Max-Q at 300 W, 26.49 s on RTX 4090 (24 GiB), and, measured with this repository, 26.2 s on L40S and 47.4 s on RTX 3090 (24 GiB). Baseline times are as published; peak memory of THOR, Powerformer and MOAI is our measurement of their public code." width="860">
</p>

OBELISK's peak is the lowest in the table: at most 22.2 GiB on every GPU we ran.

## How it works

<p align="center">
  <img src="assets/codesign-dark.png" alt="OBELISK's three post-packing decisions on a fixed packing layout. Budget-operator co-design: a cost model matches the level budget, drawn as 16 levels, to the operators of one attention head, which step from level 15 to level 1, softmax taking 10 of those 14 levels. Process-in-Pieces: attention runs as 12 head pieces and the feed-forward network as 24 chunk pieces, one piece at a time, each piece's operations stepping down the levels. Hybrid Real-Complex: one lane per operation; at QK-transpose, SM times V and the bootstraps, pairs of real-slot ciphertexts become complex-slot ciphertexts, while the plaintext-ciphertext matmuls and the nonlinear operators fail the screen and stay real. Arcs: PiP and the budget set each other's depth floor, the budget leaves no spare level for HRC, and HRC lowers the attention peak that limits PiP." width="860">
</p>

- **Budget–operator co-design.** Shorter nonlinear operators and a layer-level cost model choose the level budget, which cuts each layer's full-width bootstraps to two and spends the freed modulus bits on cheaper key switching.
- **Process-in-Pieces (PiP).** Attention runs head by head and the feed-forward network chunk by chunk, so no full-width intermediate stays resident, with no measured increase in time. It is not plaintext tiling carried over: a ciphertext's size grows with its level, so each piece enters at its high level, leaves small and folds into a running accumulator, and the decomposition comes from the encrypted cost model. The same tiles slow plaintext execution 1.83 to 13.7×.
- **Hybrid Real-Complex Representation (HRC).** Each operation runs in the cheaper slot representation, real or complex, which halves the work of the two full-width bootstraps and both ciphertext-ciphertext matmuls without adding a level. Packing two real ciphertexts into one complex ciphertext is standard (Bossuat et al., EUROCRYPT 2021); what HRC adds is the screen that decides where pairing pays, given the other two decisions.

The three shape one another, so none can be chosen first and held fixed. A full-width bootstrap cannot split a PiP stream, since a refresh mid-stream would lift the piece back to the top level and bring the peak back, so each stretch between bootstraps must hold a whole stream (14 levels for attention). The budget then leaves no spare level, so HRC's screen admits only pairings that cost no level, return separated results and save more than they cost: the two ciphertext-ciphertext matmuls and the full-width and softmax bootstraps qualify, while the plaintext-ciphertext matmuls and the nonlinear operators stay real. That pairing lowers the attention peak, which lets PiP cut the feed-forward network into 128-column pieces instead of 256.

## Results

<p align="center">
  <img src="assets/table-glue-dark.png" alt="GLUE accuracy (%) on the full validation sets with all 12 layers encrypted. Plaintext BERT-base: SST-2 92.43, QNLI 91.54, RTE 72.56, MRPC 87.75 accuracy and 91.35 F1. OBELISK encrypted: SST-2 92.20, QNLI 91.62, RTE 72.20, MRPC 88.24 accuracy and 91.67 F1." width="820">
  <br>
  <img src="assets/table-llama-dark.png" alt="LLaMA-3-8B with all 32 decoder layers encrypted on one 96 GB RTX PRO 6000 Max-Q, 88.7 GiB peak, 351 s per prompt for a 128-token prefill amortized over 256 prompts. Accuracy (%) plaintext versus encrypted, and inputs with the same prediction: SST-2 2-shot 94.38 vs 94.27, 871 of 872; RTE 69.31 vs 68.95, 274 of 277; MRPC 68.14 vs 67.89, 401 of 408; MRPC F1 79.43 vs 79.04; ARC-Easy 4-way 89.42 vs 89.59, 566 of 567; all 84.75 vs 84.65, 2,112 of 2,124." width="820">
</p>

## Repository

| Folder | What it runs |
|---|---|
| [`encrypted-bert-base/`](encrypted-bert-base/) | BERT-base classification (SST-2, QNLI, RTE, MRPC) with all 12 encoder layers encrypted, on a 24 GiB GPU |
| [`encrypted-bert-base-profiling/`](encrypted-bert-base-profiling/) | The same engine with per-operation timers and memory counters, for time and memory measurements |
| [`encrypted-llama-3-8b/`](encrypted-llama-3-8b/) | LLaMA-3-8B prefill with all 32 decoder layers encrypted, on a 96 GB GPU |

Only BERT-base has a profiling tree, because the paper's per-operation time and memory breakdowns are for BERT-base; the LLaMA-3-8B run already reports each layer's time and peak memory.

No keys, ciphertexts or model weights ship. The client generates its own keys, and the public checkpoints and datasets are downloaded on first use. OBELISK is built on [Phantom](https://github.com/encryptorion-lab/phantom-fhe) (GPU CKKS), with bootstrapping ported from [FHE-MP-CNN](https://github.com/snu-ccl/FHE-MP-CNN).

## Encrypted BERT-base

Requirements: an NVIDIA GPU with 24 GiB or more, CUDA 12 or newer, CMake 3.20 or newer, NTL, GMP, and Python 3 with numpy, torch, transformers and datasets.

```bash
sudo apt install build-essential cmake libntl-dev libgmp-dev python3-pip
pip install numpy==2.5.3 torch==2.13.0 transformers==4.57.6 datasets==5.0.1

cd encrypted-bert-base
./run.sh build                                          # CMAKE_CUDA_ARCHITECTURES=<arch> to choose the GPU
python3 server/data/generator/provision.py --task mrpc  # once per task: checkpoint, data, plaintext reference
./run.sh cascade mrpc     # keys, encryption, 12 encrypted layers, decryption, accuracy (about 2 h on an RTX 4090)
```

The run prints each layer's server time and memory-pool peak (21.2 GiB; the process holds about 22.2 GiB with the CUDA context), then the accuracy against the plaintext model (MRPC, first 256 inputs: 224 correct). `./run.sh full <task>` runs a whole validation split. See [`encrypted-bert-base/README.md`](encrypted-bert-base/README.md) for the tasks, switches and expected results.

## Time and memory

```bash
cd encrypted-bert-base-profiling
CMAKE_CUDA_ARCHITECTURES=90 ./run.sh build              # 90 H200, 80 A100, 120 RTX PRO 6000, 89 RTX 4090
python3 server/data/generator/provision.py --task mrpc
eval "$(./ladder_env.sh R8 mrpc)"; export OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1 OMP_NUM_THREADS=1
./run.sh cascade mrpc     # per-layer server time and peak memory, per-operation rows
```

On an H200 this gives 21.9 s per input (mean layer time × 12 / 256) and a 22.2 GiB peak. [`encrypted-bert-base-profiling/README.md`](encrypted-bert-base-profiling/README.md) covers the measurement switches and the step-by-step configurations from MOAI to OBELISK.

## Encrypted LLaMA-3-8B

Requirements: a GPU with 96 GB, about 120 GB of disk and 96 GB of host memory. One batch of 256 prompts takes 25 to 27 h on a 325 W RTX PRO 6000.

```bash
cd encrypted-llama-3-8b
./run_llama.sh build          # CUDA_ARCH=120 by default; 90 for H200, 80 for A100
./run_llama.sh weights        # float64 weights from Hugging Face, folded per layer (CPU, once)
./run_llama.sh inputs rte 0   # prompts and the float64 plaintext reference of batch 0 (CPU)
./run_llama.sh run rte 0      # all 32 decoder layers under encryption
./run_llama.sh score rte 0    # encrypted against float64 plaintext
```

`./run_llama.sh run rte 0 1` runs layer 0 only, in about 45 minutes. See [`encrypted-llama-3-8b/README.md`](encrypted-llama-3-8b/README.md).

## Citation

```bibtex
@inproceedings{park2027obelisk,
  title     = {{OBELISK}: Co-designing Post-Packing Execution for Efficient Transformer Inference under Fully Homomorphic Encryption},
  author    = {Park, Jinhyeong and Jeong, Younggil and Park, Jeongwoo},
  booktitle = {The Fifteenth International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=xvp4bV32jk}
}
```

## License

GPLv3 ([`LICENSE`](LICENSE)). The vendored Phantom and FHE-MP-CNN code keeps its own authors and license, and the code taken from [MOAI_GPU](https://github.com/dtc2025ag/MOAI_GPU) is MIT (`COPYRIGHT` and `LICENSE-MOAI` in each folder). If you use the bootstrapping, please also cite Lee et al., "Low-Complexity Deep Convolutional Neural Networks on Fully Homomorphic Encryption Using Multiplexed Parallel Convolutions" (ICML 2022).

# Encrypted LLaMA-3-8B

LLaMA-3-8B prefill with all 32 decoder layers under CKKS on one 96 GB GPU, with the same three decisions as the BERT-base code: the level budget with two hidden-wide bootstraps per layer, Process-in-Pieces execution, and the hybrid real–complex representation. The public weights are used unchanged. The client encrypts a batch of 256 prompts of 128 tokens, the server runs every decoder layer on ciphertexts, and the client decrypts the last-token state and applies the final RMSNorm and the label rows of the language-model head.

The keys are those of the BERT-base code: a main secret of Hamming weight 4096, and every bootstrap raises the modulus under an ephemeral sparse secret of Hamming weight 64. The decoder chain has 1 + 16 + 13 + 5 primes, log QP = 1740 bits, where the lattice estimator gives 128.5 bits.

## Requirements

- An NVIDIA GPU with 96 GB (the reported runs: RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, 325 W). CUDA 12.8 or newer for this card (`CUDA_ARCH=120`), CMake 3.20 or newer, NTL and GMP (`apt install libntl-dev libgmp-dev`).
- About 120 GB of disk for the float64 weights, 2 GB per input batch and about 16 GB per run for its last checkpoint; 96 GB of host memory for the float64 plaintext reference.
- Python 3.10+ with `torch`, `transformers`, `datasets` and `numpy`.
- The model `NousResearch/Meta-Llama-3-8B`, an ungated mirror of Meta-Llama-3-8B with the same weights. `OBELISK_LLAMA_MODEL` selects another copy. No weights ship with this code; the weights are under the [Meta Llama 3 Community License](https://www.llama.com/llama3/license/), which you accept by downloading them.

## Run (RTE: 277 validation inputs in two batches)

```bash
./run_llama.sh build                 # encrypted runtime (CUDA_ARCH=120 by default; 90 for H200, 80 for A100)
./run_llama.sh weights               # float64 weights from Hugging Face, folded per layer (CPU, once)
./run_llama.sh inputs rte 0          # prompts, embeddings and the float64 plaintext reference of batch 0 (CPU)
./run_llama.sh inputs rte 1
./run_llama.sh run rte 0             # all 32 decoder layers under encryption
./run_llama.sh run rte 1
./run_llama.sh score rte 0           # encrypted vs float64 plaintext, one batch
./run_llama.sh score rte 1
```

Tasks and batches of 256 prompts: `sst2` 0–3 (2-shot), `rte` 0–1, `mrpc` 0–1, `arc_easy` 0–2 (4-way, 0-shot), 11 batches and 2,124 inputs in all. A short last batch repeats rows to fill the 256 slots and is scored on its real ones. Every batch draws fresh keys. `./run_llama.sh run sst2 0 1` runs layer 0 only, a quick check of about 45 minutes.

`./run_llama.sh run` drives one process that plays both the client and the server: it generates the keys, encrypts the embeddings, runs the 32 encrypted decoder layers and decrypts the result. After every layer it decrypts the last-token states only to compare them with the float64 reference, and nothing decrypted is fed back into the encrypted computation. The run writes `runs/<task>_b<k>/` (`run.log` with each layer's time and memory, `env.txt`, `preds.csv`) and keeps a checkpoint of the last finished layer, so an interrupted run resumes; delete that directory to rerun a batch from scratch. One batch takes 25 to 27 hours on the 325 W card.

## Expected results

After all 11 batches, `./run_llama.sh tally` prints the accuracy against the float64 plaintext model:

| Task (inputs) | Plaintext (%) | Encrypted (%) | Same prediction |
|---|--:|--:|--:|
| SST-2, 2-shot (872) | 94.38 | 94.27 | 871/872 |
| RTE (277) | 69.31 | 68.95 | 274/277 |
| MRPC (408) | 68.14 | 67.89 | 401/408 |
| ARC-Easy, 4-way (567) | 89.42 | 89.59 | 566/567 |
| All (2,124) | 84.75 | 84.65 | 2,112/2,124 |

The changed predictions are near-ties, so a rerun with fresh keys can differ on one of them. `./run_llama.sh timing` and `./run_llama.sh peak` summarize the runs under `runs/`: on the RTX PRO 6000 (325 W), 351.2 s per prompt for the 32 decoder layers and an 88.7 GiB peak. Accuracy is scored against the float64 plaintext model (`score`, `tally`); the `GATE` lines at the end of `run.log` compare with a bf16 dump and are not the accuracy criterion.

## Configuration

`run_llama.sh` sets the configuration of the reported runs (`base_env`; each run's `env.txt` records it): the keys and exact library arithmetic above (`OBELISK_SSE=1`, `OBELISK_MODDOWN_EXACT=1`, `OBELISK_RESCALE_ROUND=1`), two hidden-wide bootstraps per layer with a bootstrap DC correction, the approximation prescription of `reference/data/llama_sst2/rx_v4/`, HRC (paired bootstraps, complex QKᵀ and SM·V) and PiP (attention by query head, the FFN in pieces of 64 columns, bootstraps in chunks of 64 pairs). Every context checks its chain against the estimator bound (`enforce_security_bound`, `obelisk/client/src/ckks_params.cu`).

## Calibration data (`reference/data/`, 14 MB)

Small constants the runtime reads, fit on training prompts only: the per-layer SiLU windows, RMSNorm inverse-square-root coefficients and causal-softmax constants (`llama_sst2/rx_v4/`, fit once on SST-2 and reused on the other tasks), the bootstrap DC tables per task (`llama_dc/`), and the rotary tables (`llama/`). No weights, activations of validation inputs, keys or ciphertexts ship. The scripts that rebuild them are in `reference/pytorch_refs/llama/`, and their headers give the inputs and outputs.

## Layout

- `obelisk/`: the encrypted runtime (`obelisk/tests/main_llama.cu` and `obelisk/tests/2_pipeline/decoder_layer/` drive the 32-layer run; the decoder blocks are under `obelisk/server/1_blocks/llama/` and `obelisk/server/2_pipeline/{causal_attention,ffn_llama,decoder_layer}/`). The BERT blocks the decoder shares are compiled with it.
- `thirdparty/`: the vendored Phantom library and FHE-MP-CNN bootstrapping, with this project's changes in the `*-patch/` directories (`thirdparty/README.md`).
- `reference/pytorch_refs/llama/`: weight extraction and folding, input generation, the float64 reference, scoring and summaries, and the calibration scripts.

"""Client-side input generator — benign (synthetic sanity input).

Produces a task-independent random input for HE-pipeline sanity checks:
X = torch.randn(seed=42), same shape/dtype contract as the GLUE inputs.
No checkpoint, no tokenizer, no dataset download — runs offline.

Matches the main repo's "benign" fixture convention (seed 42, float64),
so results are comparable across trees.

Output (client/data/dataset/bert-base/benign/):
    bert_embed.npy   X [256, 128, 768] float64, C-contiguous
                     — feed to encrypt_inputs (768 ct, column packing)
    config.json      provenance record (seed, shapes)
    (no labels.npy — synthetic input has no ground truth)

Usage:
    python3 gen_benign.py            # skip if bert_embed.npy already exists
    python3 gen_benign.py --force    # regenerate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

TASK = "benign"
SEED = 42

BATCH = 256
SEQ = 128
HIDDEN = 768

OUT_DIR = Path(__file__).resolve().parents[2] / "dataset" / "bert-base" / TASK


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if bert_embed.npy exists")
    args = ap.parse_args()

    if (OUT_DIR / "bert_embed.npy").exists() and not args.force:
        print(f"[{TASK}] {OUT_DIR / 'bert_embed.npy'} exists — skip (--force to redo)")
        return 0

    g = torch.Generator().manual_seed(SEED)
    X = torch.randn(BATCH, SEQ, HIDDEN, generator=g, dtype=torch.float64).numpy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "bert_embed.npy", np.ascontiguousarray(X, dtype=np.float64))
    with open(OUT_DIR / "config.json", "w") as f:
        json.dump({
            "task": TASK, "generator": "torch.randn", "seed": SEED,
            "n": BATCH, "seq_len": SEQ, "hidden": HIDDEN, "dtype": "float64",
            "note": "synthetic sanity input; no checkpoint / labels",
        }, f, indent=2)
    print(f"[{TASK}] wrote {OUT_DIR}/bert_embed.npy {X.shape} + config")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

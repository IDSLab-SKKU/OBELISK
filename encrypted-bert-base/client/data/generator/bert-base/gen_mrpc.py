"""Client-side input generator — MRPC.

Produces the plaintext HE-pipeline input for the MRPC task. CLIENT scope
only: tokenization + embedding lookup (word + position + token_type +
embedding LayerNorm). No encoder forward, no encoder weights touched —
those belong to the server.

Output (client/data/dataset/bert-base/mrpc/):
    bert_embed.npy   X [256, 128, 768] float64, C-contiguous
                     — feed to encrypt_inputs (768 ct, column packing)
    labels.npy       [256] int64 — ground truth for post-decrypt accuracy check
    config.json      provenance record (checkpoint, sampling, shapes)

Usage:
    python3 gen_mrpc.py            # skip if bert_embed.npy already exists
    python3 gen_mrpc.py --force    # regenerate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

TASK = "mrpc"
CKPT = "textattack/bert-base-uncased-MRPC"
GLUE_SUBSET = "mrpc"
FIELDS = ("sentence1", "sentence2")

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

    from transformers import AutoTokenizer, AutoModel
    from datasets import load_dataset

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModel.from_pretrained(CKPT).eval().to(dev)

    ds = load_dataset("nyu-mll/glue", GLUE_SUBSET)["validation"]
    if len(ds) < BATCH:
        raise RuntimeError(f"{TASK} validation has {len(ds)} samples (< {BATCH})")
    cols = [ds[f][:BATCH] for f in FIELDS]
    labels = np.asarray(ds["label"][:BATCH], dtype=np.int64)

    enc = tok(*cols, padding="max_length", truncation=True,
              max_length=SEQ, return_tensors="pt")
    ii = enc["input_ids"].to(dev)
    tt = enc.get("token_type_ids")
    tt = tt.to(dev) if tt is not None else None

    # Embedding lookup ONLY — word + position + token_type + embedding LN.
    with torch.no_grad():
        emb = model.embeddings(ii, token_type_ids=tt)
    X = emb.to(torch.float64).cpu().numpy()
    if X.shape != (BATCH, SEQ, HIDDEN):
        raise RuntimeError(f"embedding shape {X.shape} != ({BATCH}, {SEQ}, {HIDDEN})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "bert_embed.npy", np.ascontiguousarray(X, dtype=np.float64))
    np.save(OUT_DIR / "labels.npy", labels)
    with open(OUT_DIR / "config.json", "w") as f:
        json.dump({
            "task": TASK, "checkpoint": CKPT, "glue_subset": GLUE_SUBSET,
            "fields": list(FIELDS), "split": "validation", "n": BATCH,
            "seq_len": SEQ, "hidden": HIDDEN, "dtype": "float64",
            "note": "embedding-only forward (client scope); encoder runs server-side",
        }, f, indent=2)
    print(f"[{TASK}] wrote {OUT_DIR}/bert_embed.npy {X.shape} + labels + config")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

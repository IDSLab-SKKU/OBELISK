#!/usr/bin/env python3
"""Plaintext references for fullval: the validation labels and the unencrypted model's logits.

    CUDA_VISIBLE_DEVICES= python3 fullval/plain64.py --tasks sst2 qnli rte mrpc --out fv_ref [--threads 16]

For every task, the public fine-tuned checkpoint (server/data/generator/_common.py TASKS) on the whole
validation split, tokenized as the batch fixtures are (max_length 128, padded, truncated), on the CPU:
  logits64   the model with every weight and activation in float64 (model.double())
  logits32   the checkpoint as loaded (float32)
Writes <out>/plain64_<task>.npz (idx, label, logits64, logits32) and <out>/labels_<task>.npy. Reads
only the checkpoints and the validation inputs; existing outputs are kept.
"""
import argparse
import pathlib
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["sst2", "qnli", "rte", "mrpc"])
    ap.add_argument("--out", default="fv_ref")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    sys.path.insert(0, str(pathlib.Path("server/data/generator").resolve()))
    from _common import MAXLEN, TASKS

    torch.set_num_threads(a.threads)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in a.tasks:
        dst = out / f"plain64_{t}.npz"
        cfg = TASKS[t]
        ds = load_dataset("nyu-mll/glue", cfg["glue"])["validation"]
        lab = np.asarray(list(ds["label"]), dtype=np.int64)
        np.save(out / f"labels_{t}.npy", lab)
        if dst.exists():
            print(f"[plain64] {t}: {dst} exists, kept", flush=True)
            continue
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(cfg["ckpt"])
        m32 = AutoModelForSequenceClassification.from_pretrained(cfg["ckpt"]).eval()
        m64 = AutoModelForSequenceClassification.from_pretrained(cfg["ckpt"]).eval().double()
        enc = tok(*[list(ds[f]) for f in cfg["fields"]], padding="max_length", truncation=True,
                  max_length=MAXLEN, return_tensors="pt")
        ii, aa = enc["input_ids"], enc["attention_mask"]
        tt = enc.get("token_type_ids")
        N = len(lab)
        l64, l32 = np.empty((N, 2)), np.empty((N, 2))
        with torch.no_grad():
            for s in range(0, N, a.chunk):
                e = min(s + a.chunk, N)
                kw = dict(input_ids=ii[s:e], attention_mask=aa[s:e],
                          token_type_ids=None if tt is None else tt[s:e])
                l64[s:e] = m64(**kw).logits.cpu().numpy()
                l32[s:e] = m32(**kw).logits.double().cpu().numpy()
        np.savez(dst, idx=np.arange(N), label=lab, logits64=l64, logits32=l32)
        p64, p32 = l64.argmax(1), l32.argmax(1)
        print(f"[plain64] {t}: n={N} float64 {int((p64 == lab).sum())} correct, float32 "
              f"{int((p32 == lab).sum())}, differ on {int((p64 != p32).sum())} ({time.time() - t0:.0f} s)",
              flush=True)


if __name__ == "__main__":
    main()

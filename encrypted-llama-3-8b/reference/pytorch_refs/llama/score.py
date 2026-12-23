#!/usr/bin/env python3
"""8B HE batch vs the float64 plaintext reference: accuracy, prediction agreement and last-token cosine.
HE: runs/<batch>/{preds.csv,last_hidden.npy} (pre-final-norm last-token state after layer 31).
float64: <data>/f64/{pred.npy,logits.npy,hidden_lasttok_pre.npy} from f64_reference.py (index 32 = after layer 31).
Usage: score.py <runs/batch dir> <data/batch dir> [n_valid]"""
import csv, sys, numpy as np
R, D = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f"{R}/preds.csv")))
n = int(sys.argv[3]) if len(sys.argv) > 3 else len(rows)
rows = rows[:n]
lab = np.array([int(r["label"]) for r in rows]); he = np.array([int(r["he_pred"]) for r in rows])
fp = np.load(f"{D}/f64/pred.npy")[:n]
H = np.load(f"{R}/last_hidden.npy")[:n].astype(np.float64)
F = np.load(f"{D}/f64/hidden_lasttok_pre.npy", mmap_mode="r")
F = np.asarray(F[:n, -1] if F.ndim == 3 else F[:n], dtype=np.float64)
cos = (H * F).sum(1) / np.linalg.norm(H, axis=1) / np.linalg.norm(F, axis=1)
print(f"n={n}  HE acc {int((he == lab).sum())}/{n}  float64 acc {int((fp == lab).sum())}/{n}  same prediction {int((he == fp).sum())}/{n}"
      f"  last-token cos mean {cos.mean():.6f} min {cos.min():.6f}")

#!/usr/bin/env python3
"""Rebuild the SM2FIX files in server/data/sm2fix/ from training data (README, switch SM2FIX).

The layer-2 softmax evaluates P(x)^2 with x = Score/64 and one update pass. The degree-11 P of OBELISK_SM2_DEG11 was
fitted for two passes, so one pass gives softmax(Score/2). This script writes

  sm2_exp_coeffs.txt          a degree-11 fit of c*exp(16x), so that one pass gives softmax(Score). Relative-error
                              weighted least squares on [-0.5, 0.5] (weight 1/y for x >= -0.3, constant below), with
                              c = 8.616e-5, the two-pass polynomial's value at 0. No data enters the fit.
  expc_l2_scale_<task>.txt    per-head factors for layer 2's row of the exp_c table: max over training rows of
                              sum_k P_two-pass(x)^2 divided by the same with the refit P, so each head's largest scaled
                              row sum stays where the two-pass table put it.

The factors come from the layer-2 scores of the first 64 training examples of each task, taken from the unencrypted
cascade with every deployed approximation (G-LN-S of eval_approx_ablation_faithful.py: hybrid LayerNorm, padding
mask, one layer-2 pass, no reciprocal noise). Validation data is never read.

  python3 server/data/generator/dump_sm2fix.py --tasks sst2 qnli rte mrpc [--out server/data/sm2fix]

Needs each task's folded weights (provision.py). Takes under a minute per task on the CPU (CUDA_VISIBLE_DEVICES=
keeps it off the GPU). Against the shipped files the coefficients agree to 1e-11 and the factors to 5e-7 (relative),
the rounding of the same float64 cascade run on another machine.
"""
import argparse
import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["OBELISK_SM2_DEG11"] = "1"      # the two-pass degree-11 layer-2 polynomial, read at import
import eval_approx_ablation_faithful as m  # noqa: E402
from _common import DT, MAXLEN, TASKS     # noqa: E402

ehf = m.ehf
DEG, SCALE, LO, HI, FLO = 11, 16.0, -0.5, 0.5, -0.3
C = 8.6159793567255026e-05                 # the two-pass P(0)


def fit():
    x = np.linspace(LO, HI, 6000)
    y = C * np.exp(SCALE * x)
    w = np.where(x >= FLO, 1.0 / y, 1.0 / (C * np.exp(SCALE * FLO)))
    p, *_ = np.linalg.lstsq(np.vander(x, DEG + 1, increasing=True) * w[:, None], y * w, rcond=None)
    xs = np.linspace(FLO, HI, 20001)
    ys = C * np.exp(SCALE * xs)
    return p, float(np.max(np.abs(np.polyval(p[::-1], xs) - ys) / ys))


def capture(task, n):
    """Layer-2 softmax argument x = Score/64 and key mask on the first n training examples."""
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    m.HE_INV_RELERR = 0.0
    ehf.LN_MODE, ehf.MASK_ON, ehf.SM2_ONE_PASS = "hybrid", True, True
    buf = {"x": [], "mask": []}
    orig = ehf.softmax_he

    def hooked(scores_folded, layer_id, key_mask, relerr=0.0):
        if layer_id == 2:
            # single precision, as when the shipped factors were made; the ratio itself is taken in double
            buf["x"].append((scores_folded - ehf.SM2_MID / 64.0).float().cpu().numpy())
            buf["mask"].append((key_mask != 0).expand_as(scores_folded).cpu().numpy())
        return orig(scores_folded, layer_id, key_mask, relerr)

    ehf.softmax_he = hooked
    try:
        cfg = TASKS[task]
        tok = AutoTokenizer.from_pretrained(cfg["ckpt"])
        model = AutoModelForSequenceClassification.from_pretrained(cfg["ckpt"]).eval()
        layers, pooler, classifier = ehf.load_folded(task)
        ds = load_dataset("nyu-mll/glue", cfg["glue"])["train"]
        n = min(n, len(ds))
        enc = tok(*[ds[f][:n] for f in cfg["fields"]], padding="max_length", truncation=True,
                  max_length=MAXLEN, return_tensors="pt")
        with torch.no_grad():
            emb = model.bert.embeddings(enc["input_ids"], token_type_ids=enc.get("token_type_ids")).to(DT)
            m.cascade(emb, layers, pooler, classifier, enc["attention_mask"].to(DT), *m.CONFIGS["G-LN-S"])
    finally:
        ehf.softmax_he = orig
    return np.concatenate(buf["x"]).astype(np.float64), np.concatenate(buf["mask"])


def head_max_rowsum(p, x, mask):
    P = np.zeros_like(x)
    for c in p[::-1]:
        P = P * x + c
    s = np.where(mask, P * P, 0.0).sum(-1)              # [n, heads, query]
    return s.max(axis=(0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["sst2", "qnli", "rte", "mrpc"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default=str(HERE.parent / "sm2fix"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p_new, rel = fit()
    (out / "sm2_exp_coeffs.txt").write_text(",".join(repr(float(c)) for c in p_new) + "\n")
    print(f"[sm2fix] refit P: max relative error {rel:.3e} on [{FLO}, {HI}]", flush=True)
    p_old = ehf.P_EXP2_T.double().cpu().numpy()
    assert len(p_old) == DEG + 1 and abs(p_old[0] - C) < 1e-18, "expected the deployed degree-11 polynomial"
    for t in a.tasks:
        x, mask = capture(t, a.n)
        r = head_max_rowsum(p_old, x, mask) / head_max_rowsum(p_new, x, mask)
        (out / f"expc_l2_scale_{t}.txt").write_text(",".join(repr(float(v)) for v in r) + "\n")
        print(f"[sm2fix] {t}: {x.shape[0]} training examples, factors {r.min():.4g} to {r.max():.4g}", flush=True)


if __name__ == "__main__":
    main()

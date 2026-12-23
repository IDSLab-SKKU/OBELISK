#!/usr/bin/env python3
"""Deterministic unencrypted twin of the deployed circuit, on the full validation sets.

Evaluates the folded 12-layer cascade of eval_approx_ablation_faithful.py with every operator as the encrypted
circuit computes it and every bootstrap taken as exact, and saves per-example predictions and logits. Variants:

  (default)        G / G-LN / G-LN-S with the layer-2 softmax of THOR's degree-15 exponential, two update
                   passes, exact reciprocals (the paper's G-LN-S column is --deployed --sm2fix)
  --deployed       the deployed layer-2 softmax: degree-11 exponential, one update pass, and the deployed
                   normalizer (he_inv Newton iterations, Goldschmidt steps, row renormalization; twin_softmax_det.py)
  --deployed --sm2fix
                   the same with SM2FIX=1: the refit layer-2 polynomial and the layer-2 exp_c factors from
                   server/data/sm2fix/ (dump_sm2fix.py)

The inverse noise model is off (relerr 0), so the result is a deterministic function of the input. By default
this twin uses THOR's two-pass layer-2 softmax and exact reciprocals (G-LN-S 805 / 5,005 / 200 / 358 on SST-2 / QNLI /
RTE / MRPC), gives 805 / 4,994 / 201 / 358 with --deployed, and 806 / 5,007 / 201 / 358 with --deployed --sm2fix.

  python3 server/data/generator/twin_eval.py --deployed --sm2fix --configs G-LN-S --tasks rte mrpc --out /tmp/twin
  (needs each task provisioned with provision.py; CUDA_VISIBLE_DEVICES= runs it on the CPU, about 45 min for all four)
"""
import argparse
import os
import pathlib
import sys
import time

import numpy as np


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="output file prefix (default: paper, deployed or deployed_sm2fix)")
    ap.add_argument("--deployed", action="store_true", help="degree-11 layer-2 exponential, one pass, deployed normalizer")
    ap.add_argument("--sm2fix", action="store_true", help="with --deployed: SM2FIX coefficients and layer-2 exp_c factors")
    ap.add_argument("--configs", nargs="*", default=["G", "G-LN", "G-LN-S"])
    ap.add_argument("--tasks", nargs="*", default=["rte", "mrpc", "sst2", "qnli"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.sm2fix and not a.deployed:
        ap.error("--sm2fix applies to the deployed circuit; add --deployed")
    return a


ARGS = parse()
if ARGS.deployed:
    os.environ["OBELISK_SM2_DEG11"] = "1"      # read when the simulator is imported

import torch  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_approx_ablation_faithful as m  # noqa: E402
from _common import DT, DEV, MAXLEN, TASKS  # noqa: E402

ehf = m.ehf
SM2FIX = HERE.parent / "sm2fix"


def read_csv_floats(path):
    return np.array([float(v) for v in pathlib.Path(path).read_text().strip().split(",")])


def main():
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    a = ARGS
    tag = a.tag or ("deployed_sm2fix" if a.sm2fix else "deployed" if a.deployed else "paper")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m.HE_INV_RELERR = 0.0
    ehf.LN_MODE, ehf.MASK_ON, ehf.SM2_ONE_PASS = "hybrid", True, a.deployed
    det = None
    if a.deployed:
        import twin_softmax_det as det
        det.install(ehf)
    if a.sm2fix:
        ehf.P_EXP2_T = torch.as_tensor(read_csv_floats(SM2FIX / "sm2_exp_coeffs.txt"), dtype=DT, device=DEV)
    print(f"[twin] {tag}: deg11={bool(os.environ.get('OBELISK_SM2_DEG11'))} one_pass={ehf.SM2_ONE_PASS} "
          f"deployed_normalizer={det is not None} sm2fix={a.sm2fix} dev={DEV} dtype={DT}", flush=True)

    for t in a.tasks:
        t0 = time.time()
        cfg = TASKS[t]
        if det is not None:
            det.set_task(ehf.DATA_ROOT / t)
            if a.sm2fix:
                det._EXP_C["table"] = det._EXP_C["table"].copy()
                det._EXP_C["table"][2] *= read_csv_floats(SM2FIX / f"expc_l2_scale_{t}.txt")
        N = cfg["default_n"] if a.n is None else min(a.n, cfg["default_n"])
        tok = AutoTokenizer.from_pretrained(cfg["ckpt"])
        model = AutoModelForSequenceClassification.from_pretrained(cfg["ckpt"]).eval().to(DEV)
        layers, pooler, classifier = ehf.load_folded(t)
        ds = load_dataset("nyu-mll/glue", cfg["glue"])["validation"]
        labels = np.array(ds["label"][:N])
        enc = tok(*[ds[f][:N] for f in cfg["fields"]], padding="max_length", truncation=True,
                  max_length=MAXLEN, return_tensors="pt")
        ii, aa = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
        tt = enc.get("token_type_ids")
        tt = tt.to(DEV) if tt is not None else None

        save = {"labels": labels}
        le = np.empty((N, 2))
        for st in range(0, N, m.B_CHUNK):
            e = min(st + m.B_CHUNK, N)
            with torch.no_grad():
                le[st:e] = model(input_ids=ii[st:e], attention_mask=aa[st:e],
                                 token_type_ids=None if tt is None else tt[st:e]).logits.double().cpu().numpy()
        save["logits_exact"] = le
        pe = le.argmax(1)
        line = f"{t} n={N} plaintext {int((pe == labels).sum())}"
        if t == "mrpc":
            line += f" F1={m.f1(labels, pe):.2f}"
        for name in a.configs:
            torch.manual_seed(42)
            lg = np.full((N, 2), np.nan)
            for st in range(0, N, m.B_CHUNK):
                e = min(st + m.B_CHUNK, N)
                with torch.no_grad():
                    emb = model.bert.embeddings(ii[st:e], token_type_ids=None if tt is None else tt[st:e]).to(DT)
                    logits = m.cascade(emb, layers, pooler, classifier, aa[st:e].to(DT), *m.CONFIGS[name])
                if logits is not None:
                    lg[st:e] = logits.cpu().numpy()
            save[f"logits_{name}"] = lg
            if np.isnan(lg).any():
                line += f" | {name} DIVERGED({int(np.isnan(lg[:, 0]).sum())} rows)"
                continue
            p = lg.argmax(1)
            line += f" | {name} {int((p == labels).sum())} (differs from plaintext on {int((p != pe).sum())})"
            if t == "mrpc":
                line += f" F1={m.f1(labels, p):.2f}"
        np.savez(out / f"{tag}_{t}.npz", **save)
        print(f"[twin] {tag} {line}  ({time.time() - t0:.0f} s)", flush=True)
        del model, layers


if __name__ == "__main__":
    main()

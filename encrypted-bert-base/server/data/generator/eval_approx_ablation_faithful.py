"""Approximation ablation on the FAITHFUL (deployed) operators — G / G-LN / G-LN-S.

The paper's Approx column (tab:accuracy) is the dump_batch_fixture.py ref
cascade: eval_he_faithful operators, folded_12L weights, LN_MODE=hybrid,
MASK_ON. This script splits that single column into a cumulative per-operator
trace, toggling each nonlinear between its deployed approximation and exact
PyTorch on the SAME folded dual-path cascade:

  G      : GELU approx (deg-15∘28) only, softmax + LN exact
  G-LN   : + LN approx (hybrid narrow/wide invsqrt)
  G-LN-S : + softmax approx (sm1/sm2 poly exp + he_inv noise model)
           = the dump_batch_fixture ref path = the paper's Approx column
           (he_inv noise is unseeded in the recorded runs → ±1-sample jitter
            vs the recorded numbers is expected; we seed for reproducibility)

Exact toggles are semantics-preserving w.r.t. the folding:
  softmax exact : scores arrive ÷(√HD·denom) → softmax(scores·denom) (shift-inv)
  LN exact      : r = rsqrt(var) replaces the poly invsqrt; dual n/aff kept
  GELU exact    : Inter = s·64 → F.gelu(Inter)

Full validation sets. Acc for all tasks, plus F1 for MRPC.

Run:
  python3 eval_approx_ablation_faithful.py                # 4 tasks x 3 configs
  python3 eval_approx_ablation_faithful.py --tasks rte --n 64 --seed 42
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import eval_he_faithful as ehf
from _common import DT, DEV, LN_EPS, MAXLEN, TASKS

B_CHUNK, S, H, NH, HD = 256, 128, 768, 12, 64


# ─────────────────────────────────────────────────────────────────────────
# Exact counterparts on the folded dual-path cascade
# ─────────────────────────────────────────────────────────────────────────
def softmax_exact_folded(scores_folded, layer_id, km):
    """scores_folded = Score/(√HD·denom); exact softmax is shift-invariant so
    only the denom rescale matters (mid cancels)."""
    scale = 64.0 if layer_id == 2 else 32.0
    scores = scores_folded * scale
    if km is not None:
        mb = (km != 0)
        scores = torch.where(mb, scores,
                             torch.tensor(float("-inf"), dtype=scores.dtype,
                                          device=scores.device))
    P = torch.softmax(scores, dim=-1)
    return torch.nan_to_num(P, nan=0.0)


def ln_exact(x, gamma, beta, eps=LN_EPS):
    mean = x.mean(dim=-1, keepdim=True)
    u = x - mean
    var = (u ** 2).mean(dim=-1, keepdim=True) + eps
    n = u * torch.rsqrt(var)
    return n, n * gamma + beta


def gelu_exact_folded(s_folded):
    return torch.nn.functional.gelu(s_folded * 64.0)


# ─────────────────────────────────────────────────────────────────────────
# Folded dual-path cascade with per-operator toggles
# ─────────────────────────────────────────────────────────────────────────
def cascade(emb, layers, pooler, classifier, mask, approx_gelu, approx_ln, approx_sm):
    B = emb.shape[0]
    km = mask.reshape(B, 1, 1, S)
    X_n = X_a = emb
    for i, w in enumerate(layers):
        Q = X_n @ w["W_Q"] + w["b_Q"]
        K = X_n @ w["W_K"] + w["b_K"]
        V = X_n @ w["W_V"] + w["b_V"]
        Qh = Q.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        Kh = K.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        Vh = V.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        scores = Qh @ Kh.transpose(-1, -2)
        if approx_sm:
            P = torch.nan_to_num(ehf.softmax_he(scores, i, km, relerr=HE_INV_RELERR),
                                 nan=0.0)
        else:
            P = softmax_exact_folded(scores, i, km)
        O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
        if approx_ln:
            n1, a1 = ehf.ln_he(X_a + O, w["LN1_gamma"], w["LN1_beta"],
                               ehf.LN1_A, ehf.LN1_B, ehf.LN1_NEWTON,
                               wide=ehf._ln1_wide(i))
        else:
            n1, a1 = ln_exact(X_a + O, w["LN1_gamma"], w["LN1_beta"])
        s = n1 @ w["W_inter"] + w["b_inter"] * (1.0 / 64.0)
        G = ehf.gelu_he(s) if approx_gelu else gelu_exact_folded(s)
        x2 = a1 + G @ w["W_outer"] + w["b_outer"]
        if approx_ln:
            n2, a2 = ehf.ln_he(x2, w["LN2_gamma"], w["LN2_beta"],
                               ehf.LN2_A, ehf.LN2_B, ehf.LN2_NEWTON,
                               wide=ehf._ln2_wide(i))
        else:
            n2, a2 = ln_exact(x2, w["LN2_gamma"], w["LN2_beta"])
        if torch.isnan(n2).any() or torch.isinf(n2).any():
            return None
        X_n, X_a = n2, a2
    pooled = torch.tanh(X_n[:, 0] @ pooler["W"] + pooler["b"])
    return pooled @ classifier["W"] + classifier["b"]


CONFIGS = {          # (approx_gelu, approx_ln, approx_sm), cumulative
    "G":      (True, False, False),
    "G-LN":   (True, True,  False),
    "G-LN-S": (True, True,  True),
}
HE_INV_RELERR = 0.01     # he_inv noise model (recorded runs); 0 = pure approximation


def acc(labels, pred):
    return float((pred == labels).mean()) * 100


def f1(labels, pred, pos=1):
    tp = int(((pred == pos) & (labels == pos)).sum())
    fp = int(((pred == pos) & (labels != pos)).sum())
    fn = int(((pred != pos) & (labels == pos)).sum())
    if tp == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return 200 * p * r / (p + r)


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="*", choices=list(TASKS.keys()), default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--relerr", type=float, default=0.01,
                    help="he_inv noise model relerr (0 = deterministic pure approx)")
    ap.add_argument("--configs", nargs="*", choices=list(CONFIGS.keys()), default=None)
    args = ap.parse_args()
    tasks = args.tasks if args.tasks else list(TASKS.keys())
    global HE_INV_RELERR
    HE_INV_RELERR = args.relerr
    configs = {k: CONFIGS[k] for k in (args.configs or CONFIGS)}

    ehf.LN_MODE = "hybrid"          # the deployed / dump_batch_fixture setting
    ehf.MASK_ON = True

    rows = []
    for t in tasks:
        print(f"\n=== {t.upper()} ===", flush=True)
        cfgt = TASKS[t]
        N = cfgt["default_n"] if args.n is None else min(args.n, cfgt["default_n"])
        tok = AutoTokenizer.from_pretrained(cfgt["ckpt"])
        model = AutoModelForSequenceClassification.from_pretrained(cfgt["ckpt"]).eval().to(DEV)
        layers, pooler, classifier = ehf.load_folded(t)

        ds = load_dataset("nyu-mll/glue", cfgt["glue"])["validation"]
        labels = np.array(ds["label"][:N])
        cols = [ds[f][:N] for f in cfgt["fields"]]
        enc = tok(*cols, padding="max_length", truncation=True,
                  max_length=MAXLEN, return_tensors="pt")
        ii = enc["input_ids"].to(DEV)
        aa = enc["attention_mask"].to(DEV)
        tt = enc.get("token_type_ids")
        tt = tt.to(DEV) if tt is not None else None

        pred_exact = np.empty(N, np.int64)
        for st in range(0, N, B_CHUNK):
            e = min(st + B_CHUNK, N)
            with torch.no_grad():
                le = model(input_ids=ii[st:e], attention_mask=aa[st:e],
                           token_type_ids=None if tt is None else tt[st:e]).logits
            pred_exact[st:e] = le.argmax(-1).cpu().numpy()
        base_a = acc(labels, pred_exact)
        line = {"task": t, "n": N, "Baseline": base_a}
        if t == "mrpc":
            line["Baseline_F1"] = f1(labels, pred_exact)
        print(f"  Baseline: acc={base_a:.2f}" +
              (f"  F1={line['Baseline_F1']:.2f}" if t == "mrpc" else ""), flush=True)

        for name, flags in configs.items():
            torch.manual_seed(args.seed)        # he_inv noise reproducible per config
            pred = np.empty(N, np.int64)
            diverged = False
            for st in range(0, N, B_CHUNK):
                e = min(st + B_CHUNK, N)
                with torch.no_grad():
                    emb = model.bert.embeddings(
                        ii[st:e], token_type_ids=None if tt is None else tt[st:e]).to(DT)
                    logits = cascade(emb, layers, pooler, classifier,
                                     aa[st:e].to(DT), *flags)
                if logits is None:
                    diverged = True
                    break
                pred[st:e] = logits.argmax(-1).cpu().numpy()
            if diverged:
                line[name] = float("nan")
                print(f"  {name}: DIVERGED", flush=True)
                continue
            a = acc(labels, pred)
            line[name] = a
            msg = f"  {name}: acc={a:.2f} ({int((pred == labels).sum())}/{N}, Δ{a - base_a:+.2f}pp)"
            if t == "mrpc":
                line[f"{name}_F1"] = f1(labels, pred)
                msg += f"  F1={line[f'{name}_F1']:.2f}"
            print(msg, flush=True)
        rows.append(line)
        del model, layers
        torch.cuda.empty_cache()

    print(f"\n{'='*70}")
    print(f"  SUMMARY (faithful operators, cumulative approx, seed={args.seed}, "
          f"relerr={HE_INV_RELERR})")
    print(f"{'='*70}")
    print(f"  {'task':<8}{'n':>6}{'Baseline':>10}" + "".join(f"{c:>10}" for c in configs))
    for r in rows:
        print(f"  {r['task']:<8}{r['n']:>6}{r['Baseline']:>10.2f}" +
              "".join(f"{r[c]:>10.2f}" for c in configs))
        if r["task"] == "mrpc":
            print(f"  {'(F1)':<8}{'':>6}{r['Baseline_F1']:>10.2f}" +
                  "".join(f"{r[f'{c}_F1']:>10.2f}" for c in configs))
    print()


if __name__ == "__main__":
    main()

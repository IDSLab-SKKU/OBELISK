"""Per-task tanh window and coefficients for the encrypted classification head (--bert-head).

The head evaluates tanh on the pooler pre-activation z = CLS @ W_p + b_p as an odd polynomial
q(t) ~= tanh(W_win * t) on t = z / W_win in [-1, 1]; the caller folds 1/W_win into the pooler
weights at no level. This script sets

    W_win = SAFETY * max|z| over the training sample of server/data/guard_bounds.json

(dump_guard_bounds.py: 8,192 training inputs for SST-2 and QNLI, the whole training split for
RTE and MRPC) and fits q by ridge least squares on odd monomials, sweeping the degree (15, 31)
and the ridge weight. Among the fits whose net change in correct predictions against the
exact-tanh head on train[:256] is within MAXNET, it keeps the one with the smallest largest
coefficient (CKKS plaintext-multiply noise grows with it), preferring degree 15 on ties.
No validation sample is used.

Taking max|z| over train[:256] only, the window on SST-2 (13.7) does not
cover the validation inputs, whose largest |z| is 16.3, so the polynomial would be evaluated
outside [-1, 1]; the larger training sample gives 20.9.

z on train[:256] comes from the HF checkpoint's pooler; it equals the folded pooler on the
plaintext cascade to about 1e-4. The classifier is the folded bundle's.

Outputs (float64):
    server/data/<task>/tanh_window.npy   [1]        W_win
    server/data/<task>/tanh_coeffs.npy   [16 or 32] monomial coefficients, low to high

    python3 server/data/generator/calibrate_tanh_window.py --task sst2
"""
import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import MAXLEN, TASKS  # noqa: E402

DATA = HERE.parent
SAFETY = 1.2
MAXNET = 2      # |net change in correct predictions| (polynomial head - exact head) on train[:256]
N_CAL = 256


def train_preact(task):
    """Pooler pre-activation z [N_CAL, 768] and labels of train[:N_CAL], HF checkpoint."""
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    c = TASKS[task]
    tok = AutoTokenizer.from_pretrained(c["ckpt"])
    m = AutoModelForSequenceClassification.from_pretrained(c["ckpt"]).eval()
    ds = load_dataset("nyu-mll/glue", c["glue"])["train"]
    Z = []
    hook = m.bert.pooler.dense.register_forward_hook(lambda mod, i, o: Z.append(o.double().numpy()))
    with torch.no_grad():
        for s in range(0, N_CAL, 64):
            m(**tok(*[[ds[i][f] for i in range(s, s + 64)] for f in c["fields"]],
                    padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt"))
    hook.remove()
    return np.concatenate(Z), np.asarray(ds["label"][:N_CAL])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sst2", choices=list(TASKS))
    args = ap.parse_args()
    t = args.task
    torch.set_num_threads(6)

    zmax = json.loads((DATA / "guard_bounds.json").read_text())[t]["max_abs_preact"]
    W_win = SAFETY * zmax
    z, lab = train_preact(t)
    fold = DATA / t / "folded_12L"
    Wc = np.load(fold / "classifier_W.npy").astype(np.float64)
    bc = np.load(fold / "classifier_b.npy").astype(np.float64)
    tz = z / W_win
    assert np.abs(tz).max() <= 1.0
    lg_exact = np.tanh(z) @ Wc + bc
    correct_exact = int((lg_exact.argmax(-1) == lab).sum())
    print(f"=== {t}: max|z| (training sample) = {zmax:.2f} -> W_win = {W_win:.2f}; "
          f"train[:{N_CAL}] max|z| = {np.abs(z).max():.2f} ===")

    t_grid = np.linspace(-1.0, 1.0, 8001)
    target = np.tanh(W_win * t_grid)

    def fit(deg, lam):
        odd = np.arange(1, deg + 1, 2)
        A = t_grid[:, None] ** odd[None, :]
        if lam > 0:
            A = np.vstack([A, np.sqrt(lam) * np.eye(len(odd))])
            y = np.concatenate([target, np.zeros(len(odd))])
        else:
            y = target
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        c = np.zeros(deg + 1)
        c[odd] = sol
        return c

    best = None
    print(f"  {'deg':>3} {'lambda':>8} {'max|c|':>9} {'fit|e|':>7} {'flips':>5} {'net':>4} {'max|dlogit|':>11}")
    for deg in (15, 31):
        for lam in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
            c = fit(deg, lam)
            lg = np.polyval(c[::-1], tz) @ Wc + bc
            flips = int((lg.argmax(-1) != lg_exact.argmax(-1)).sum())
            net = int((lg.argmax(-1) == lab).sum()) - correct_exact
            dmax = float(np.abs(lg - lg_exact).max())
            fit_e = float(np.abs(np.polyval(c[::-1], t_grid) - target).max())
            cmax = float(np.abs(c).max())
            print(f"  {deg:3d} {lam:8.0e} {cmax:9.2e} {fit_e:7.3f} {flips:5d} {net:+4d} {dmax:11.3e}")
            if abs(net) <= MAXNET and (best is None or cmax < best[0]
                                       or (abs(cmax - best[0]) < 1e-12 and deg < best[1])):
                best = (cmax, deg, lam, c, flips, net, dmax, fit_e)
    if best is None:
        raise RuntimeError("no (degree, lambda) candidate passed the net-accuracy gate")
    cmax, deg, lam, c, flips, net, dmax, fit_e = best
    c = np.concatenate([c, np.zeros((-len(c)) % 4)])   # keep a multiple of 4 for the PS evaluator
    print(f"  selected degree {deg}, lambda {lam:.0e}: max|coeff| {cmax:.3e}, fit max|e| {fit_e:.3f}; "
          f"train[:{N_CAL}] max|dlogit| {dmax:.3e}, flips {flips}, net {net:+d}")
    if cmax > 1e4:
        print("  WARNING: max|coeff| > 1e4 (CKKS plaintext-multiply noise)")
    np.save(DATA / t / "tanh_window.npy", np.array([W_win], dtype=np.float64))
    np.save(DATA / t / "tanh_coeffs.npy", np.ascontiguousarray(c, dtype=np.float64))
    print(f"  wrote {DATA / t}/tanh_window.npy, tanh_coeffs.npy (len {len(c)})")


if __name__ == "__main__":
    main()

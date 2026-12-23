"""Score a finished HE cascade: per-layer error + task accuracy.

Reads the decrypted per-layer HE outputs written by `./run.sh cascade <task>`
and compares them against the plaintext reference, then applies the BERT head
(folded pooler + classifier) at every layer to show how the classification
decision degrades as error accumulates.

    server/data/<task>/he_chain/layer{i}_he_{n,a}.npy     HE (decrypted)
    server/data/<task>/cascade_ref/layer{i}_ref_{n,a}.npy plaintext reference
    server/data/<task>/folded_12L/{pooler,classifier}_*   head weights

Layer 11 is the real classifier path; intermediate layers are a probe (the
folded pooler bakes in layer 11's LN2 gamma), useful for the trend and for
the HE-vs-reference decision gap.

A client-side divergence guard runs on the layer-11 result: an input whose
decrypted [CLS] gives a non-finite value, or a pooler pre-activation or logit
above GUARD_FACTOR times its training-split maximum (server/data/guard_bounds.json,
from dump_guard_bounds.py), is rejected and counted as wrong.

With HEAD=1 (./run.sh) the pooler and classifier also ran on ciphertext and the
client decrypted only the logits (he_chain/head_logits_he.npy); those are scored
too, with the guard's finite and logit checks.

Output: a table on stdout + server/data/<task>/he_chain/per_layer_results.csv

    python3 server/data/generator/score_cascade.py --task sst2
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

# GLUE subset name per task (validation split, first N rows).
GLUE_SUBSET = {"sst2": "sst2", "qnli": "qnli", "rte": "rte", "mrpc": "mrpc"}
N_LAYERS = 12
N = 256
GUARD_FACTOR = 2.0   # bound = GUARD_FACTOR x training-split maximum

DATA = pathlib.Path(__file__).resolve().parents[1]


def cos(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def load_head(task):
    """Folded pooler + classifier weights (float64)."""
    d = DATA / task / "folded_12L"
    g = lambda name: np.load(d / f"{name}.npy").astype(np.float64)
    return g("pooler_W_folded"), g("pooler_b_folded"), g("classifier_W"), g("classifier_b")


def load_guard(task):
    """(pre-activation bound, logit bound) for the divergence guard, or None."""
    p = DATA / "guard_bounds.json"
    g = json.loads(p.read_text()).get(task) if p.exists() else None
    return None if g is None else (GUARD_FACTOR * g["max_abs_preact"],
                                   GUARD_FACTOR * g["max_abs_logit"])


def load_labels(task, start=0):
    """N validation labels from `start`, plus the size of the full split.

    A trailing partial batch is cyclic-filled to N rows, so the labels are
    filled the same way; only the first n_real rows are ever real.
    """
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", GLUE_SUBSET.get(task, task))["validation"]
    lab = np.asarray(ds["label"], dtype=np.int64)
    n_real = min(N, len(lab) - start)
    idx = [start + (r % n_real) for r in range(N)]
    return lab[idx], len(lab)


def head_preds(p, n_real, bound):
    """Predictions of the encrypted head (decrypted logits [N, seq, 2], [CLS] slots), with the guard."""
    lg = np.load(p)[:n_real, 0, :].astype(np.float64)
    ok = np.isfinite(lg).all(-1)
    if bound is not None:
        with np.errstate(invalid="ignore"):
            ok &= np.abs(lg).max(-1) <= bound[1]
    return np.where(ok, lg.argmax(-1), -1)


def score_full(task, n_full, head, accept, bound) -> int:
    """Aggregate the base run and every <task>_b<start> batch into one score.

    A trailing partial batch is cyclic-filled to 256 rows; n_real.npy says how
    many of them are real, and only those are counted.
    """
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", GLUE_SUBSET.get(task, task))["validation"]
    all_labels = np.asarray(ds["label"], dtype=np.int64)

    parts, missing, heads = [], [], []
    for start in range(0, n_full, N):
        d = DATA / (task if start == 0 else f"{task}_b{start}")
        p = d / "he_chain" / f"layer{N_LAYERS - 1}_he_n.npy"
        if not p.exists():
            missing.append(f"{d.name} (run: ./run.sh cascade {d.name})")
            continue
        n_real = min(N, n_full - start)
        cls = np.load(p)[:n_real, 0, :]
        he = np.where(accept(cls), head(cls).argmax(-1), -1)
        hp = d / "he_chain" / "head_logits_he.npy"
        heads.append(head_preds(hp, n_real, bound) if hp.exists() else None)
        ref = head(np.load(d / "cascade_ref" / f"layer{N_LAYERS - 1}_ref_n.npy")[:n_real, 0, :]).argmax(-1)
        parts.append((he, ref, all_labels[start:start + n_real]))

    if missing:
        print("missing runs:")
        for m in missing:
            print(f"  {m}")
    if not parts:
        return 1

    he = np.concatenate([p[0] for p in parts])
    ref = np.concatenate([p[1] for p in parts])
    lab = np.concatenate([p[2] for p in parts])
    n = len(lab)
    hit_he, hit_ref = int((he == lab).sum()), int((ref == lab).sum())
    n_batches = -(-n_full // N)
    scope = ("full validation split" if len(parts) == n_batches
             else f"{len(parts)}/{n_batches} batches")
    print(f"\n=== {task}  {scope} ===")
    print(f"  accuracy (encrypted)  {hit_he}/{n} correct  = {100 * hit_he / n:.2f}%")
    print(f"  accuracy (plaintext)  {hit_ref}/{n} correct  = {100 * hit_ref / n:.2f}%")
    print(f"  gap                   {100 * (hit_he - hit_ref) / n:+.2f} pp"
          f"   (same prediction on {100 * (he == ref).mean():.1f}% of inputs)")
    print(f"  guard rejected        {int((he < 0).sum())}/{n} inputs (counted as wrong)")
    if any(h is not None for h in heads):
        if all(h is not None for h in heads):
            hh = np.concatenate(heads)
            print(f"  encrypted head        {int((hh == lab).sum())}/{n} correct  = "
                  f"{100 * (hh == lab).mean():.2f}%   (same prediction as the client-side "
                  f"head on {int((hh == he).sum())}/{n}; guard rejected {int((hh < 0).sum())})")
        else:
            print(f"  encrypted head        on {sum(h is not None for h in heads)} of "
                  f"{len(heads)} batches only (run them with HEAD=1)")
    if len(parts) == n_batches:
        print(f"  batches scored        all {n_batches}"
              f"  ({n} samples = the whole validation split)")
    else:
        print(f"  batches scored        {len(parts)} of {n_batches}"
              f"  ({n} of {n_full} samples — partial)")
    if missing:
        print(f"  NOTE: {len(missing)} batch(es) missing — the number above covers "
              f"only what has been run.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="sst2",
                    help="sst2 | qnli | rte | mrpc, or a batch directory such as "
                         "rte_b256 produced by provision.py --full")
    ap.add_argument("--full", action="store_true",
                    help="aggregate the base run with every <task>_b<start> batch "
                         "so the score covers the whole validation split")
    args = ap.parse_args()
    task = args.task

    Wp, bp, Wc, bc = load_head(task)

    def head(n_cls):
        """[N, 768] hidden at [CLS] → logits [N, 2]."""
        pooled = np.tanh(n_cls.astype(np.float64) @ Wp + bp)
        return pooled @ Wc + bc

    # Client-side divergence guard. tanh saturates, so a blown-up [CLS] state can
    # still give in-range logits; the pre-activation bound catches it.
    base, _, start_s = task.partition("_b")
    bound = load_guard(base)

    def accept(n_cls):
        """[N, 768] decrypted [CLS] → bool [N], False for inputs to reject."""
        x = n_cls.astype(np.float64)
        ok = np.isfinite(x).all(-1)
        if bound is None:
            return ok
        with np.errstate(all="ignore"):
            z = x @ Wp + bp
            logits = np.tanh(z) @ Wc + bc
            ok &= (np.abs(z).max(-1) <= bound[0]) & (np.abs(logits).max(-1) <= bound[1])
        return ok

    # A batch directory is named <task>_b<start>: same weights, but its labels
    # are the slice of the split that starts at <start>.
    start = int(start_s) if start_s.isdigit() else 0
    if base not in GLUE_SUBSET:
        print(f"unknown task {task!r}")
        return 2

    labels, n_full = load_labels(base, start)
    n_real = min(N, n_full - start)

    if bound is None:
        print(f"guard: finite check only (no {base} entry in {DATA / 'guard_bounds.json'}; "
              f"run dump_guard_bounds.py)")
    if args.full:
        return score_full(task, n_full, head, accept, bound)

    chain = DATA / task / "he_chain"
    cref = DATA / task / "cascade_ref"

    rows, n_rej, pred11 = [], 0, None
    for i in range(N_LAYERS):
        he_n_p, ref_n_p = chain / f"layer{i}_he_n.npy", cref / f"layer{i}_ref_n.npy"
        if not he_n_p.exists() or not ref_n_p.exists():
            missing = "he_n" if not he_n_p.exists() else "ref_n"
            print(f"  layer {i:2d}: MISSING ({missing}) — skip")
            continue
        he_n, ref_n = np.load(he_n_p), np.load(ref_n_p)

        cos_a = mean_a = float("nan")
        he_a_p, ref_a_p = chain / f"layer{i}_he_a.npy", cref / f"layer{i}_ref_a.npy"
        if he_a_p.exists() and ref_a_p.exists():
            he_a, ref_a = np.load(he_a_p), np.load(ref_a_p)
            cos_a = cos(he_a, ref_a)
            mean_a = float(np.mean(np.abs(he_a - ref_a)))

        pred_he = head(he_n[:, 0, :]).argmax(-1)
        if i == N_LAYERS - 1:   # the real classifier path: apply the guard
            ok = accept(he_n[:, 0, :])
            pred_he, n_rej = np.where(ok, pred_he, -1), int((~ok).sum())
            pred11 = pred_he
        pred_ref = head(ref_n[:, 0, :]).argmax(-1)
        rows.append(dict(layer=i,
                         cos_n=cos(he_n, ref_n), cos_a=cos_a, mean_abs_a=mean_a,
                         acc_HE=float((pred_he == labels).mean()),
                         acc_ref=float((pred_ref == labels).mean()),
                         agree=float((pred_he == pred_ref).mean()),
                         hit_HE=int((pred_he == labels).sum()),
                         hit_ref=int((pred_ref == labels).sum()),
                         n=int(labels.size)))

    print(f"\n=== {task}  per-layer (N={N}, head=probe except layer {N_LAYERS - 1}) ===")
    print(f"{'L':>2} {'cos_n':>7} {'cos_a':>7} {'mean|e|a':>9} {'acc_HE':>7} {'acc_ref':>8} {'agree':>6}")
    for r in rows:
        print(f"{r['layer']:>2} {r['cos_n']:>7.4f} {r['cos_a']:>7.4f} {r['mean_abs_a']:>9.4f} "
              f"{r['acc_HE']:>7.4f} {r['acc_ref']:>8.4f} {r['agree']:>6.4f}")
    if rows:
        fr = rows[-1]
        n = fr["n"]
        print(f"\n  accuracy (encrypted)  {fr['hit_HE']}/{n} correct  = {100*fr['acc_HE']:.2f}%")
        print(f"  accuracy (plaintext)  {fr['hit_ref']}/{n} correct  = {100*fr['acc_ref']:.2f}%")
        print(f"  gap                   {100*(fr['acc_HE'] - fr['acc_ref']):+.2f} pp"
              f"   (same prediction on {100*fr['agree']:.1f}% of inputs)")
        if fr["layer"] == N_LAYERS - 1:
            print(f"  guard rejected        {n_rej}/{n} inputs (counted as wrong)")
        hp = chain / "head_logits_he.npy"
        if hp.exists() and pred11 is not None:
            hh = head_preds(hp, N, bound)
            print(f"  encrypted head        {int((hh == labels).sum())}/{n} correct  = "
                  f"{100 * (hh == labels).mean():.2f}%   (same prediction as the client-side "
                  f"head on {int((hh == pred11).sum())}/{n}; guard rejected {int((hh < 0).sum())})")
        rng = (f"the first {n_real}" if start == 0
               else f"samples {start}-{start + n_real - 1}")
        print(f"\n  Evaluated on {rng} of {n_full} {base} validation samples.")
        if n_real < n:
            print(f"  This batch has {n_real} real inputs; the rest repeat them to fill "
                  f"the {n}-input ciphertext batch and are excluded by --full scoring.")
        else:
            print(f"  One ciphertext batch holds exactly {n} inputs, so one run covers {n} samples.")
        print(f"  The plaintext column is those same {n} samples through the unencrypted model.")

    out_csv = chain / "per_layer_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "cos_n", "cos_a", "mean_abs_a",
                                          "acc_HE", "acc_ref", "agree",
                                          "hit_HE", "hit_ref", "n"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

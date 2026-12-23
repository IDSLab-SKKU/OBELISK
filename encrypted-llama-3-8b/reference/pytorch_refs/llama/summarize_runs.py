#!/usr/bin/env python3
"""Summaries over finished LLaMA-3-8B runs (run_llama.sh tally | timing | peak | ablation-report).

  summarize_runs.py tally    <runs dir> <batch data dir>   accuracy, same predictions and near-tie gaps per batch,
                                                           per task and over all tasks (encrypted vs float64 plaintext)
  summarize_runs.py timing   <runs dir> [batch ...]        per decoder layer index, the fastest time over the given
                                                           batches (default: every <task>_b<k> run), summed over the
                                                           32 layers and divided by the 256 prompts of a batch
  summarize_runs.py peak     <runs dir> [batch ...]        largest device memory in use (nvidia-smi, sampled every 5 s)
  summarize_runs.py ablation <runs dir>                    layer time of each ablation row against the full row

A run directory is <runs dir>/<task>_b<k>/ (run.log, preds.csv, last_hidden.npy, nvsmi.log) and a batch directory is
<batch data dir>/<task>_b<k>/ with f64/{pred,logits,hidden_lasttok_pre}.npy from f64_reference.py.
"""
import csv
import glob
import os
import re
import sys

import numpy as np

TASKS = ("sst2", "rte", "mrpc", "arc_easy")
NAMES = {"sst2": "SST-2", "rte": "RTE", "mrpc": "MRPC", "arc_easy": "ARC-Easy"}
BATCH = 256


def batches(runs):
    out = []
    for t in TASKS:
        for d in sorted(glob.glob(os.path.join(runs, f"{t}_b[0-9]*"))):
            b = os.path.basename(d)
            if re.fullmatch(rf"{t}_b\d+", b):
                out.append((t, b))
    return out


def f1(p, l):
    tp = int(((p == 1) & (l == 1)).sum()); fp = int(((p == 1) & (l == 0)).sum()); fn = int(((p == 0) & (l == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn)


def tally(runs, data):
    agg = {}
    for t, b in batches(runs):
        r = os.path.join(runs, b)
        if not os.path.exists(os.path.join(r, "preds.csv")):
            print(f"{b:12s} no preds.csv (run not finished)")
            continue
        rows = list(csv.DictReader(open(os.path.join(r, "preds.csv"))))
        n = len(rows)
        lab = np.array([int(x["label"]) for x in rows]); he = np.array([int(x["he_pred"]) for x in rows])
        f = os.path.join(data, b, "f64")
        fp = np.load(os.path.join(f, "pred.npy"))[:n]
        lg = np.load(os.path.join(f, "logits.npy"))[:n].astype(float)
        s = np.sort(lg, 1); gap = s[:, -1] - s[:, -2]
        cos = ""
        hp = os.path.join(f, "hidden_lasttok_pre.npy"); hh = os.path.join(r, "last_hidden.npy")
        if os.path.exists(hp) and os.path.exists(hh):
            H = np.load(hh)[:n].astype(float)
            F = np.load(hp, mmap_mode="r"); F = np.asarray(F[:n, -1] if F.ndim == 3 else F[:n], dtype=float)
            c = (H * F).sum(1) / np.linalg.norm(H, axis=1) / np.linalg.norm(F, axis=1)
            cos = f" cos_mean={c.mean():.6f} cos_min={c.min():.6f}"
        flips = np.where(he != fp)[0]
        print(f"{b:12s} n={n:3d} HE={int((he == lab).sum()):3d} f64={int((fp == lab).sum()):3d} "
              f"same={int((he == fp).sum()):3d}{cos} flipgaps={np.round(gap[flips], 4).tolist()}")
        a = agg.setdefault(t, {"lab": [], "he": [], "fp": []})
        a["lab"] += lab.tolist(); a["he"] += he.tolist(); a["fp"] += fp.tolist()
    print()
    print(f"{'Task (inputs)':22s} {'Plaintext (%)':>14s} {'Encrypted (%)':>14s} {'Same prediction':>16s}")
    tot = {"n": 0, "he": 0, "fp": 0, "same": 0}
    for t in TASKS:
        if t not in agg:
            continue
        l, h, p = (np.array(agg[t][k]) for k in ("lab", "he", "fp"))
        n = len(l); nh = int((h == l).sum()); nf = int((p == l).sum()); ns = int((h == p).sum())
        lab_t = f"{NAMES[t]} ({n})"; same_t = f"{ns}/{n}"
        print(f"{lab_t:22s} {100 * nf / n:14.2f} {100 * nh / n:14.2f} {same_t:>16s}")
        if t == "mrpc":
            print(f"{'MRPC, F1':22s} {100 * f1(p, l):14.2f} {100 * f1(h, l):14.2f}")
        for k, v in (("n", n), ("he", nh), ("fp", nf), ("same", ns)):
            tot[k] += v
    if tot["n"]:
        n = tot["n"]
        lab_all = f"All ({n})"; same_all = f"{tot['same']}/{n}"
        print(f"{lab_all:22s} {100 * tot['fp'] / n:14.2f} {100 * tot['he'] / n:14.2f} {same_all:>16s}")


def layer_times(r):
    """{layer index: seconds} from a run directory's logs ([dl] layer_out ... total=)."""
    times = {}
    logs = sorted(glob.glob(os.path.join(r, "run.log")) + glob.glob(os.path.join(r, "try*.log")))
    for log in logs:
        cur = None
        for line in open(log, errors="replace"):
            m = re.search(r"\[dl\] layer (\d+)\s+x L=", line)
            if m:
                cur = int(m.group(1)); continue
            m = re.search(r"\[dl\] layer_out .*total=([\d.]+) s", line)
            if m and cur is not None:
                t = float(m.group(1))
                times[cur] = min(t, times.get(cur, t))
    return times


def pick(runs, names):
    if names:
        return [os.path.join(runs, b) for b in names]
    return [os.path.join(runs, b) for _, b in batches(runs)]


def timing(runs, names):
    best = {}
    for r in pick(runs, names):
        lt = layer_times(r)
        print(f"{os.path.basename(r):12s} layers {len(lt):2d}  sum {sum(lt.values()):10.1f} s")
        for l, t in lt.items():
            best[l] = min(t, best.get(l, t))
    if not best:
        print("no layer times found"); return
    s = sum(best.values())
    print(f"layer indices {len(best)}; fastest per layer {min(best.values()):.1f}-{max(best.values()):.1f} s")
    print(f"32 decoder layers, fastest time per layer summed: {s:.1f} s per batch of {BATCH} = {s / BATCH:.1f} s per prompt")


def peak(runs, names):
    top = (0, "")
    for r in pick(runs, names):
        p = os.path.join(r, "nvsmi.log")
        if not os.path.exists(p):
            continue
        m = 0
        for line in open(p, errors="replace"):
            f = [x.strip() for x in line.split(",")]
            if len(f) > 1 and f[1].isdigit():
                m = max(m, int(f[1]))
        print(f"{os.path.basename(r):12s} {m:7d} MiB = {m / 1024:.2f} GiB")
        top = max(top, (m, os.path.basename(r)))
    print(f"peak {top[0]} MiB = {top[0] / 1024:.1f} GiB ({top[1]})")


def ablation(runs):
    rows = sorted(d for d in glob.glob(os.path.join(runs, "abl_*")) if os.path.isdir(d))
    ref = None
    full = os.path.join(runs, "abl_full")
    if os.path.isdir(full):
        lt = layer_times(full)
        ref = lt.get(0)
    for d in rows:
        lt = layer_times(d); name = os.path.basename(d)[4:]
        logs = "".join(open(p, errors="replace").read() for p in glob.glob(os.path.join(d, "run.log")))
        oom = re.search(r"out of memory|cudaErrorMemoryAllocation", logs, re.I) is not None
        if 0 in lt:
            rel = f"  x{lt[0] / ref:.3f} ({100 * (lt[0] / ref - 1):+.1f}%)" if ref else ""
            print(f"{name:8s} layer 0 {lt[0]:8.1f} s{rel}")
        else:
            print(f"{name:8s} {'out of memory' if oom else 'no finished layer'}")


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(2)
    cmd, runs, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if cmd == "tally":
        tally(runs, rest[0] if rest else "data/llama_glue")
    elif cmd == "timing":
        timing(runs, rest)
    elif cmd == "peak":
        peak(runs, rest)
    elif cmd == "ablation":
        ablation(runs)
    else:
        print(__doc__); sys.exit(2)


if __name__ == "__main__":
    main()

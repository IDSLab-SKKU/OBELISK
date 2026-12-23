#!/usr/bin/env python3
"""Aggregate a fullval run into one summary table (numpy only).

    python3 fullval/aggregate.py --run <run dir> [--earlier <npz> [--earlier-label TEXT]] [--twin <dir>]
    python3 fullval/aggregate.py --as-run <npz> --ref <dir> --out <dir> [--earlier <npz>] [--twin <dir>]

--run reads <run>/batches/<batch>/preds.tsv (fullval.py) and the references in <run>/ref/:
labels_<task>.npy and plain64_<task>.npz (plain64.py), head_<task>/ (the folded pooler and classifier)
and guard_bounds.json. --as-run instead takes decrypted layer-11 [CLS] states of an earlier run, one
array <batch>__cls of shape [256, 768] per batch, through the same client-side head and guard; it
checks the aggregation against a run whose numbers are known.

Per task: correct counts (MRPC also F1), agreement with the float64 plaintext model per example, the
exact McNemar test against it, and, with --earlier, agreement with and McNemar against an earlier run.
--twin adds agreement with the deterministic unencrypted twin (twin_eval.py: <dir>/deployed_sm2fix_<task>.npz).
Writes summary.md, summary.json and per_example.tsv.
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from clientside import GUARD_FACTOR, head  # noqa: E402  (the same head and guard as the client)

TASKS = {"sst2": 872, "qnli": 5463, "rte": 277, "mrpc": 408}
ORDER = ("sst2", "qnli", "rte", "mrpc")
B = 256


def batches(task):
    return [task if s == 0 else f"{task}_b{s}" for s in range(0, TASKS[task], B)]


def f1(p, y):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p != 1) & (y == 1)).sum())
    return 100.0 * 2 * tp / max(1, 2 * tp + fp + fn)


def mcnemar(a_ok, b_ok):
    """Exact two-sided McNemar test: b = a right and b wrong, c = a wrong and b right."""
    b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum()); n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return b, c, min(1.0, p)


def preds_from_cls(z, ref, task):
    """Client-side head + guard on decrypted [CLS] states (as clientside.py preds)."""
    d = ref / f"head_{task}"
    W = tuple(np.load(d / f"{n}.npy").astype(np.float64)
              for n in ("pooler_W_folded", "pooler_b_folded", "classifier_W", "classifier_b"))
    g = json.loads((ref / "guard_bounds.json").read_text())[task]
    zb, lb = GUARD_FACTOR * g["max_abs_preact"], GUARD_FACTOR * g["max_abs_logit"]
    pred = np.full(TASKS[task], -9, np.int64)
    for b in batches(task):
        key = f"{b}__cls"
        if key not in z.files:
            continue
        st = 0 if b == task else int(b.split("_b")[1])
        n = min(B, TASKS[task] - st)
        x = z[key][:n].astype(np.float64)
        pre, lg = head(x, W)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(x).all(-1) & (np.abs(pre).max(-1) <= zb) & (np.abs(lg).max(-1) <= lb)
        pred[st:st + n] = np.where(ok, lg.argmax(-1), -1)
    return pred


def load_run(run, task):
    """Encrypted predictions of a fullval run (-9 = batch not finished) and per-example metadata."""
    man = json.loads((run / "manifest.json").read_text()) if (run / "manifest.json").exists() else {}
    pred = np.full(TASKS[task], -9, np.int64)
    meta = [("", "", "", "")] * TASKS[task]
    for b in batches(task):
        p = run / "batches" / b / "preds.tsv"
        if not p.exists():
            continue
        info = man.get("batches", {}).get(b, {})
        att = info.get("attempts", [])
        last = att[-1] if att else {}
        rows = [l.rstrip("\n").split("\t") for l in open(p)][1:]
        for r in rows:
            i = int(r[0]); pred[i] = int(r[2])
            meta[i] = (b, str(last.get("n", "")), last.get("slot", ""), r[3])
    return pred, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=pathlib.Path)
    ap.add_argument("--as-run", type=pathlib.Path)
    ap.add_argument("--ref", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--earlier", type=pathlib.Path,
                    help="decrypted layer-11 [CLS] of an earlier run to compare with (npz of <batch>__cls)")
    ap.add_argument("--earlier-label", default="the run given with --earlier",
                    help="what the earlier run was, for the summary's note")
    ap.add_argument("--twin", type=pathlib.Path)
    ap.add_argument("--label", default="encrypted")
    a = ap.parse_args()
    if bool(a.run) == bool(a.as_run):
        ap.error("give exactly one of --run and --as-run")
    ref = a.ref or (a.run / "ref")
    out = a.out or a.run
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((a.run / "manifest.json").read_text()) if a.run and (a.run / "manifest.json").exists() else {}
    zrun = np.load(a.as_run) if a.as_run else None
    z_earlier = np.load(a.earlier) if a.earlier else None

    res, rows_all = {}, []
    for t in ORDER:
        if not (ref / f"labels_{t}.npy").exists():
            continue
        y = np.load(ref / f"labels_{t}.npy")
        P = np.load(ref / f"plain64_{t}.npz")
        p64, p32 = P["logits64"].argmax(1), P["logits32"].argmax(1)
        if zrun is not None:
            enc = preds_from_cls(zrun, ref, t); meta = [("", "", "", "")] * len(y)
        else:
            enc, meta = load_run(a.run, t)
        have = enc != -9
        if not have.any():
            continue
        earl = preds_from_cls(z_earlier, ref, t) if z_earlier is not None else None
        twin = None
        if a.twin and (a.twin / f"deployed_sm2fix_{t}.npz").exists():
            twin = np.load(a.twin / f"deployed_sm2fix_{t}.npz")["logits_G-LN-S"].argmax(1)
        m = have
        yy, ee = y[m], enc[m]
        ok_e, ok_p = ee == yy, p64[m] == yy
        r = {"n": int(m.sum()), "of": len(y), "correct": int(ok_e.sum()),
             "plain64_correct": int(ok_p.sum()), "plain32_correct": int((p32[m] == yy).sum()),
             "plain64_vs_plain32_differ": int((p64[m] != p32[m]).sum()),
             "agree_plain64": int((ee == p64[m]).sum()), "guard_rejected": int((ee < 0).sum())}
        r["mcnemar_vs_plain64"] = dict(zip(("b", "c", "p"), mcnemar(ok_e, ok_p)))
        if t == "mrpc":
            r["f1"] = round(f1(ee, yy), 2); r["plain64_f1"] = round(f1(p64[m], yy), 2)
        if earl is not None:
            gg = earl[m]
            r["earlier_correct"] = int((gg == yy).sum()); r["agree_earlier"] = int((ee == gg).sum())
            r["mcnemar_vs_earlier"] = dict(zip(("b", "c", "p"), mcnemar(ok_e, gg == yy)))
            r["earlier_agree_plain64"] = int((gg == p64[m]).sum())
            if t == "mrpc":
                r["earlier_f1"] = round(f1(gg, yy), 2)
        if twin is not None:
            r["agree_twin"] = int((ee == twin[m]).sum())
        res[t] = r
        for i in np.flatnonzero(m):
            rows_all.append([t, i, y[i], enc[i], meta[i][3], p64[i], p32[i],
                             "" if earl is None else earl[i], "" if twin is None else twin[i],
                             meta[i][0], meta[i][1], meta[i][2]])

    if not res:
        raise SystemExit("no finished batch")
    tot = {k: sum(res[t][k] for t in res) for k in ("n", "of", "correct", "plain64_correct", "agree_plain64",
                                                     "guard_rejected")}
    if all("agree_earlier" in res[t] for t in res):
        tot["agree_earlier"] = sum(res[t]["agree_earlier"] for t in res)
        tot["earlier_correct"] = sum(res[t]["earlier_correct"] for t in res)
        tot["earlier_agree_plain64"] = sum(res[t]["earlier_agree_plain64"] for t in res)
    if all("agree_twin" in res[t] for t in res):
        tot["agree_twin"] = sum(res[t]["agree_twin"] for t in res)

    def pct(x, n):
        return f"{100.0 * x / n:.2f}"

    def mc(d):
        return f"{d['b']} / {d['c']}, p = {d['p']:.3g}"

    g = all("agree_earlier" in res[t] for t in res)
    hdr = ["Task", "n", f"Correct ({a.label})", "Correct (float64 plaintext)", "Δ pp",
           "Same prediction as plaintext", "McNemar vs plaintext (b / c, exact p)"]
    if g:
        hdr += ["Correct (earlier run)", "Same prediction as the earlier run",
                "McNemar vs the earlier run (b / c, exact p)"]
    hdr += ["Guard rejected"]
    L = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for t in res:
        r = res[t]; n = r["n"]
        acc = f"{r['correct']} ({pct(r['correct'], n)})"
        pacc = f"{r['plain64_correct']} ({pct(r['plain64_correct'], n)})"
        if t == "mrpc":
            acc += f", F1 {r['f1']:.2f}"; pacc += f", F1 {r['plain64_f1']:.2f}"
        row = [t.upper() if t != "sst2" else "SST-2", f"{n}" + ("" if n == r["of"] else f" of {r['of']}"),
               acc, pacc, f"{100.0 * (r['correct'] - r['plain64_correct']) / n:+.2f}",
               f"{r['agree_plain64']} ({pct(r['agree_plain64'], n)})", mc(r["mcnemar_vs_plain64"])]
        if g:
            gc = f"{r['earlier_correct']}" + (f", F1 {r['earlier_f1']:.2f}" if t == "mrpc" else "")
            row += [gc, f"{r['agree_earlier']} ({pct(r['agree_earlier'], n)})", mc(r["mcnemar_vs_earlier"])]
        row += [str(r["guard_rejected"])]
        L.append("| " + " | ".join(row) + " |")
    n = tot["n"]
    row = ["Total", f"{n}" + ("" if n == tot["of"] else f" of {tot['of']}"), str(tot["correct"]),
           str(tot["plain64_correct"]), "", f"{tot['agree_plain64']} ({pct(tot['agree_plain64'], n)})", ""]
    if g:
        row += [str(tot["earlier_correct"]), f"{tot['agree_earlier']} ({pct(tot['agree_earlier'], n)})", ""]
    row += [str(tot["guard_rejected"])]
    L.append("| " + " | ".join(row) + " |")

    notes = []
    if man:
        c = man.get("config", {}).get("flags", {})
        ks = man.get("keyset", {})
        notes.append(f"Main secret Hamming weight {ks.get('main_hw_measured')} (measured on the client), ephemeral "
                     f"ModRaise secret weight {ks.get('eph_hw_logged')}; patches: "
                     + (", ".join(f"{x['name']} {x['sha256'][:12]}" for x in man.get("source", {}).get("patches", []))
                        or "none") + ".")
        notes.append(f"Configuration: GD={c.get('GD')} SSE={c.get('SSE')} SM2FIX={c.get('SM2FIX')} "
                     f"HEAD={c.get('HEAD')}, client-side head; one client key set "
                     f"{man.get('keyset', {}).get('id', '?')[:16]} for every batch; source {man.get('source', {}).get('hash', '?')[:16]}.")
        multi = {b: v for b, v in man.get("batches", {}).items() if len(v.get("attempts", [])) > 1}
        notes.append(f"Batches with more than one attempt: {len(multi)}"
                     + ("" if not multi else " (" + "; ".join(
                         f"{b}: " + ", ".join(f"#{x['n']} {x.get('result', '?')}" for x in v["attempts"])
                         for b, v in sorted(multi.items())) + ")") + ".")
    notes.append("b = encrypted right and the other wrong, c = encrypted wrong and the other right; exact two-sided "
                 "binomial test on b + c. A rejected input counts as wrong. The plaintext model is the public "
                 "checkpoint in float64 on the same tokenized validation inputs; the float32 checkpoint differs from "
                 f"it on {sum(res[t]['plain64_vs_plain32_differ'] for t in res)} of {n} inputs.")
    if g:
        notes.append(f"Earlier run: {a.earlier_label}; {tot['earlier_agree_plain64']} of {n} of its "
                     f"predictions agree with the float64 plaintext model.")
    if "agree_twin" in tot:
        notes.append(f"Same prediction as the deterministic unencrypted twin (twin_eval.py --deployed --sm2fix): "
                     f"{tot['agree_twin']} of {n}.")
    md = "# Full validation summary\n\n" + "\n".join(L) + "\n\n" + "\n".join(f"- {x}" for x in notes) + "\n"
    (out / "summary.md").write_text(md)
    (out / "summary.json").write_text(json.dumps({"tasks": res, "total": tot, "notes": notes}, indent=1))
    with open(out / "per_example.tsv", "w") as f:
        f.write("task\tidx\tlabel\tpred\tguard\tpred_plain64\tpred_plain32\tpred_earlier\tpred_twin\tbatch\tattempt\tslot\n")
        for r in rows_all:
            f.write("\t".join(map(str, r)) + "\n")
    print(md)


if __name__ == "__main__":
    main()

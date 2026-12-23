"""Provision every fixture the HE cascade needs for a task, in dependency order.

    python3 server/data/generator/provision.py --task sst2

Steps (each is skipped when its output already exists; --force redoes them):
    1. gen_thor_gelu_npy / gen_invsqrt_coeffs   polynomial coefficient tables
    2. dump_attention_fixtures                  layer-0 inputs + weights + oracles
    3. dump_folded_12L                          12-layer folded weights + head
    4. dump_cascade_fixtures                    per-layer plaintext reference
    5. dump_calib_fixture                       train-split calibration input

The softmax exp_c table ships with the repository (server/data/<task>/softmax_exp_c.npy) and is
not rebuilt here; README.md ("Calibration tables") gives the commands that rebuild it from
training data (calibrate_softmax_exp_c.py, he_calib_on_train.sh).

Needs network access on first run: HuggingFace checkpoints + the GLUE dataset.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path(__file__).resolve().parents[1]   # server/data


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(HERE / script), *args]
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="sst2", choices=["sst2", "qnli", "rte", "mrpc"])
    ap.add_argument("--force", action="store_true", help="regenerate even if present")
    ap.add_argument("--full", action="store_true",
                    help="also build the remaining 256-input batches so the whole "
                         "validation split can be evaluated (one extra directory "
                         "<task>_b<start> per batch)")
    args = ap.parse_args()
    t, force = args.task, args.force

    d = DATA / t
    def missing(rel: str) -> bool:
        return force or not (d / rel).exists()

    if force or not (DATA / "bert_base/layer0/weights/thor_gelu_p1_coeffs.npy").exists():
        run("gen_thor_gelu_npy.py")
    if force or not (DATA / "bert_base/layer0/weights/invsqrt_cheb_coeffs.npy").exists():
        run("gen_invsqrt_coeffs.py")
    if missing("layer0/inputs/bert_embed.npy"):
        run("dump_attention_fixtures.py", "--tasks", t, *(["--force"] if force else []))
    if missing("folded_12L/pooler_W_folded.npy"):
        run("dump_folded_12L.py", "--sources", t)
    if missing("cascade_ref/embedding.npy"):
        run("dump_cascade_fixtures.py", "--task", t)
    if missing("cascade_calib/embedding.npy"):
        run("dump_calib_fixture.py", "--task", t)

    if args.full:
        from datasets import load_dataset
        subset = {"sst2": "sst2", "qnli": "qnli", "rte": "rte", "mrpc": "mrpc"}[t]
        n_total = len(load_dataset("nyu-mll/glue", subset)["validation"])
        starts = list(range(256, n_total, 256))
        print(f"\n{t}: validation split has {n_total} samples -> "
              f"{len(starts) + 1} batches of 256")
        for st in starts:
            if force or not (DATA / f"{t}_b{st}" / "cascade_ref" / "embedding.npy").exists():
                run("dump_batch_fixture.py", "--task", t, "--start", str(st))
        print(f"\nrun the batches with:")
        print(f"    ./run.sh cascade {t} " + " ".join(f"{t}_b{st}" for st in starts))
        print(f"then score them together with:")
        print(f"    python3 server/data/generator/score_cascade.py --task {t} --full")

    exp_c = d / "softmax_exp_c.npy"
    if not exp_c.exists():
        print(f"\nWARNING: {exp_c} is missing — it ships with the repository. "
              "Restore it from git, or rebuild it from training data (README.md, "
              "\"Calibration tables\").", file=sys.stderr)
        return 1
    print(f"\nserver/data/{t} is ready — run: ./run.sh cascade {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

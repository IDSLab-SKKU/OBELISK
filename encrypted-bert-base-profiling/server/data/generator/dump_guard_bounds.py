"""Training-split bounds for the client-side divergence guard in score_cascade.py.

An approximation pushed outside its fitted domain can blow up or turn NaN inside
the encrypted encoder, and the server cannot see it. The client can: after
decryption it checks each input's head values against bounds measured on the
plaintext model, and rejects the input instead of reporting a label. This script
measures those bounds with the HF checkpoint on the TRAINING split only

    max_abs_preact   max |W_p h + b_p| over the 768 pooler units (before tanh)
    max_abs_logit    max |logit|

and writes server/data/guard_bounds.json. The pre-activation is the quantity that
matters: tanh saturates, so a blown-up [CLS] state can still give in-range logits.
It is the same in the folded space the client uses (folded pooler on the decrypted
[CLS]) as in the HF model, to about 1e-4.

SST-2 and QNLI use 8,192 training samples drawn with a fixed seed; RTE and MRPC use
the whole training split. Tokenization is the one the fixtures use (max length 128,
truncation). No validation sample is used.

    python3 server/data/generator/dump_guard_bounds.py
"""
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import MAXLEN, TASKS  # noqa: E402

OUT = HERE.parent / "guard_bounds.json"
NMAX = {"sst2": 8192, "qnli": 8192, "rte": None, "mrpc": None}   # None = whole training split
SEED = 20261014
NTHREADS = 6


def bounds(task, c):
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(c["ckpt"])
    m = AutoModelForSequenceClassification.from_pretrained(c["ckpt"]).eval()
    ds = load_dataset("nyu-mll/glue", c["glue"])["train"]
    n = len(ds) if NMAX[task] is None else min(NMAX[task], len(ds))
    idx = np.random.RandomState(SEED).permutation(len(ds))[:n] if NMAX[task] else np.arange(n)
    cols = [[ds[int(i)][f] for i in idx] for f in c["fields"]]
    L, Z = [], []
    hook = m.bert.pooler.dense.register_forward_hook(lambda mod, i, o: Z.append(o.double().numpy()))
    with torch.no_grad():
        for s in range(0, n, 64):
            enc = tok(*[col[s:s + 64] for col in cols], padding="max_length", truncation=True,
                      max_length=MAXLEN, return_tensors="pt")
            L.append(m(**enc).logits.double().numpy())
    hook.remove()
    L, Z = np.concatenate(L), np.concatenate(Z)
    assert np.isfinite(L).all() and np.isfinite(Z).all()
    return {"n_train": int(n), "train_split": len(ds),
            "max_abs_preact": float(np.abs(Z).max()), "max_abs_logit": float(np.abs(L).max())}


def main():
    torch.set_num_threads(NTHREADS)
    out = {"seed": SEED}
    for t, c in TASKS.items():
        t0 = time.time()
        out[t] = bounds(t, c)
        print(f"{t}: {out[t]}  ({time.time() - t0:.0f} s)", flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

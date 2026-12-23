"""Held-out calibration fixture for exp_c (and future range calibrations).

Takes the FIRST 256 samples of the GLUE TRAIN split (calibration never reads
the validation split), tokenizes exactly like
eval_he_faithful.run_task, and saves the BERT embedding + attention mask under
server/data/<task>/cascade_calib/.

Run: python3 server/data/generator/dump_calib_fixture.py --task rte
"""
import argparse, pathlib, sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE))
from _common import DT, DEV, MAXLEN, TASKS

DATA = pathlib.Path(__file__).resolve().parents[1]
N = 256


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rte", choices=list(TASKS.keys()))
    args = ap.parse_args()
    cfgt = TASKS[args.task]

    tok = AutoTokenizer.from_pretrained(cfgt["ckpt"])
    model = AutoModelForSequenceClassification.from_pretrained(cfgt["ckpt"]).eval().to(DEV)
    ds = load_dataset("nyu-mll/glue", cfgt["glue"])["train"]
    cols = [ds[f][:N] for f in cfgt["fields"]]
    enc = tok(*cols, padding="max_length", truncation=True,
              max_length=MAXLEN, return_tensors="pt")
    ii = enc["input_ids"].to(DEV)
    aa = enc["attention_mask"].to(DEV)
    tt = enc.get("token_type_ids")
    tt = tt.to(DEV) if tt is not None else None

    with torch.no_grad():
        emb = model.bert.embeddings(
            ii, token_type_ids=None if tt is None else tt).to(DT)

    out = DATA / args.task / "cascade_calib"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embedding.npy", emb.cpu().numpy().astype(np.float64))
    np.save(out / "mask.npy", aa.cpu().numpy().astype(np.float64))
    print(f"wrote {out}/embedding.npy {tuple(emb.shape)} + mask.npy {tuple(aa.shape)}"
          f"  (train[:{N}], held out from the validation eval fixture)")


if __name__ == "__main__":
    main()

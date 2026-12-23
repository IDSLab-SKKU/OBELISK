"""Generalized batch fixture for full-validation evaluation (multi-batch).

dump_tail_fixture.py only handles ONE tail batch (val[256:N], N≤512). For tasks
whose validation > 512 (e.g. SST-2 = 872 → 4 batches), this dumper builds ANY
256-row batch val[start:start+256] under server/data/<task>_b<start>/, with
the last partial batch cyclic-filled (filler rows discarded at scoring via
n_real). Same artifact set as dump_cascade_fixtures (embedding, mask, per-layer
faithful refs), so the bert-step runner works unchanged via --task <task>_b<start>.

Run: python3 dump_batch_fixture.py --task sst2 --start 256
"""
import argparse, pathlib, shutil, sys
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE))
import eval_he_faithful as ehf
from _common import DT, DEV, MAXLEN, TASKS

DATA = pathlib.Path(__file__).resolve().parents[1]
B, S, H = 256, 128, 768


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sst2", choices=list(TASKS.keys()))
    ap.add_argument("--start", type=int, required=True, help="batch start index into the split")
    ap.add_argument("--split", default="validation", choices=["validation", "train"],
                    help="train = HE-on-train calibration fixtures (output dir <task>_train_b<start>); "
                         "validation = eval fixtures (<task>_b<start>). NEVER calibrate on validation.")
    args = ap.parse_args()
    cfgt = TASKS[args.task]
    start = args.start
    tag = f"{args.task}_train_b{start}" if args.split == "train" else f"{args.task}_b{start}"

    ds = load_dataset("nyu-mll/glue", cfgt["glue"])[args.split]
    n_total = len(ds)
    if start >= n_total:
        sys.exit(f"{args.task}: start {start} >= {args.split} {n_total}")
    n_real = min(B, n_total - start)                  # real rows in this batch
    real_ids = list(range(start, start + n_real))
    # rows [0:n_real] = real split[start:start+n_real]; rows [n_real:B] = cyclic
    # repeat of the real rows (valid samples, in-calibration sigma; discarded at
    # scoring). Same anti-divergence trick as dump_tail_fixture.
    idx = [real_ids[r % n_real] for r in range(B)]
    print(f"{tag}: rows [0:{n_real}] = {args.split}[{start}:{start+n_real}]; "
          f"rows [{n_real}:{B}] = cyclic repeat (discarded at scoring)")

    tok = AutoTokenizer.from_pretrained(cfgt["ckpt"])
    model = AutoModelForSequenceClassification.from_pretrained(cfgt["ckpt"]).eval().to(DEV)
    cols = [[ds[f][i] for i in idx] for f in cfgt["fields"]]
    enc = tok(*cols, padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    ii = enc["input_ids"].to(DEV); aa = enc["attention_mask"].to(DEV)
    tt = enc.get("token_type_ids"); tt = tt.to(DEV) if tt is not None else None
    with torch.no_grad():
        emb = model.bert.embeddings(ii, token_type_ids=None if tt is None else tt).to(DT)
    mask = aa.to(DT)

    bdir = DATA / tag
    cref = bdir / "cascade_ref"
    cref.mkdir(parents=True, exist_ok=True)
    np.save(cref / "embedding.npy", emb.cpu().numpy().astype(np.float64))
    np.save(cref / "mask.npy", mask.cpu().numpy().astype(np.float64))
    np.save(cref / "labels_tail.npy", np.array([ds["label"][i] for i in idx], dtype=np.int64))
    np.save(cref / "n_real.npy", np.array([n_real], dtype=np.int64))

    ehf.LN_MODE = "hybrid"; ehf.MASK_ON = True
    layers, pooler, classifier = ehf.load_folded(args.task)
    km = mask.reshape(B, 1, 1, S)
    X_n = X_a = emb
    with torch.no_grad():
        for i, w in enumerate(layers):
            Q = X_n @ w["W_Q"] + w["b_Q"]; K = X_n @ w["W_K"] + w["b_K"]; V = X_n @ w["W_V"] + w["b_V"]
            Qh = Q.reshape(B, S, 12, 64).permute(0, 2, 1, 3)
            Kh = K.reshape(B, S, 12, 64).permute(0, 2, 1, 3)
            Vh = V.reshape(B, S, 12, 64).permute(0, 2, 1, 3)
            P = torch.nan_to_num(ehf.softmax_he(Qh @ Kh.transpose(-1, -2), i, km), nan=0.0)
            O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
            n1, a1 = ehf.ln_he(X_a + O, w["LN1_gamma"], w["LN1_beta"],
                               ehf.LN1_A, ehf.LN1_B, ehf.LN1_NEWTON, wide=ehf._ln1_wide(i))
            s = n1 @ w["W_inter"] + w["b_inter"] * (1.0 / 64.0)
            G = ehf.gelu_he(s)
            n2, a2 = ehf.ln_he(a1 + G @ w["W_outer"] + w["b_outer"],
                               w["LN2_gamma"], w["LN2_beta"],
                               ehf.LN2_A, ehf.LN2_B, ehf.LN2_NEWTON, wide=ehf._ln2_wide(i))
            X_n, X_a = n2, a2
            np.save(cref / f"layer{i}_ref_n.npy", X_n.cpu().numpy())
            np.save(cref / f"layer{i}_ref_a.npy", X_a.cpu().numpy())

    f12 = bdir / "folded_12L"
    if not f12.exists():
        f12.symlink_to((DATA / args.task / "folded_12L").resolve())
    shutil.copy(DATA / args.task / "softmax_exp_c.npy", bdir / "softmax_exp_c.npy")
    (bdir / "he_chain").mkdir(exist_ok=True)
    print(f"wrote {cref} (n_real={n_real}); folded_12L symlinked; exp_c copied. "
          f"Next: --bert-keygen --task {tag}")


if __name__ == "__main__":
    main()

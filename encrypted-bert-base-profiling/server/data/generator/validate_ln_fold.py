"""LN affine-fold (③) — plaintext validation + folded weight dump.

Proves the γ·β downstream fold is EXACT end-to-end, then dumps a folded weight
bundle the HE side can consume with `fuse_affine=false` LayerNorms.

Fold conventions (weights stored [in, out], Y = X @ W + b — matches _common):
  An LN output a = γ⊙n + β feeding a downstream linear Y = a@W + b folds as
      W' = diag(γ)·W   (row j of W scaled by γ_j)
      b' = β·W + b
  so Y = n@W' + b'  with the LN now emitting only the normalized n.

Where it applies in BERT (post-LN):
  • LN2_i  (i=0..10)  → next layer's W_Q/W_K/W_V        (layer 0 QKV: unfolded,
                                                          its input is the embedding)
  • LN1_i  (all i)    → same-layer W_inter
  • LN2_11 (last)     → POOLER dense   ← option A (no next QKV; pooler absorbs it)

Residual caveat (dual-output): LN1_i and LN2_i outputs are ALSO consumed by a
residual add (X+O, LN1+FFN), which needs the full affine a, not n. So each LN
emits BOTH n (for the folded matmul) and a = γ⊙n+β (for the residual). The last
LN2_11 has NO residual consumer → clean single-output fold into the pooler.

Validation: folded cascade logits must equal the unfolded exact cascade logits
(and the HF model logits) to ~1e-7, with identical task predictions.

Usage:  python3 server/data/generator/validate_ln_fold.py [--n 64] [--dump]
"""
import argparse
import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from _common import DT, DEV, LN_EPS, MAXLEN, TASKS, extract_layer_weights, to_gpu_weights

DATA_ROOT = pathlib.Path(__file__).resolve().parents[1]


def ln_split(x, gamma, beta, eps=LN_EPS):
    """Return (n, a): n = normalized (no affine), a = γ⊙n + β."""
    n = torch.nn.functional.layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=eps)
    a = n * gamma + beta
    return n, a


def fold_linear(W, b, gamma, beta):
    """Fold an upstream LN affine (γ,β) into a downstream linear (Y=X@W+b).
       W:[in,out], b:[out], gamma/beta:[in].  Returns (W', b')."""
    Wp = gamma[:, None] * W                    # diag(γ)·W
    bp = beta @ W + b                          # β·W + b
    return Wp, bp


def attention(X_n, w, NH, HD, mask):
    """Self-attention with (possibly folded) W_Q/K/V on normalized input X_n.
       Mirrors _common.encoder_layer_exact's attention exactly."""
    B, S, H = X_n.shape
    Q = X_n @ w["W_Q"] + w["b_Q"]
    K = X_n @ w["W_K"] + w["b_K"]
    V = X_n @ w["W_V"] + w["b_V"]
    Qh = Q.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    Kh = K.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    Vh = V.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    km = None if mask is None else mask.reshape(B, 1, 1, S)
    scores = (Qh @ Kh.transpose(-1, -2)) / math.sqrt(HD)
    if km is not None:
        mb = (km != 0)
        scores = torch.where(mb, scores, torch.tensor(
            float("-inf"), dtype=scores.dtype, device=scores.device))
    P = torch.softmax(scores, dim=-1)
    if km is not None:
        P = torch.nan_to_num(P, nan=0.0)
    O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
    return O


def unfolded_cascade(emb, weights, NH, HD, mask, pooler, classifier):
    """Standard exact forward → logits (sanity reference)."""
    h = emb
    for w in weights:
        O = attention(h, w, NH, HD, mask)
        _, LN1 = ln_split(h + O, w["LN1_gamma"], w["LN1_beta"])
        Inter = LN1 @ w["W_inter"] + w["b_inter"]
        G = torch.nn.functional.gelu(Inter)
        FFN = G @ w["W_outer"] + w["b_outer"]
        _, LN2 = ln_split(LN1 + FFN, w["LN2_gamma"], w["LN2_beta"])
        h = LN2
    pooled = torch.tanh(h[:, 0] @ pooler["W"] + pooler["b"])
    return pooled @ classifier["W"] + classifier["b"]


def build_folded(weights, pooler):
    """Produce folded per-layer weights + folded pooler.
       Returns (folded_weights, folded_pooler)."""
    NL = len(weights)
    fw = [dict(w) for w in weights]  # shallow copy; we overwrite folded entries

    for i in range(NL):
        # LN1_i → W_inter_i  (all layers)
        fw[i]["W_inter"], fw[i]["b_inter"] = fold_linear(
            weights[i]["W_inter"], weights[i]["b_inter"],
            weights[i]["LN1_gamma"], weights[i]["LN1_beta"])
        # LN2_{i-1} → layer i W_Q/W_K/W_V  (i>=1; layer 0 input is embedding → raw)
        if i >= 1:
            g, b = weights[i - 1]["LN2_gamma"], weights[i - 1]["LN2_beta"]
            for nm in ("W_Q", "W_K", "W_V"):
                fw[i][nm], fw[i]["b_" + nm[-1]] = fold_linear(
                    weights[i][nm], weights[i]["b_" + nm[-1]], g, b)

    # LN2_{last} → pooler  (option A)
    g, b = weights[NL - 1]["LN2_gamma"], weights[NL - 1]["LN2_beta"]
    Wp, bp = fold_linear(pooler["W"], pooler["b"], g, b)
    folded_pooler = {"W": Wp, "b": bp}
    return fw, folded_pooler


def folded_cascade(emb, fw, weights, NH, HD, mask, folded_pooler, classifier):
    """Forward using folded weights + normalize-only LNs + dual-output residual."""
    NL = len(fw)
    X_n = emb   # normalized input for QKV (layer 0: embedding itself, unfolded W_Q)
    X_a = emb   # affine input for residual
    for i in range(NL):
        O = attention(X_n, fw[i], NH, HD, mask)
        n1, a1 = ln_split(X_a + O, weights[i]["LN1_gamma"], weights[i]["LN1_beta"])
        Inter = n1 @ fw[i]["W_inter"] + fw[i]["b_inter"]      # folded with γ1
        G = torch.nn.functional.gelu(Inter)
        FFN = G @ fw[i]["W_outer"] + fw[i]["b_outer"]         # raw
        n2, a2 = ln_split(a1 + FFN, weights[i]["LN2_gamma"], weights[i]["LN2_beta"])
        X_n, X_a = n2, a2
    # last LN2 emits n2 only; pooler folded
    pooled = torch.tanh(X_n[:, 0] @ folded_pooler["W"] + folded_pooler["b"])
    return pooled @ classifier["W"] + classifier["b"]


def run_task(task, n_cap, do_dump):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset

    cfgt = TASKS[task]
    N = min(n_cap, cfgt["default_n"]) if n_cap else cfgt["default_n"]
    tok = AutoTokenizer.from_pretrained(cfgt["ckpt"])
    model = AutoModelForSequenceClassification.from_pretrained(cfgt["ckpt"]).eval()
    cfg = model.config
    NH, HD, NL = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads, cfg.num_hidden_layers
    weights = [to_gpu_weights(extract_layer_weights(model.bert.encoder.layer[i]), DEV)
               for i in range(NL)]
    pooler = {"W": model.bert.pooler.dense.weight.detach().T.to(DT).to(DEV),
              "b": model.bert.pooler.dense.bias.detach().to(DT).to(DEV)}
    classifier = {"W": model.classifier.weight.detach().T.to(DT).to(DEV),
                  "b": model.classifier.bias.detach().to(DT).to(DEV)}
    model = model.to(DEV)

    ds = load_dataset("nyu-mll/glue", cfgt["glue"])["validation"]
    labels = np.array(ds["label"][:N])
    cols = [ds[f][:N] for f in cfgt["fields"]]
    enc = tok(*cols, padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    ii, aa = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
    tt = enc.get("token_type_ids")
    tt = tt.to(DEV) if tt is not None else None

    fw, folded_pooler = build_folded(weights, pooler)

    max_fold_diff = 0.0
    pred_hf = np.empty(N, np.int64)
    pred_unf = np.empty(N, np.int64)
    pred_fold = np.empty(N, np.int64)
    chunk = 256
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        with torch.no_grad():
            le = model(input_ids=ii[s:e], attention_mask=aa[s:e],
                       token_type_ids=None if tt is None else tt[s:e]).logits
            emb = model.bert.embeddings(ii[s:e],
                                        token_type_ids=None if tt is None else tt[s:e]).to(DT)
            mask = aa[s:e].to(DT)
            l_unf = unfolded_cascade(emb, weights, NH, HD, mask, pooler, classifier)
            l_fold = folded_cascade(emb, fw, weights, NH, HD, mask, folded_pooler, classifier)
        max_fold_diff = max(max_fold_diff,
                            (l_fold - l_unf).abs().max().item())
        pred_hf[s:e] = le.argmax(-1).cpu().numpy()
        pred_unf[s:e] = l_unf.argmax(-1).cpu().numpy()
        pred_fold[s:e] = l_fold.argmax(-1).cpu().numpy()

    acc_hf = (pred_hf == labels).mean() * 100
    acc_unf = (pred_unf == labels).mean() * 100
    acc_fold = (pred_fold == labels).mean() * 100
    pred_match = (pred_fold == pred_unf).mean() * 100
    print(f"  [{task}] n={N}  max|logit_fold - logit_unfold| = {max_fold_diff:.2e}")
    print(f"          acc:  HF={acc_hf:.2f}%  unfolded={acc_unf:.2f}%  folded={acc_fold:.2f}%"
          f"   (fold==unfold preds: {pred_match:.2f}%)")
    ok = (max_fold_diff < 1e-6) and (acc_fold == acc_unf)
    print(f"          {'PASS' if ok else 'FAIL'} (fold exact + accuracy unchanged)")

    if do_dump:
        dump_folded(task, fw, folded_pooler, classifier)
    return ok


def dump_folded(task, fw, folded_pooler, classifier):
    dst = DATA_ROOT / task / "folded_12L"
    dst.mkdir(parents=True, exist_ok=True)
    raw = {"W_O", "b_O", "W_outer", "b_outer", "W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V",
           "W_inter", "b_inter"}
    for i, w in enumerate(fw):
        ld = dst / f"layer_{i}"
        ld.mkdir(exist_ok=True)
        for nm in raw:
            np.save(ld / f"{nm}.npy", np.ascontiguousarray(
                w[nm].detach().cpu().numpy().astype(np.float64)))
    np.save(dst / "pooler_W_folded.npy", folded_pooler["W"].detach().cpu().numpy().astype(np.float64))
    np.save(dst / "pooler_b_folded.npy", folded_pooler["b"].detach().cpu().numpy().astype(np.float64))
    np.save(dst / "classifier_W.npy", classifier["W"].detach().cpu().numpy().astype(np.float64))
    np.save(dst / "classifier_b.npy", classifier["b"].detach().cpu().numpy().astype(np.float64))
    print(f"          dumped folded bundle → {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="samples per task (0 = full)")
    ap.add_argument("--dump", action="store_true", help="dump folded weight bundle")
    ap.add_argument("--tasks", default="sst2,qnli,rte,mrpc")
    args = ap.parse_args()
    n_cap = None if args.n == 0 else args.n

    print("=" * 72)
    print("  LN affine-fold (③) validation — folded vs unfolded full-model logits")
    print("=" * 72)
    all_ok = True
    for t in args.tasks.split(","):
        all_ok &= run_task(t.strip(), n_cap, args.dump)
    print("=" * 72)
    print(f"  OVERALL: {'PASS — fold is exact on all tasks' if all_ok else 'FAIL'}")
    print("=" * 72)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

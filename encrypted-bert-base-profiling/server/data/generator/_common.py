"""Shared utilities for obelisk/moai/thor eval_4task.py scripts.

Provides:
  - TASKS dict (SST-2, QNLI, RTE, MRPC checkpoints)
  - extract_layer_weights / to_gpu_weights
  - run_glue_4tasks(encoder_layer_fn, label) — main GLUE driver. Takes an
    `encoder_layer_fn(h, weights, NH, HD, mask, layer_id) → h_out` and runs
    SST-2 / QNLI / RTE / MRPC. Returns dict of results.
"""
import math
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

DT = torch.float64
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAXLEN = 128
LN_EPS = 1e-12

TASKS = {
    "sst2": dict(ckpt="textattack/bert-base-uncased-SST-2", glue="sst2",
                 fields=("sentence",),              default_n=872),
    "qnli": dict(ckpt="textattack/bert-base-uncased-QNLI", glue="qnli",
                 fields=("question", "sentence"),   default_n=5463),
    "rte":  dict(ckpt="textattack/bert-base-uncased-RTE",  glue="rte",
                 fields=("sentence1", "sentence2"), default_n=277),
    "mrpc": dict(ckpt="textattack/bert-base-uncased-MRPC", glue="mrpc",
                 fields=("sentence1", "sentence2"), default_n=408),
}


def extract_layer_weights(layer):
    """HF BertLayer → dict of numpy weights (W in [in, out] form, Y = X @ W)."""
    a = layer.attention

    def T(lin):
        return lin.weight.detach().numpy().T.astype(np.float64)

    def b(lin):
        return lin.bias.detach().numpy().astype(np.float64)

    return {
        "W_Q": T(a.self.query),   "b_Q": b(a.self.query),
        "W_K": T(a.self.key),     "b_K": b(a.self.key),
        "W_V": T(a.self.value),   "b_V": b(a.self.value),
        "W_O": T(a.output.dense), "b_O": b(a.output.dense),
        "LN1_gamma": a.output.LayerNorm.weight.detach().numpy().astype(np.float64),
        "LN1_beta":  a.output.LayerNorm.bias.detach().numpy().astype(np.float64),
        "W_inter": T(layer.intermediate.dense), "b_inter": b(layer.intermediate.dense),
        "W_outer": T(layer.output.dense),       "b_outer": b(layer.output.dense),
        "LN2_gamma": layer.output.LayerNorm.weight.detach().numpy().astype(np.float64),
        "LN2_beta":  layer.output.LayerNorm.bias.detach().numpy().astype(np.float64),
    }


def to_gpu_weights(w, device):
    return {k: torch.as_tensor(v, dtype=DT, device=device) for k, v in w.items()}


def encoder_layer_exact(X, w, NH, HD, key_mask, layer_id):
    """Exact PyTorch BERT encoder layer using torch.softmax + F.layer_norm + F.gelu.
    Used as the "non-target" layer in single-layer mode (target layer uses poly)."""
    import math as _math
    B, S, H = X.shape
    Q = X @ w["W_Q"] + w["b_Q"]
    K = X @ w["W_K"] + w["b_K"]
    V = X @ w["W_V"] + w["b_V"]
    Qh = Q.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    Kh = K.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    Vh = V.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    km = None if key_mask is None else key_mask.reshape(B, 1, 1, S)
    scores = (Qh @ Kh.transpose(-1, -2)) / _math.sqrt(HD)
    if km is not None:
        mb = (km != 0)
        scores = torch.where(mb, scores,
                             torch.tensor(float("-inf"),
                                          dtype=scores.dtype, device=scores.device))
    P = torch.softmax(scores, dim=-1)
    if km is not None:
        # Zero out padded probs (rows summing to NaN otherwise)
        P = torch.nan_to_num(P, nan=0.0)
    O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
    LN1 = torch.nn.functional.layer_norm(
        X + O, (H,), weight=w["LN1_gamma"], bias=w["LN1_beta"], eps=LN_EPS)
    Inter = LN1 @ w["W_inter"] + w["b_inter"]
    G = torch.nn.functional.gelu(Inter)
    FFN = G @ w["W_outer"] + w["b_outer"]
    LN2 = torch.nn.functional.layer_norm(
        LN1 + FFN, (H,), weight=w["LN2_gamma"], bias=w["LN2_beta"], eps=LN_EPS)
    return LN2


def make_single_layer_encoder(poly_encoder_fn, target_layer_id=0):
    """Returns an encoder_layer function that applies poly_encoder_fn ONLY at
    target_layer_id, and exact PyTorch nonlinearities elsewhere. Use this to
    measure the accuracy impact of one layer's polynomial approximation in
    isolation (matches MOAI/THOR's `single_layer_test` design).
    """
    def wrapped(X, w, NH, HD, key_mask, layer_id):
        if layer_id == target_layer_id:
            return poly_encoder_fn(X, w, NH, HD, key_mask, layer_id)
        return encoder_layer_exact(X, w, NH, HD, key_mask, layer_id)
    return wrapped


def run_single_task(task_name, encoder_layer_fn, n_cap=None, chunk=512, label=""):
    """Run a single GLUE task end-to-end (exact BERT + poly cascade comparison).

    encoder_layer_fn(h, weights, NH, HD, mask, layer_id) → h_out
    Returns dict: {task, ae (exact acc), ap (poly acc), delta_pp, diverged}.
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset

    cfgt = TASKS[task_name]
    N = cfgt["default_n"] if n_cap is None else min(n_cap, cfgt["default_n"])
    tok = AutoTokenizer.from_pretrained(cfgt["ckpt"])
    model = AutoModelForSequenceClassification.from_pretrained(cfgt["ckpt"]).eval()
    cfg = model.config
    NH = cfg.num_attention_heads
    HD = cfg.hidden_size // NH
    NL = cfg.num_hidden_layers
    weights = [to_gpu_weights(extract_layer_weights(model.bert.encoder.layer[i]), DEV)
               for i in range(NL)]
    model = model.to(DEV)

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
    pred_poly = np.empty(N, np.int64)
    diverged = False
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        with torch.no_grad():
            le = model(input_ids=ii[s:e], attention_mask=aa[s:e],
                       token_type_ids=None if tt is None else tt[s:e]).logits
            emb = model.bert.embeddings(ii[s:e],
                                        token_type_ids=None if tt is None else tt[s:e])
            mask = aa[s:e].to(DT)
            h = emb.to(DT)
            for li in range(NL):
                h = encoder_layer_fn(h, weights[li], NH, HD, mask, li)
                if torch.isnan(h).any() or torch.isinf(h).any():
                    diverged = True
                    break
            if diverged:
                break
            pooled = model.bert.pooler(h.to(model.bert.pooler.dense.weight.dtype))
            lp = model.classifier(pooled)
        pred_exact[s:e] = le.argmax(dim=-1).cpu().numpy()
        pred_poly[s:e]  = lp.argmax(dim=-1).cpu().numpy()

    if diverged:
        return {"task": task_name, "n": N, "ae": float("nan"),
                "ap": float("nan"), "delta_pp": float("nan"), "diverged": True}

    ae = float((pred_exact == labels).mean())
    ap = float((pred_poly == labels).mean())
    return {"task": task_name, "n": N, "ae": ae, "ap": ap,
            "delta_pp": (ap - ae) * 100, "diverged": False}


def run_glue_4tasks(encoder_layer_fn, label="POLY", n_cap=None, tasks=None):
    """Run all 4 GLUE tasks. Prints summary table."""
    if tasks is None:
        tasks = ["sst2", "qnli", "rte", "mrpc"]
    print(f"\n{'='*72}")
    print(f"  GLUE 4-task evaluation: {label}   device={DEV}")
    print(f"{'='*72}")
    results = []
    for t in tasks:
        print(f"\n--- {t.upper()} ---", flush=True)
        r = run_single_task(t, encoder_layer_fn, n_cap=n_cap, label=label)
        results.append(r)
        if r["diverged"]:
            print(f"  >>> DIVERGED (NaN/inf)")
        else:
            print(f"  exact={r['ae']*100:.2f}%   poly={r['ap']*100:.2f}%   "
                  f"Δ={r['delta_pp']:+.2f}pp   n={r['n']}")
    # Summary
    print(f"\n{'='*72}")
    print(f"  SUMMARY ({label})")
    print(f"{'='*72}")
    print(f"  {'task':<8}{'n':>6}{'exact %':>10}{'poly %':>10}{'Δpp':>10}{'diverged':>11}")
    for r in results:
        if r["diverged"]:
            print(f"  {r['task']:<8}{r['n']:>6}{'nan':>10}{'nan':>10}{'nan':>10}{'YES':>11}")
        else:
            print(f"  {r['task']:<8}{r['n']:>6}{r['ae']*100:>9.2f} {r['ap']*100:>9.2f} "
                  f"{r['delta_pp']:>+9.2f} {'no':>10}")
    print()
    return results

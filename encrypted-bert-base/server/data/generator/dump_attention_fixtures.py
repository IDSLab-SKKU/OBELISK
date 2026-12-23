"""Dump per-dataset attention fixtures for OBELISK QKV/QKT/softmax-stage tests.

Produces, for each dataset in {sst2, qnli, rte, mrpc, benign}:

    server/data/{ds}/
        bert_embed.npy     X  [B=256, S=128, H=768] float64
        W_Q.npy / W_K.npy / W_V.npy   [768, 768] float64
        b_Q.npy / b_K.npy / b_V.npy   [768]      float64
        Y_Q.npy / Y_K.npy / Y_V.npy   [B, S, H]  float64 (= X @ W,  no bias —
                                                   matches pipeline::qkv_projection
                                                   which does not absorb bias)
        QKT_antidiag.npy   [NH=12, S, B, S] float64
        Probs_true_antidiag.npy [NH, S, B, S] float64 — true softmax over the i
                                                     (key) axis of QKT_antidiag,
                                                     used as a loose-gate
                                                     reference for HE softmax
                                                     (the HE block also runs a
                                                     poly approx, so expect a
                                                     small gap).
        config.json

W_Q / W_K / b_Q / b_K convention — mathematically-correct FULL fold:
  Apply qk_matrix_fold_scale = sqrt(1/(√HD·32)) = 1/16 (for sm1 layer 0) to
  BOTH W_Q/W_K *and* b_Q/b_K. Then
    Q' = X·W_Q_folded + b_Q_folded = (X·W_Q + b_Q)/16 = Q/16
    K' = K/16
    Q'·K'^T = Q·K^T / 256 = Q·K^T / (√HD·32)
  — the exact input contract for softmax_l13 with qk_folded_in_weights=true,
  with values in the polynomial's calibrated [-0.4, +0.4] domain.

  Note (2026-06-05): single_layer.cu does NO run-time folding anymore — the FULL
  fold (W_Q/W_K *and* b_Q/b_K) is baked into the VRAM-resident DevWeights via
  dump_folded_weights.py, which reuses these per-ds folded fixtures directly.
  (Earlier single_layer folded W only / left b unfolded, leaking a bias·bias term
  to ±2; that path is gone.) W_V / b_V are never folded.

For the four GLUE tasks the X is the BERT embedding of the first 256 validation
samples of that task, computed with the task's own fine-tuned checkpoint. For
"benign" the checkpoint is vanilla bert-base-uncased and X is torch.randn with
seed=42 (task-independent sanity).

Usage:
    python3 server/data/generator/dump_attention_fixtures.py
    python3 server/data/generator/dump_attention_fixtures.py --tasks sst2,benign
    python3 server/data/generator/dump_attention_fixtures.py --force
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

# Reuse TASKS + extract_layer_weights from sibling _common.py.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from _common import TASKS, extract_layer_weights  # noqa: E402

warnings.filterwarnings("ignore")

BATCH = 256
SEQ = 128
HIDDEN = 768
SEED_BENIGN = 42
NUM_HEADS = 12
HEAD_DIM = HIDDEN // NUM_HEADS  # 64

# Mirror of obelisk::blocks::softmax_l13::qk_matrix_fold_scale(layer=0, HD=64)
#   = sqrt(1 / (sqrt(HD) * 32))   →  sqrt(1/256) = 1/16
# Applied to BOTH W_Q and W_K so Q·K^T picks up 1/256 = 1/(√HD · 32).
QK_MATRIX_FOLD_SCALE_LAYER0 = math.sqrt(1.0 / (math.sqrt(HEAD_DIM) * 32.0))

REPO_ROOT = _HERE.parents[2]  # repo root
DEFAULT_OUT = REPO_ROOT / "server" / "data"


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _fixture_files() -> list[str]:
    return [
        "bert_embed.npy",
        "W_Q.npy", "W_K.npy", "W_V.npy",
        "b_Q.npy", "b_K.npy", "b_V.npy",
        "Y_Q.npy", "Y_K.npy", "Y_V.npy",
        "QKT_antidiag.npy",
        "Probs_true_antidiag.npy",
        "AttnOut.npy",
        "W_O.npy", "b_O.npy", "Y_O.npy",
        "ResAttn.npy",
        "LN1_gamma.npy", "LN1_beta.npy", "LN1.npy",
        "config.json",
    ]


def _already_dumped(out_dir: Path) -> bool:
    return all((out_dir / f).exists() for f in _fixture_files())


def _save_all(out_dir: Path, X, W, b, Y, QKT_antidiag, Probs_true_antidiag,
              AttnOut, W_O, b_O, Y_O, ResAttn,
              LN1_gamma, LN1_beta, LN1, meta: dict) -> None:
    # All arrays must be C-contiguous float64. extract_layer_weights() returns
    # transposed weights (W.T view), which stay fortran-order after
    # .astype(float64); the OBELISK npy reader rejects fortran_order=True.
    def c64(a):
        return np.ascontiguousarray(a, dtype=np.float64)

    # Split into inputs/ (embedding input), weights/ (model params), results/
    # (activation oracles) — matches the C++ check load paths.
    inp = out_dir / "inputs"; wts = out_dir / "weights"; res = out_dir / "results"
    for d in (inp, wts, res):
        d.mkdir(parents=True, exist_ok=True)
    np.save(inp / "bert_embed.npy", c64(X))
    for k in ("Q", "K", "V"):
        np.save(wts / f"W_{k}.npy", c64(W[k]))
        np.save(wts / f"b_{k}.npy", c64(b[k]))
        np.save(res / f"Y_{k}.npy", c64(Y[k]))
    np.save(res / "QKT_antidiag.npy", c64(QKT_antidiag))
    np.save(res / "Probs_true_antidiag.npy", c64(Probs_true_antidiag))
    np.save(res / "AttnOut.npy", c64(AttnOut))
    # Self-output projection stage: Y_O = AttnOut @ W_O + b_O.
    np.save(wts / "W_O.npy", c64(W_O))
    np.save(wts / "b_O.npy", c64(b_O))
    np.save(res / "Y_O.npy", c64(Y_O))
    # Residual addition (post-self-output): ResAttn = X + Y_O.
    np.save(res / "ResAttn.npy", c64(ResAttn))
    # LayerNorm1: LN(ResAttn) with per-hidden gamma/beta (weights) → LN1 (result).
    np.save(wts / "LN1_gamma.npy", c64(LN1_gamma))
    np.save(wts / "LN1_beta.npy",  c64(LN1_beta))
    np.save(res / "LN1.npy",       c64(LN1))
    with open(wts / "config.json", "w") as f:
        json.dump(meta, f, indent=2)


def _fold_qk(W: dict, b: dict) -> tuple[dict, dict]:
    """Fold qk_matrix_fold_scale into BOTH W_Q/W_K and b_Q/b_K (W_V, b_V
    untouched). This makes Q'·K'^T = Q·K^T / 256 exactly, putting softmax
    input in the polynomial's calibrated [-0.4, +0.4] domain."""
    a = QK_MATRIX_FOLD_SCALE_LAYER0
    W_out = {"Q": W["Q"] * a, "K": W["K"] * a, "V": W["V"]}
    b_out = {"Q": b["Q"] * a, "K": b["K"] * a, "V": b["V"]}
    return W_out, b_out


def _probs_true_antidiag(QKT_antidiag: np.ndarray) -> np.ndarray:
    """True attention-softmax over the i (key) axis of anti-diag QKT,
    semantically equivalent to bert_base/layer0/Probs_antidiag.npy.

    Convention match:
      • QKT_antidiag here is *post-fold* — values are raw Q·K^T / (√HD · 32)
        because W and b were both scaled by qk_matrix_fold_scale = 1/16.
      • The HE softmax_l13 block produces softmax(input · 32) after its
        poly(deg-15) → square → update_inv_D chain (poly ≈ exp(8x), then ×4
        on the exponent through squarings → exp(32x)).
      • The mathematical "true attention softmax" is softmax(raw_qkt / √HD)
        = softmax(post_fold_qkt · 32) — exactly what the HE block targets.

    So the reference must multiply post-fold values by 32 before softmax,
    or equivalently divide by 1/32. bert_base/layer0/Probs_antidiag.npy already
    uses this convention (raw qkt with /√HD divided).
    """
    x = QKT_antidiag * 32.0   # restore the implicit /√HD scaling stripped by full W+b fold
    xm = x.max(axis=1, keepdims=True)
    e = np.exp(x - xm)
    return e / e.sum(axis=1, keepdims=True)


def _qkt_antidiag(X: np.ndarray, W: dict, b: dict) -> np.ndarray:
    """Compute raw  (X·W_Q + b_Q) · (X·W_K + b_K)^T  per head, repacked in the
    anti-diagonal layout that pipeline::qkt produces:

        antidiag[h, i, b, sq] = scores[b, h, sq, (sq + i) mod S]

    No 1/√d_k scaling — qkt block produces raw logits; softmax absorbs scale.
    """
    B, S, H = X.shape  # 256, 128, 768
    NH, HD = NUM_HEADS, HEAD_DIM  # 12, 64

    Q = X @ W["Q"] + b["Q"]  # [B, S, H]
    K = X @ W["K"] + b["K"]
    # Reshape to per-head:  [B, S, NH, HD]  →  [B, NH, S, HD]
    Qh = Q.reshape(B, S, NH, HD).transpose(0, 2, 1, 3)  # [B, NH, S, HD]
    Kh = K.reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
    # scores[b, h, sq, sk] = Qh[b, h, sq, :] · Kh[b, h, sk, :]
    scores = np.einsum("bhqc,bhkc->bhqk", Qh, Kh, dtype=np.float64)  # [B, NH, S, S]

    # Anti-diag pack: antidiag[h, i, b, sq] = scores[b, h, sq, (sq + i) % S]
    antidiag = np.empty((NH, S, B, S), dtype=np.float64)
    sq_idx = np.arange(S)
    for i in range(S):
        sk_idx = (sq_idx + i) % S
        # scores[:, :, sq, sk_idx[sq]]  →  gather along last axis per sq
        # vectorized: result[b, h, sq] = scores[b, h, sq, sk_idx[sq]]
        gathered = scores[:, :, sq_idx, sk_idx]      # [B, NH, S]
        antidiag[:, i, :, :] = gathered.transpose(1, 0, 2)  # [NH, B, S]
    return antidiag


def _project(X: np.ndarray, W: dict, b: dict) -> dict:
    """Y_{Q,K,V} = X @ W   (no bias, matches pipeline::qkv_projection)."""
    return {k: X @ W[k] for k in ("Q", "K", "V")}


def _attn_out(X: np.ndarray, W: dict, b: dict) -> np.ndarray:
    """Reference AttnOut = concat_heads( softmax_true(QK^T/√HD) · V_with_bias ).

    Layout: [B, S, H] float64 — matches sm_v decrypt_tensor output.

    Convention:
      • Uses TRUE softmax (not poly approx) so this is the ideal reference
        for cosine/L∞ gating of the HE chain output.
      • V includes bias (b_V); W_V/b_V are NOT folded (only Q/K are).
      • softmax operates on raw Q·K^T/√HD (= post-fold values · 32, mirrors
        `_probs_true_antidiag`).
    """
    B, S, H = X.shape
    NH, HD = NUM_HEADS, HEAD_DIM

    Q = X @ W["Q"] + b["Q"]                              # [B, S, H]  post-fold
    K = X @ W["K"] + b["K"]
    V = X @ W["V"] + b["V"]                              # [B, S, H]  no fold on V

    Qh = Q.reshape(B, S, NH, HD).transpose(0, 2, 1, 3)   # [B, NH, S, HD]
    Kh = K.reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
    Vh = V.reshape(B, S, NH, HD).transpose(0, 2, 1, 3)

    scores = np.einsum("bhqc,bhkc->bhqk", Qh, Kh,
                       dtype=np.float64)                 # [B, NH, S, S] (post-fold)
    scores = scores * 32.0                               # undo 1/32 in W/b fold
    scores -= scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    Probs = e / e.sum(axis=-1, keepdims=True)            # [B, NH, S, S]

    AttnOut_h = np.einsum("bhqk,bhkc->bhqc", Probs, Vh,
                          dtype=np.float64)              # [B, NH, S, HD]
    AttnOut = AttnOut_h.transpose(0, 2, 1, 3).reshape(B, S, H)
    return AttnOut


def _glue_X(task: str, ckpt: str) -> np.ndarray:
    """Embed the first BATCH validation samples for `task` using `ckpt`."""
    from transformers import AutoTokenizer, AutoModel
    from datasets import load_dataset

    dev = _device()
    cfgt = TASKS[task]
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModel.from_pretrained(ckpt).eval().to(dev)

    ds = load_dataset("nyu-mll/glue", cfgt["glue"])["validation"]
    if len(ds) < BATCH:
        raise RuntimeError(
            f"task {task} validation set has only {len(ds)} samples (<{BATCH}); "
            "cannot fill BATCH"
        )
    cols = [ds[f][:BATCH] for f in cfgt["fields"]]
    enc = tok(*cols,
              padding="max_length", truncation=True,
              max_length=SEQ, return_tensors="pt")
    ii = enc["input_ids"].to(dev)
    tt = enc.get("token_type_ids")
    tt = tt.to(dev) if tt is not None else None

    with torch.no_grad():
        emb = model.embeddings(ii, token_type_ids=tt)
    X = emb.to(torch.float64).cpu().numpy()
    if X.shape != (BATCH, SEQ, HIDDEN):
        raise RuntimeError(
            f"task {task} embedding shape {X.shape} != ({BATCH}, {SEQ}, {HIDDEN})"
        )
    return X


def _benign_X() -> np.ndarray:
    g = torch.Generator().manual_seed(SEED_BENIGN)
    X = torch.randn(BATCH, SEQ, HIDDEN, generator=g, dtype=torch.float64)
    return X.numpy()


def _load_layer0_weights(ckpt: str) -> tuple[dict, dict, np.ndarray, np.ndarray,
                                              np.ndarray, np.ndarray]:
    """Return ({W_Q, W_K, W_V} [768,768], {b_Q, b_K, b_V} [768], W_O [768,768],
    b_O [768], LN1_gamma [768], LN1_beta [768]) for layer 0."""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(ckpt).eval()
    w = extract_layer_weights(model.encoder.layer[0])  # numpy float64
    W = {k: w[f"W_{k}"] for k in ("Q", "K", "V")}
    b = {k: w[f"b_{k}"] for k in ("Q", "K", "V")}
    W_O = w["W_O"]
    b_O = w["b_O"]
    LN1_gamma = w["LN1_gamma"]
    LN1_beta  = w["LN1_beta"]
    return W, b, W_O, b_O, LN1_gamma, LN1_beta


def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
               eps: float = 1e-12) -> np.ndarray:
    """Reference LayerNorm over the last (hidden) axis. Matches torch's
    layer_norm and OBELISK's bert_ln blocks (sample variance with N divisor,
    not N-1)."""
    mean = x.mean(axis=-1, keepdims=True)
    var  = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def dump_task(task: str, out_root: Path, force: bool) -> None:
    out_dir = out_root / task / "layer0"
    if _already_dumped(out_dir) and not force:
        print(f"[{task}] up-to-date in {out_dir} (use --force to overwrite)")
        return

    print(f"[{task}] dumping → {out_dir}")
    if task == "benign":
        ckpt = "bert-base-uncased"
        X = _benign_X()
        meta_extra = dict(seed=SEED_BENIGN, X_source="torch.randn N(0,1)")
    else:
        if task not in TASKS:
            raise ValueError(f"unknown task '{task}'")
        ckpt = TASKS[task]["ckpt"]
        X = _glue_X(task, ckpt)
        meta_extra = dict(X_source=f"GLUE/{TASKS[task]['glue']} validation[:{BATCH}]",
                          glue=TASKS[task]["glue"], fields=list(TASKS[task]["fields"]))

    W_orig, b_orig, W_O, b_O, LN1_gamma, LN1_beta = _load_layer0_weights(ckpt)
    W, b = _fold_qk(W_orig, b_orig)  # W_Q/W_K *and* b_Q/b_K folded; V untouched
    Y = _project(X, W, b)
    QKT_antidiag = _qkt_antidiag(X, W, b)
    Probs_true_antidiag = _probs_true_antidiag(QKT_antidiag)
    AttnOut = _attn_out(X, W, b)   # [B, S, H] — sm_v reference (true softmax · V_with_bias)
    # Self-output projection reference: Y_O = AttnOut @ W_O + b_O
    # (matches PyTorch BertSelfOutput.dense = nn.Linear which includes bias;
    # pipeline::self_output_projection composes matmul_ptct + bias_add internally).
    Y_O = AttnOut @ W_O + b_O  # [B, S, H]   broadcast b_O over (B, S)
    # Residual addition: ResAttn = X + Y_O  (X is the encoder-layer input embedding,
    # which is added back to the post-self-output result before LN1).
    ResAttn = X + Y_O  # [B, S, H]
    # LayerNorm1 reference: standard LN over the hidden axis with BERT eps.
    # OBELISK's bert_ln blocks compute LN with sample (N-divisor) variance,
    # matching torch.nn.functional.layer_norm — _layernorm() uses the same.
    LN1 = _layernorm(ResAttn, LN1_gamma, LN1_beta, eps=1e-12)  # [B, S, H]

    meta = dict(
        task=task, ckpt=ckpt, layer=0,
        batch=BATCH, seq=SEQ, hidden=HIDDEN, num_heads=NUM_HEADS, head_dim=HEAD_DIM,
        qk_matrix_fold_scale=QK_MATRIX_FOLD_SCALE_LAYER0,
        WQK_fold_convention=("W_Q, W_K AND b_Q, b_K are folded with "
                             f"qk_matrix_fold_scale={QK_MATRIX_FOLD_SCALE_LAYER0:.6g} "
                             "(=1/16 for sm1 layer 0); full fold so Q'·K'^T = Q·K^T/256 "
                             "exactly (softmax polynomial's calibrated domain)"),
        Y_convention="Y = X @ W_folded   (bias NOT absorbed; matches qkv_projection)",
        QKT_convention="(X@W_Q_folded + b_Q_folded)·(X@W_K_folded + b_K_folded)^T "
                       "per head, anti-diag layout = (raw Q·K^T)/256 — softmax-ready",
        Probs_true_convention="true softmax(QKT_antidiag) over the i (key) axis; "
                              "loose-gate reference (HE block uses a poly approx)",
        AttnOut_convention="concat_heads(true_softmax(QK^T/√HD) · (X@W_V + b_V)) "
                           "[B,S,H] — sm_v reference; uses TRUE softmax not poly approx",
        Y_O_convention="AttnOut @ W_O + b_O  (bias included — matches "
                       "pipeline::self_output_projection which composes "
                       "matmul_ptct + bias_add)",
        ResAttn_convention="X + Y_O = X + (AttnOut·W_O + b_O)  "
                           "(post-self-output residual, pre-LN1)",
        LN1_convention="LayerNorm(ResAttn) over the hidden axis with "
                       "eps=1e-12 (BERT default); matches torch layer_norm "
                       "and OBELISK's bert_ln blocks (sample variance / N).",
        **meta_extra,
    )
    _save_all(out_dir, X, W, b, Y, QKT_antidiag, Probs_true_antidiag, AttnOut,
              W_O, b_O, Y_O, ResAttn, LN1_gamma, LN1_beta, LN1, meta)

    Y_max = max(float(np.abs(Y[k]).max()) for k in ("Q", "K", "V"))
    X_max = float(np.abs(X).max())
    qkt_max = float(np.abs(QKT_antidiag).max())
    probs_check = Probs_true_antidiag.sum(axis=1).mean()  # should be ≈ 1.0
    attn_max = float(np.abs(AttnOut).max())
    y_o_max = float(np.abs(Y_O).max())
    res_max = float(np.abs(ResAttn).max())
    ln1_max = float(np.abs(LN1).max())
    print(f"[{task}] ok — X|max|={X_max:.3g}  Y|max|={Y_max:.3g}  "
          f"QKT|max|={qkt_max:.3g}  Σprobs/row≈{probs_check:.6f}  "
          f"AttnOut|max|={attn_max:.3g}  Y_O|max|={y_o_max:.3g}  "
          f"ResAttn|max|={res_max:.3g}  LN1|max|={ln1_max:.3g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default="sst2,qnli,rte,mrpc,benign",
                    help="comma-separated subset (default: all five)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help=f"output root (default: {DEFAULT_OUT})")
    ap.add_argument("--force", action="store_true",
                    help="overwrite even if all fixture files already exist")
    args = ap.parse_args()

    out_root = Path(args.out)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        dump_task(t, out_root, args.force)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

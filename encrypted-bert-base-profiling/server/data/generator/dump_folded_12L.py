"""Dump a FULLY-folded, all-12-layer weight bundle per source so the 12-layer HE
cascade can load weights with ZERO run-time folding.

This composes the TWO independent fold conventions OBELISK relies on:

  (1) LN affine fold (③) — γ,β of every LayerNorm pushed into the downstream
      linear it feeds, so each LN emits only the normalized n on its matmul path:
        • LN1_i   → same-layer  W_inter_i            (all layers)
        • LN2_{i-1} → next-layer W_Q/W_K/W_V_i        (i >= 1; layer 0 input is
                                                        the embedding → unfolded)
        • LN2_11  → POOLER dense                       (option A: last LN2 has no
                                                        residual consumer → clean)
      Math (W:[in,out], Y=X@W+b, a=γ⊙n+β):  W'=diag(γ)·W,  b'=β@W+b.
      This part is EXACT (validated against plain BERT by validate_ln_fold.py)
      and is reused verbatim from that module (single source of truth).

  (2) HE scale fold — neutral rescalings the HE softmax/GELU blocks compensate
      for downstream (NOT exact vs plain BERT; validated by the HE block gates):
        • W_Q/W_K/b_Q/b_K  ×  qk_matrix_fold_scale(layer, HD)
              = sqrt(1/(sqrt(HD)·denom)),  denom = 64 if layer==2 else 32.
              MIRRORS obelisk::blocks::softmax_l13::qk_matrix_fold_scale.
              (layer 2 differs! the old single-layer dump's hardcoded 1/16 is
               only correct for layers != 2.)
        • W_inter  ×  1/64   (THOR composite GELU input contract). b_inter stays
              RAW here — ffn_gelu folds the ×1/64 into the bias internally, and
              the LN1 fold already set b_inter' = β1@W_inter_raw + b_inter, so the
              eventual (b_inter')/64 inside ffn_gelu is exactly right.

How they compose on weights that get BOTH folds (linearity → order-free, but the
β@W term is always computed against the RAW W, then the scalar is applied):
  W_inter_final = diag(γ1)·W_inter_raw × 1/64      b_inter_final = β1@W_inter_raw + b_inter   (RAW)
  W_Q_final     = diag(γ2)·W_Q_raw     × qk        b_Q_final     = (β2@W_Q_raw + b_Q) × qk     (i>=1)
  W_Q_final     = W_Q_raw × qk                      b_Q_final     = b_Q × qk                    (i==0)
  W_V_final     = diag(γ2)·W_V_raw                  b_V_final     = β2@W_V_raw + b_V            (i>=1, no scale)
  pooler_final  = diag(γ2_11)·W_pool                b_pool_final  = β2_11@W_pool + b_pool       (no scale)
  W_O/b_O/W_outer/b_outer                           RAW

LN γ,β stay in the bundle (raw): the eventual fuse_affine=false HE LayerNorm is
DUAL-OUTPUT — it emits n (for the folded matmul) AND a=γ⊙n+β (for the residual
add, which still needs the full affine). Only LN2_11 has no residual consumer
(fully absorbed into the pooler); its γ,β are shipped for uniformity, unused.

Sources: bert_base, sst2, qnli, rte, mrpc (HF live load), benign. benign uses the
vanilla bert-base-uncased checkpoint → weights identical to bert_base, so its
bundle is COPIED from bert_base rather than recomputed.

Validation (two gates, both must pass before a bundle is written):
  • LN-fold exactness — folded vs unfolded full cascade to the POOLED output on a
    fixed-seed random input must agree to < 1e-8 (input-independent algebra).
  • Scale-fold round-trip — dividing the HE scales back out of the final bundle
    must reproduce the LN-only folded weights exactly (guards against scaling the
    wrong tensor/axis).

Output: server/data/<src>/folded_12L/layer_<i>/*.npy  +  pooler_W/b_folded.npy
        (GLUE sources also dump classifier_W/b.npy for downstream full-model use).

Usage:
  python3 server/data/generator/dump_folded_12L.py            # all sources
  python3 server/data/generator/dump_folded_12L.py --sources bert_base,sst2
  python3 server/data/generator/dump_folded_12L.py --check-only   # validate, no write
"""
import argparse
import math
import pathlib
import shutil
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))            # for _common
sys.path.insert(0, str(_HERE))                   # for validate_ln_fold

from _common import DT, DEV, TASKS, extract_layer_weights, to_gpu_weights
# Reuse the EXACT, plaintext-validated LN fold + cascade from validate_ln_fold.
from validate_ln_fold import build_folded, ln_split, attention

DATA_ROOT = pathlib.Path(__file__).resolve().parents[1]

HIDDEN = 768
HEAD_DIM = 64
GELU_FOLD = 1.0 / 64.0
BERT_BASE_CKPT = "bert-base-uncased"

# Sources whose weights come from the vanilla base model (== bert_base weights).
BASE_SOURCES = {"bert_base", "benign"}
ALL_SOURCES = ["bert_base", "sst2", "qnli", "rte", "mrpc", "benign"]


def qk_matrix_fold_scale(layer_id: int, head_dim: int = HEAD_DIM) -> float:
    """EXACT mirror of obelisk::blocks::softmax_l13::qk_matrix_fold_scale."""
    denom = 64.0 if layer_id == 2 else 32.0
    return math.sqrt(1.0 / (math.sqrt(float(head_dim)) * denom))


# ── per-layer weight names by fold class ────────────────────────────────────
RAW_NAMES = ("W_O", "b_O", "W_outer", "b_outer",
             "LN1_gamma", "LN1_beta", "LN2_gamma", "LN2_beta")


def apply_scale_folds(fw):
    """Take LN-folded per-layer weights (from build_folded) and apply the HE
    scale folds, returning a new list of dicts (HE-ready). fw is left untouched.
    Returns (he_weights, qk_scales) — qk_scales[i] is the scale used at layer i."""
    he = [dict(w) for w in fw]
    qk_scales = []
    for i, w in enumerate(fw):
        qk = qk_matrix_fold_scale(i)
        qk_scales.append(qk)
        # Q/K: LN2-fold (already in fw for i>=1) + qk scale.
        for nm in ("W_Q", "b_Q", "W_K", "b_K"):
            he[i][nm] = w[nm] * qk
        # W_inter: LN1-fold (already in fw) + ×1/64. b_inter stays RAW (ffn_gelu
        # applies the ×1/64 to the bias internally).
        he[i]["W_inter"] = w["W_inter"] * GELU_FOLD
        # W_V/b_V, W_O/b_O, W_outer/b_outer, LN γ/β: unchanged (already in fw).
    return he, qk_scales


def pooled_output(emb, weights, fw, NH, HD, mask, pooler, folded_pooler):
    """Run both the unfolded and folded cascades to the pooled (tanh) output and
    return (max_abs_diff,). Pure algebra check — input-independent, so a random
    input fully exercises the fold identity."""
    NL = len(weights)

    # Unfolded reference cascade (standard affine LNs).
    h = emb
    for w in weights:
        O = attention(h, w, NH, HD, mask)
        _, a1 = ln_split(h + O, w["LN1_gamma"], w["LN1_beta"])
        Inter = a1 @ w["W_inter"] + w["b_inter"]
        G = torch.nn.functional.gelu(Inter)
        FFN = G @ w["W_outer"] + w["b_outer"]
        _, a2 = ln_split(a1 + FFN, w["LN2_gamma"], w["LN2_beta"])
        h = a2
    pooled_unf = torch.tanh(h[:, 0] @ pooler["W"] + pooler["b"])

    # Folded cascade: normalized n on matmul paths, affine a on residual paths.
    X_n = emb     # layer-0 QKV consume the embedding directly (W_Q unfolded)
    X_a = emb
    for i in range(NL):
        O = attention(X_n, fw[i], NH, HD, mask)
        n1, a1 = ln_split(X_a + O, weights[i]["LN1_gamma"], weights[i]["LN1_beta"])
        Inter = n1 @ fw[i]["W_inter"] + fw[i]["b_inter"]
        G = torch.nn.functional.gelu(Inter)
        FFN = G @ fw[i]["W_outer"] + fw[i]["b_outer"]
        n2, a2 = ln_split(a1 + FFN, weights[i]["LN2_gamma"], weights[i]["LN2_beta"])
        X_n, X_a = n2, a2
    pooled_fold = torch.tanh(X_n[:, 0] @ folded_pooler["W"] + folded_pooler["b"])

    return (pooled_fold - pooled_unf).abs().max().item()


def load_source(src):
    """Return (weights[list of 12 dicts, tensors], pooler{W,b}, classifier or None,
    NH, HD). GLUE → AutoModelForSequenceClassification (pooler+classifier);
    base/benign → AutoModel (pooler only)."""
    if src in BASE_SOURCES:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(BERT_BASE_CKPT).eval()
        bert, classifier = model, None
    else:
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(TASKS[src]["ckpt"]).eval()
        bert = model.bert
        classifier = {"W": model.classifier.weight.detach().T.to(DT).to(DEV),
                      "b": model.classifier.bias.detach().to(DT).to(DEV)}
    cfg = bert.config
    NH = cfg.num_attention_heads
    HD = cfg.hidden_size // NH
    NL = cfg.num_hidden_layers
    weights = [to_gpu_weights(extract_layer_weights(bert.encoder.layer[i]), DEV)
               for i in range(NL)]
    pooler = {"W": bert.pooler.dense.weight.detach().T.to(DT).to(DEV),
              "b": bert.pooler.dense.bias.detach().to(DT).to(DEV)}
    return weights, pooler, classifier, NH, HD


def validate(src, weights, fw_t, fw_np, he, qk_scales, pooler, folded_pooler_t, NH, HD):
    """Run both validation gates. Raises AssertionError on failure.
    fw_t / folded_pooler_t are tensors (for the cascade); fw_np is the numpy copy
    (for the round-trip equality checks)."""
    NL = len(weights)
    g = torch.Generator(device="cpu").manual_seed(1234)
    emb = torch.randn(4, 128, HIDDEN, generator=g, dtype=DT).to(DEV)
    mask = torch.ones(4, 128, dtype=DT, device=DEV)

    # Gate 1: LN-fold exactness (folded == unfolded at pooled output).
    max_diff = pooled_output(emb, weights, fw_t, NH, HD, mask, pooler, folded_pooler_t)
    assert max_diff < 1e-8, f"[{src}] LN-fold not exact: max|Δpooled|={max_diff:.2e}"

    # Gate 2: scale-fold round-trip (undo HE scales → recover LN-only fw).
    for i in range(NL):
        qk = qk_scales[i]
        for nm in ("W_Q", "b_Q", "W_K", "b_K"):
            assert np.allclose(he[i][nm] / qk, fw_np[i][nm], rtol=0, atol=1e-12), \
                f"[{src}] layer {i} {nm} qk round-trip failed"
        assert np.allclose(he[i]["W_inter"] / GELU_FOLD, fw_np[i]["W_inter"],
                           rtol=0, atol=1e-12), f"[{src}] layer {i} W_inter round-trip failed"
        # tensors that must be byte-identical (no scale applied)
        for nm in ("W_V", "b_V", "b_inter") + RAW_NAMES:
            assert np.array_equal(he[i][nm], fw_np[i][nm]), \
                f"[{src}] layer {i} {nm} must be unscaled but changed"
    return max_diff


def to_np(x):
    if isinstance(x, torch.Tensor):
        return np.ascontiguousarray(x.detach().cpu().numpy().astype(np.float64))
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def dump_bundle(src, he, folded_pooler, classifier):
    dst = DATA_ROOT / src / "folded_12L"
    dst.mkdir(parents=True, exist_ok=True)
    per_layer = ("W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_O", "b_O",
                 "W_inter", "b_inter", "W_outer", "b_outer") + RAW_NAMES
    for i, w in enumerate(he):
        ld = dst / f"layer_{i}"
        ld.mkdir(exist_ok=True)
        for nm in per_layer:
            np.save(ld / f"{nm}.npy", to_np(w[nm]))
    np.save(dst / "pooler_W_folded.npy", to_np(folded_pooler["W"]))
    np.save(dst / "pooler_b_folded.npy", to_np(folded_pooler["b"]))
    if classifier is not None:
        np.save(dst / "classifier_W.npy", to_np(classifier["W"]))
        np.save(dst / "classifier_b.npy", to_np(classifier["b"]))
    return dst


def process_source(src, check_only):
    weights, pooler, classifier, NH, HD = load_source(src)
    pooler_np = {k: to_np(v) for k, v in pooler.items()}
    # LN affine fold (exact, reused) — operates on tensors.
    fw_t, folded_pooler_t = build_folded(weights, pooler)
    # Move folded weights to numpy for scale folding + dumping.
    fw = [{k: to_np(v) for k, v in w.items()} for w in fw_t]
    folded_pooler = {k: to_np(v) for k, v in folded_pooler_t.items()}
    he, qk_scales = apply_scale_folds(fw)

    max_diff = validate(src, weights, fw_t, fw, he, qk_scales, pooler, folded_pooler_t, NH, HD)
    qk0, qk2 = qk_scales[0], qk_scales[2]
    print(f"  [{src:9s}] gates PASS  max|Δpooled|={max_diff:.2e}  "
          f"qk(l0)={qk0:.6g} qk(l2)={qk2:.6g}")

    if check_only:
        return
    cls = None
    if classifier is not None:
        cls = {k: to_np(v) for k, v in classifier.items()}
    dst = dump_bundle(src, he, folded_pooler, cls)
    print(f"             dumped → {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=",".join(ALL_SOURCES),
                    help="comma-separated subset of " + ",".join(ALL_SOURCES))
    ap.add_argument("--check-only", action="store_true",
                    help="run validation gates only; do not write bundles")
    args = ap.parse_args()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    print("=" * 72)
    print("  dump_folded_12L — fully-folded all-12-layer bundles "
          "(LN affine ∘ qk/gelu scale)")
    print("=" * 72)

    # benign == bert_base weights: process bert_base, then copy. Ensure bert_base
    # is handled before benign and only once.
    do_benign = "benign" in sources
    work = [s for s in sources if s != "benign"]
    if do_benign and "bert_base" not in work:
        work = ["bert_base"] + work

    for src in work:
        process_source(src, args.check_only)

    if do_benign and not args.check_only:
        src_dir = DATA_ROOT / "bert_base" / "folded_12L"
        dst_dir = DATA_ROOT / "benign" / "folded_12L"
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
        print(f"  [benign   ] copied from bert_base → {dst_dir} "
              f"(vanilla bert-base-uncased, identical weights)")
    elif do_benign:
        print("  [benign   ] == bert_base weights (copy skipped under --check-only)")

    print("=" * 72)
    print("  DONE.")
    print("=" * 72)


if __name__ == "__main__":
    main()

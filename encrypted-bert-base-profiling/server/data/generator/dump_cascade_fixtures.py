"""PHASE A — dump per-layer plaintext (n,a) reference fixtures for the HE
incremental-checkpoint cascade.

Uses the folded_12L weights (eval_he_faithful.load_folded) but runs the cascade
in EXACT math (true softmax, exact GELU, exact rsqrt LayerNorm). This is the
faithful per-layer target for the HE blocks: the deployed HE softmax_l13 /
THOR-GELU / invsqrt-LN blocks are calibrated to approximate EXACT math closely
(the validated single_layer matches its exact-math LN2_out at cos 0.99995), and
the layer-0 HE cascade output reproduces this exact-math reference at cos 0.9997
(out.a) / 0.9985 (out.n).

  NOTE — this replaces an earlier attempt that used eval_he_faithful's
  softmax_he / gelu_he / ln_he degraded simulation as the reference. That sim
  (with its he_inv noise model + layer-0 row-renorm) diverges from the actual HE
  computation at the AttnOut stage (cos ~ -0.03), so it is NOT a valid per-block
  accuracy target. eval_he_faithful remains the validated TASK-ACCURACY mirror;
  it is just not the per-layer block reference.

Softmax fold: the folded_12L W_Q/W_K bake in qk_matrix_fold_scale (= sqrt(1/
(sqrt(HD)·denom)), denom = 64 if layer==2 else 32), so the folded scores are
QKᵀ·(1/(sqrt(HD)·denom)). True softmax wants QKᵀ/sqrt(HD), so we multiply the
folded scores by (sqrt(HD)·denom) to recover the true logits before softmax.

It captures the DUAL output (n_i, a_i) at EVERY layer i and the layer-0 input
embedding.

  n_i = normalized (x−mean)/√var       (folded-matmul path for layer i+1)
  a_i = γ⊙n_i + β                       (residual path for layer i+1)
Layer 0's input is the HF embedding (n = a = embedding).

Batch = 256, seq = 128 to match the HE codec packing (batch×seq = 32768 slots,
see obelisk/client/include/codec.cuh). We take the FIRST 256 validation samples
of the task, tokenized at max_length=128.

Outputs under server/data/<task>/cascade_ref/:
  embedding.npy          [256,128,768]  (layer-0 input, = n_0_in = a_0_in)
  input_ids.npy          [256,128]
  mask.npy               [256,128]
  layer<i>_ref_n.npy     [256,128,768]  (i = 0..11)
  layer<i>_ref_a.npy     [256,128,768]

Run:
  python3 server/data/generator/dump_cascade_fixtures.py --task sst2
"""
import argparse
import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))   # _common
sys.path.insert(0, str(HERE))          # eval_obelisk_softmax / eval_he_faithful

import eval_he_faithful as ehf
from _common import DT, DEV, TASKS, MAXLEN, LN_EPS

DATA_ROOT = pathlib.Path(__file__).resolve().parents[1]
HIDDEN, HEAD_DIM, N_HEADS, N_LAYERS = 768, 64, 12, 12
BATCH, SEQ = 256, 128


def _ln_dual_exact(x, gamma, beta, eps=LN_EPS):
    """Exact LayerNorm dual: n = (x−mean)/√(var+ε), a = γ⊙n+β. N-divisor var."""
    mean = x.mean(dim=-1, keepdim=True)
    u = x - mean
    var = (u * u).mean(dim=-1, keepdim=True) + eps
    n = u * torch.rsqrt(var)
    return n, gamma * n + beta


def cascade_dual(emb, layers, key_mask=None):
    """Exact-math 12-layer cascade with folded_12L weights, capturing the dual
    (n_i, a_i) at every layer. Returns list of (n_i, a_i) numpy [B,S,H], i=0..11.
    Raises if any layer diverges. `key_mask` [B,S] 0/1 over KEY positions — MUST
    be applied to match the HE side (masking is REQUIRED: padding keys → 0 weight;
    an unmasked reference mismatches the masked HE → spurious low cosine)."""
    B, S, H = emb.shape
    X_n = emb
    X_a = emb
    km = None if key_mask is None else key_mask.reshape(B, 1, 1, S)
    out = []
    for i, w in enumerate(layers):
        # folded scores = QKᵀ·(1/(√HD·denom)) (W_Q,W_K each ×√(1/(√HD·denom))).
        # True softmax wants QKᵀ/√HD, so un-fold by ×denom (the extra factor only).
        denom = 64.0 if i == 2 else 32.0
        sm_unfold = denom
        Q = X_n @ w["W_Q"] + w["b_Q"]
        K = X_n @ w["W_K"] + w["b_K"]
        V = X_n @ w["W_V"] + w["b_V"]
        Qh = Q.reshape(B, S, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        Kh = K.reshape(B, S, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        Vh = V.reshape(B, S, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        scores = (Qh @ Kh.transpose(-1, -2)) * sm_unfold
        if km is not None:
            scores = scores.masked_fill(km == 0, float("-inf"))
        P = torch.softmax(scores, dim=-1)
        if km is not None:
            P = torch.nan_to_num(P, nan=0.0)   # all-masked (padding query) rows → 0
        O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]

        n1, a1 = _ln_dual_exact(X_a + O, w["LN1_gamma"], w["LN1_beta"])
        # W_inter pre-folded ×1/64, b_inter RAW → s = (n1·W_inter + b_inter/64) = Inter/64.
        inter = (n1 @ w["W_inter"] + w["b_inter"] * (1.0 / 64.0)) * 64.0
        G = torch.nn.functional.gelu(inter)
        FFN = G @ w["W_outer"] + w["b_outer"]
        n2, a2 = _ln_dual_exact(a1 + FFN, w["LN2_gamma"], w["LN2_beta"])

        if torch.isnan(n2).any() or torch.isinf(n2).any():
            raise RuntimeError(f"diverged (NaN/inf) at layer {i}")
        out.append((n2.detach().cpu().numpy().astype(np.float64),
                    a2.detach().cpu().numpy().astype(np.float64)))
        X_n, X_a = n2, a2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sst2",
                    choices=list(TASKS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    layers, _pooler, _classifier = ehf.load_folded(args.task)

    # Use the SAME [256,128,768] embedding the validated single_layer test uses
    # (server/data/<task>/layer0/inputs/bert_embed.npy) — the HE side encrypts
    # the same fixture, so the per-layer reference is on the identical input.
    embed_path = DATA_ROOT / args.task / "layer0" / "inputs" / "bert_embed.npy"
    emb_np = np.load(embed_path).astype(np.float64)
    if emb_np.shape != (BATCH, SEQ, HIDDEN):
        raise RuntimeError(f"{embed_path}: shape {emb_np.shape} != "
                           f"({BATCH},{SEQ},{HIDDEN})")
    emb = torch.as_tensor(emb_np, dtype=DT, device=DEV)

    out_dir = DATA_ROOT / args.task / "cascade_ref"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Attention padding mask [B, S] (0=pad, 1=real over KEY positions). REQUIRED:
    # the HE side masks, so the reference MUST mask too (an unmasked ref mismatches
    # the masked HE → spurious low cosine, e.g. 0.86 at layer 0). The bert-step HE
    # driver loads cascade_ref/mask.npy in the softmax KEY-slot layout
    # slot[sk·B+b]=mask[b,sk] and applies it for EVERY layer (layer-independent).
    import dump_layer2_softmax_fixture as d2
    mask_np = d2.load_key_mask(args.task).astype(np.float64)  # [B, S]; raises on failure
    np.save(out_dir / "mask.npy", np.ascontiguousarray(mask_np))
    n_real = float(mask_np.sum())
    print(f"  mask.npy [{BATCH},{SEQ}] → {n_real:.0f}/{BATCH*SEQ} real key slots "
          f"({100.0*n_real/(BATCH*SEQ):.1f}%)")
    key_mask = torch.as_tensor(mask_np, dtype=DT, device=DEV)  # [B,S]

    with torch.no_grad():
        layer_outs = cascade_dual(emb, layers, key_mask=key_mask)   # MASKED reference

    np.save(out_dir / "embedding.npy", emb_np)

    if False:  # (old optional-mask fallback removed — mask is now required above)
        print(f"  WARN — could not dump mask.npy; bert-step will fall back "
              f"to layer2_mask.npy")

    def vr(x):
        return float(np.var(x)), float(x.min()), float(x.max())

    print("=" * 72)
    print(f"  Cascade fixtures — task={args.task}  shape=[{BATCH},{SEQ},{HIDDEN}]")
    print("=" * 72)
    ev, emn, emx = vr(emb_np)
    print(f"  embedding         var={ev:11.4f}  range=[{emn:8.3f}, {emx:8.3f}]")
    for i, (n_np, a_np) in enumerate(layer_outs):
        np.save(out_dir / f"layer{i}_ref_n.npy", n_np)
        np.save(out_dir / f"layer{i}_ref_a.npy", a_np)
        nv, nmn, nmx = vr(n_np)
        av, amn, amx = vr(a_np)
        wide = "WIDE" if i in ehf.HARD_LN2_LAYERS else "narrow"
        print(f"  layer{i:<2} [{wide:>6}] n: var={nv:8.4f} [{nmn:7.3f},{nmx:7.3f}]"
              f"   a: var={av:8.4f} [{amn:7.3f},{amx:7.3f}]")
    print("=" * 72)
    print(f"  wrote {2 * N_LAYERS + 1} files to {out_dir}")


if __name__ == "__main__":
    main()

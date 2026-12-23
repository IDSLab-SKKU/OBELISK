"""Dump the layer-2 softmax isolation fixture for the sm2 (softmax2_l13) HE block.

The sm2 path is used ONLY by BERT layer 2. Its update_inv_D 2nd-inverse blows up
on PEAKED attention rows (Σ_seq(2·sm)² ≈ 4 → fixed ×64 → 256 ≫ boundary_K=25).
To verify the fix IN ISOLATION we need the EXACT tensor that ENTERS the HE sm2
block at layer 2, plus the true-softmax reference.

Input chain (exact-math cascade, folded_12L weights):
  layer1_ref_n.npy  (= layer 1's LN2 `n` output, the QKV/W_inter input to layer 2)
    → Q' = n @ W_Q + b_Q ,  K' = n @ W_K + b_K   (W_Q/W_K bake qk_matrix_fold_scale
      = sqrt(1/(√HD·denom)), denom=64 for layer 2)
    → scores_folded[b,h,q,k] = Q'h · K'h^T   = raw QKᵀ ÷ (√HD·64)
      ^ this is EXACTLY what softmax2_l13::softmax consumes with
        qk_folded_in_weights=true (prescale=1.0).

Outputs (anti-diag layout antidiag[h,i,b,sq] = scores[b,h,sq,(sq+i)%S]), under
server/data/<task>/cascade_ref/ :
  layer2_qkt_antidiag.npy     [NH=12, S=128, B=256, S=128] float64  — folded scores
  layer2_softmax_ref_antidiag.npy [NH,S,B,S] float64  — MASKED softmax over key axis
  layer2_mask.npy             [B=256, S=128] float64  — 0/1 attention mask over KEYs

MASKING: the HE sm2 block now takes the attention padding mask (0=pad,1=real over
KEY positions) and multiplies exp_u / the final softmax by it at scale 1
(level-free). The reference here is the matching MASKED softmax: padding KEY
columns are −∞ before softmax and zeroed after, so the slot-wise compare is
apples-to-apples with the HE computation. The mask is dumped so the C++ test can
apply the identical mask to the HE softmax and the plaintext recompute.

Run:
  python3 server/data/generator/dump_layer2_softmax_fixture.py --task sst2
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))   # _common
sys.path.insert(0, str(HERE))          # eval_he_faithful

import eval_he_faithful as ehf
from _common import DT, DEV, TASKS

DATA_ROOT = pathlib.Path(__file__).resolve().parents[1]
HIDDEN, HEAD_DIM, N_HEADS = 768, 64, 12
BATCH, SEQ = 256, 128
LAYER = 2
DENOM = 64.0  # layer-2 softmax scale (sm2)


def folded_scores(X_n, w):
    """Q'·K'^T per head = raw QKᵀ ÷ (√HD·denom)  (W_Q/W_K folded). [B,NH,S,S]."""
    Q = X_n @ w["W_Q"] + w["b_Q"]
    K = X_n @ w["W_K"] + w["b_K"]
    Qh = Q.reshape(BATCH, SEQ, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    Kh = K.reshape(BATCH, SEQ, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    return Qh @ Kh.transpose(-1, -2)  # [B,NH,S,S]


def to_antidiag(scores_bhqk):
    """scores[b,h,q,k] → antidiag[h,i,b,sq] = scores[b,h,sq,(sq+i)%S]."""
    s = scores_bhqk.detach().cpu().numpy().astype(np.float64)  # [B,NH,S,S]
    out = np.empty((N_HEADS, SEQ, BATCH, SEQ), dtype=np.float64)
    sq = np.arange(SEQ)
    for i in range(SEQ):
        sk = (sq + i) % SEQ
        gathered = s[:, :, sq, sk]            # [B, NH, S]
        out[:, i, :, :] = gathered.transpose(1, 0, 2)
    return out


def load_key_mask(task):
    """Tokenize the first BATCH validation samples (same as bert_embed.npy /
    dump_attention_fixtures._glue_X) and return the attention mask over KEY
    positions: key_mask[b, k] ∈ {0,1}.  Shape [BATCH, SEQ] float64.

    The HE softmax packs slot[sk·B + b] = score for KEY position sk of batch b
    (for any query ct), so the mask plaintext slot[sk·B + b] = key_mask[b, sk].
    The C++ test builds that slot layout from this [B, S] array."""
    from transformers import AutoTokenizer
    from datasets import load_dataset

    cfgt = TASKS[task]
    ckpt = cfgt["ckpt"]
    tok = AutoTokenizer.from_pretrained(ckpt)
    ds = load_dataset("nyu-mll/glue", cfgt["glue"])["validation"]
    if len(ds) < BATCH:
        raise RuntimeError(f"task {task} validation has only {len(ds)} (<{BATCH})")
    cols = [ds[f][:BATCH] for f in cfgt["fields"]]
    enc = tok(*cols, padding="max_length", truncation=True,
              max_length=SEQ, return_tensors="pt")
    am = enc["attention_mask"].cpu().numpy().astype(np.float64)  # [B, S]
    if am.shape != (BATCH, SEQ):
        raise RuntimeError(f"attention_mask shape {am.shape} != ({BATCH},{SEQ})")
    return am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sst2")
    args = ap.parse_args()

    layers, _pooler, _classifier = ehf.load_folded(args.task)
    w = layers[LAYER]

    in_path = DATA_ROOT / args.task / "cascade_ref" / f"layer{LAYER-1}_ref_n.npy"
    Xn_np = np.load(in_path).astype(np.float64)
    if Xn_np.shape != (BATCH, SEQ, HIDDEN):
        raise RuntimeError(f"{in_path}: shape {Xn_np.shape} != ({BATCH},{SEQ},{HIDDEN})")
    X_n = torch.as_tensor(Xn_np, dtype=DT, device=DEV)

    # KEY-position padding mask for these 256 samples (0=pad, 1=real).
    key_mask = load_key_mask(args.task)                 # [B, S] float64
    km_t = torch.as_tensor(key_mask, dtype=DT, device=DEV)  # [B, S]

    with torch.no_grad():
        scores = folded_scores(X_n, w)                  # folded = raw/(√HD·64)
        # MASKED true softmax over key axis. The HE block multiplies exp_u by the
        # 0/1 mask after the exp poly and re-zeros the final softmax; the
        # mathematically-equivalent masked reference subtracts ∞ on padding KEYS
        # before softmax (and zeros padding columns of the result for slot-wise
        # compare). mask broadcast: [B,1,1,S] over [B,NH,Sq,Sk].
        mask_k = km_t.view(BATCH, 1, 1, SEQ)            # over KEY axis
        logits = scores * DENOM
        neg_inf = torch.finfo(logits.dtype).min
        logits_masked = logits.masked_fill(mask_k == 0, neg_inf)
        probs = torch.softmax(logits_masked, dim=-1)
        # zero any residual on padding KEY columns (matches HE re-zero of sm).
        probs = probs * mask_k

    qkt_ad = to_antidiag(scores)
    probs_ad = to_antidiag(probs)

    # ── diagnostics: is layer 2 PEAKED or SPREAD? ───────────────────────────
    p = probs.detach().cpu().numpy()        # [B,NH,S,S]
    # Σ_seq (2·sm)² over the key axis (== the update_inv_D summation, sm≈prob).
    sigma_sm2 = ((2.0 * p) ** 2).sum(axis=-1)   # [B,NH,S]
    rowmax = p.max(axis=-1)                       # peakedness proxy
    print("=" * 72)
    print(f"  layer-2 softmax fixture — task={args.task}")
    print("=" * 72)
    sf = scores.detach().cpu().numpy()
    print(f"  folded scores   range=[{sf.min():.4f}, {sf.max():.4f}]  "
          f"(×{DENOM:.0f} = logits range [{sf.min()*DENOM:.2f},{sf.max()*DENOM:.2f}])")
    print(f"  prob row-max    mean={rowmax.mean():.4f}  max={rowmax.max():.4f}  "
          f"min={rowmax.min():.4f}")
    print(f"  Σ_seq (2·sm)²   range=[{sigma_sm2.min():.4f}, {sigma_sm2.max():.4f}]  "
          f"mean={sigma_sm2.mean():.4f}   (peaked→≈4, spread→≈4/S={4.0/SEQ:.4f})")
    frac_peaked = float((sigma_sm2 > 2.0).mean())
    print(f"  fraction of rows with Σ(2·sm)² > 2 (peaked-ish): {frac_peaked*100:.2f}%")
    print("=" * 72)

    n_real = float(key_mask.sum())
    print(f"  key_mask: {n_real:.0f}/{BATCH*SEQ} real key slots "
          f"({100.0*n_real/(BATCH*SEQ):.1f}%); per-sample real-len "
          f"mean={key_mask.sum(1).mean():.1f} min={int(key_mask.sum(1).min())} "
          f"max={int(key_mask.sum(1).max())}")

    out_dir = DATA_ROOT / args.task / "cascade_ref"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "layer2_qkt_antidiag.npy", np.ascontiguousarray(qkt_ad))
    np.save(out_dir / "layer2_softmax_ref_antidiag.npy", np.ascontiguousarray(probs_ad))
    np.save(out_dir / "layer2_mask.npy", np.ascontiguousarray(key_mask))  # [B, S]
    print(f"  wrote layer2_qkt_antidiag.npy {qkt_ad.shape} + "
          f"layer2_softmax_ref_antidiag.npy {probs_ad.shape} + "
          f"layer2_mask.npy {key_mask.shape} → {out_dir}")


if __name__ == "__main__":
    main()

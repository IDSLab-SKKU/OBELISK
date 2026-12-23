"""Plaintext simulation of OBELISK softmax_l13 — 4 GLUE task evaluation.

Differences from THOR plaintext (eval_4task.py):
  - THOR uses EXACT division (sm = exp_u / sigma, then sm² / sum(sm²))
  - OBELISK uses NR-truncated division (he_inv with ~1% relative noise per call)
  - Optionally simulates outlier-head renorm (v2's hardcoded list)

Run several configurations to attribute accuracy loss:
  1. THOR (exact div)                  — baseline; already known Δ=0pp at n=200
  2. OBELISK NR (no outlier renorm)    — what v2 would yield without C7
  3. OBELISK NR + renorm L0 h3,h10     — v1's hardcoded handling
  4. OBELISK NR + renorm v2 union      — current v2: L0 h3/h10 + L2 h0/h9
  5. OBELISK NR + renorm ALL outliers  — best possible

Run:
  python reference/pytorch_refs/obelisk/eval_obelisk_softmax.py --n 200
"""
import argparse
import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "thor"))
from _common import (  # noqa: E402
    DT, DEV, LN_EPS, TASKS,
    run_glue_4tasks, encoder_layer_exact,
)
from eval_4task import (  # noqa: E402
    P_EXP1_T, P_EXP2_T, SM1_MID, SM2_MID, _polyval_lowtohigh,
    layernorm_thor1, layernorm_thor2, layernorm_thor3,
    gelu_thor,
)

# v1 and v2 hardcoded outlier sets — used to test different renorm policies.
OUTLIER_V1 = {(0, 3), (0, 10)}
OUTLIER_V2 = {(0, 3), (0, 10), (2, 0), (2, 9)}
# Measured cross-task with row_max > 12.0 and frac > 0.1% in any task.
# Selected the stable ones from the scan output.
OUTLIER_MEASURED = {
    (1, 1), (1, 4), (1, 6),
    (2, 0), (2, 1), (2, 9),
    (3, 0), (3, 5), (3, 9),
    (4, 3),
    (5, 9),
    (6, 10), (6, 11),
    (7, 4),
    (8, 2),
    (9, 0), (9, 6), (9, 7), (9, 9),
    (10, 10),
}
OUTLIER_ALL = OUTLIER_V2 | OUTLIER_MEASURED

# NR truncation relative error — matches he_inv's alpha = 0.01 → ~1%.
NR_RELERR = 0.01


def he_inv_sim(x, relerr=NR_RELERR, eps=1e-30):
    """Simulate HE he_inv: returns 1/x with relerr-scaled multiplicative noise.

    HE he_inv converges until en > 1 - alpha. The residual error is bounded by
    alpha. We model this as a Gaussian multiplicative perturbation."""
    inv = 1.0 / x.clamp(min=eps)
    noise = torch.randn_like(inv) * relerr
    return inv * (1.0 + noise)


def softmax_obelisk_sim(scores_raw, head_dim, key_mask=None, layer_id=None,
                        outlier_set=None, relerr=NR_RELERR, apply_renorm=True,
                        unrenormed_outliers=None, outlier_relerr=0.40):
    """Plus arg: `unrenormed_outliers` — set of (layer, head) pairs that have
    LARGE drift (outlier_relerr) instead of normal (relerr). Simulates the case
    where HE outlier handling MISSES these heads."""
    """OBELISK softmax simulation:
       - THOR poly + 1 squaring (matches he code)
       - NR-truncated 1/sigma (he_inv sim)
       - update_inv_D refinement (also via NR-truncated division)
       - If apply_renorm: row-sum renorm on outlier heads (post-final BTS+GS+mul sim)
    """
    Score = scores_raw / math.sqrt(head_dim)
    if layer_id == 2:
        shifted = (Score - SM2_MID) / 64.0
        exp_u = _polyval_lowtohigh(P_EXP2_T, shifted) ** 2
        n_updates = 2
    else:
        shifted = (Score - SM1_MID) / 32.0
        exp_u = _polyval_lowtohigh(P_EXP1_T, shifted) ** 2
        n_updates = 1

    mask_bool = None
    if key_mask is not None:
        mask_bool = (key_mask != 0)
        exp_u = torch.where(mask_bool, exp_u, torch.zeros_like(exp_u))

    # Initial normalization with NR truncation. Outlier heads (not in renorm
    # set but in unrenormed_outliers) get the larger relerr.
    sigma = exp_u.sum(dim=-1, keepdim=True)
    if (unrenormed_outliers is not None) and (sigma.dim() == 4):
        NH = sigma.shape[1]
        per_head_relerr = torch.full((NH,), relerr, dtype=sigma.dtype,
                                     device=sigma.device)
        for (l, h) in unrenormed_outliers:
            if l == layer_id and 0 <= h < NH:
                per_head_relerr[h] = outlier_relerr
        per_head_relerr = per_head_relerr.view(1, NH, 1, 1)
        noise = torch.randn_like(sigma) * per_head_relerr
        inv_sigma = (1.0 / sigma.clamp(min=1e-30)) * (1.0 + noise)
    else:
        inv_sigma = he_inv_sim(sigma, relerr=relerr)
    sm = exp_u * inv_sigma

    # update_inv_D iterations: sm ← sm² / sum(sm²), each with NR-truncated div.
    for _ in range(n_updates):
        sm2 = sm * sm
        sum_sm2 = sm2.sum(dim=-1, keepdim=True)
        inv_sum_sm2 = he_inv_sim(sum_sm2, relerr=relerr)
        sm = sm2 * inv_sum_sm2

    # Outlier renorm: applies post-final row-sum correction.
    # Acts only on hardcoded (layer, head) pairs from `outlier_set`.
    if apply_renorm and outlier_set is not None and sm.dim() == 4:
        # sm shape: [B, NH, S, S]; pick heads belonging to this layer.
        layer_outlier_heads = [h for (l, h) in outlier_set if l == layer_id]
        for h_idx in layer_outlier_heads:
            head_sm = sm[:, h_idx:h_idx+1, :, :]
            row_sum = head_sm.sum(dim=-1, keepdim=True)
            inv_row_sum = he_inv_sim(row_sum, relerr=relerr)
            sm[:, h_idx:h_idx+1, :, :] = head_sm * inv_row_sum

    if mask_bool is not None:
        sm = torch.where(mask_bool, sm, torch.zeros_like(sm))
    return sm


def make_encoder_layer(softmax_fn):
    """encoder_layer using softmax_fn, plus THOR LN + GELU."""
    def encoder_layer(X, w, NH, HD, key_mask, layer_id):
        B, S, H = X.shape
        Q = X @ w["W_Q"] + w["b_Q"]
        K = X @ w["W_K"] + w["b_K"]
        V = X @ w["W_V"] + w["b_V"]
        Qh = Q.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        Kh = K.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        Vh = V.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        km = None if key_mask is None else key_mask.reshape(B, 1, 1, S)
        P = softmax_fn(Qh @ Kh.transpose(-1, -2), HD, key_mask=km,
                       layer_id=layer_id)
        if km is not None:
            P = torch.nan_to_num(P, nan=0.0)
        O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
        # THOR LN1
        LN1 = layernorm_thor1(X + O, w["LN1_gamma"], w["LN1_beta"])
        # THOR FFN
        Inter = LN1 @ w["W_inter"] + w["b_inter"]
        G = gelu_thor(Inter)
        FFN = G @ w["W_outer"] + w["b_outer"]
        # THOR LN2 (layers 9, 10 use LN3 max_var=2500)
        if layer_id in (9, 10):
            LN2 = layernorm_thor3(LN1 + FFN, w["LN2_gamma"], w["LN2_beta"])
        else:
            LN2 = layernorm_thor2(LN1 + FFN, w["LN2_gamma"], w["LN2_beta"])
        return LN2
    return encoder_layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=None,
                    help="Configs to run: thor_exact, obelisk_no_renorm, "
                         "obelisk_v1, obelisk_v2, obelisk_all, obelisk_zero_noise")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def _make_sm(outlier_set, relerr):
        def _fn(scores_raw, head_dim, key_mask=None, layer_id=None):
            return softmax_obelisk_sim(scores_raw, head_dim,
                                       key_mask=key_mask, layer_id=layer_id,
                                       outlier_set=outlier_set, relerr=relerr)
        return _fn

    configs = {
        "thor_exact":        ("THOR exact-div (baseline)",
                              _make_sm(None, 0.0)),
        "obelisk_no_renorm": ("OBELISK NR(1%), no outlier renorm",
                              _make_sm(None, NR_RELERR)),
        "obelisk_v1":        ("OBELISK NR(1%) + v1 renorm {L0 h3,h10}",
                              _make_sm(OUTLIER_V1, NR_RELERR)),
        "obelisk_v2":        ("OBELISK NR(1%) + v2 renorm {L0 h3,h10, L2 h0,h9}",
                              _make_sm(OUTLIER_V2, NR_RELERR)),
        "obelisk_all":       (f"OBELISK NR(1%) + all measured ({len(OUTLIER_ALL)} heads)",
                              _make_sm(OUTLIER_ALL, NR_RELERR)),
    }

    keys = args.configs or list(configs.keys())
    summary = {}
    for k in keys:
        if k not in configs:
            print(f"unknown config: {k}; skipping")
            continue
        label, fn = configs[k]
        print(f"\n{'='*72}\n  Running config: {k}  —  {label}\n{'='*72}")
        encoder = make_encoder_layer(fn)
        results = run_glue_4tasks(encoder, label=label, n_cap=args.n,
                                   tasks=args.tasks)
        summary[k] = results

    # Final summary
    print(f"\n\n{'#'*72}\n#  FINAL SUMMARY (n={args.n}, seed={args.seed})\n{'#'*72}\n")
    tasks_ord = args.tasks or ["sst2", "qnli", "rte", "mrpc"]
    header = f"{'config':<22}" + "".join(f"{t:>12}" for t in tasks_ord) + f"{'avg Δpp':>12}"
    print(header)
    print("-" * len(header))
    for k in keys:
        if k not in summary:
            continue
        label_short = k
        deltas = []
        line = f"{label_short:<22}"
        for r in summary[k]:
            if r["diverged"]:
                line += f"{'NaN':>12}"
                deltas.append(float('nan'))
            else:
                line += f"{r['delta_pp']:>+12.2f}"
                deltas.append(r['delta_pp'])
        avg = float(np.nanmean(deltas)) if deltas else float('nan')
        line += f"{avg:>+12.2f}"
        print(line)


if __name__ == "__main__":
    main()

"""Iterative HE-base exp_c patch for one layer.

Given layer i, measure layer i's per-head softmax Σmax from the DECRYPTED HE
output of layer i-1 (he_chain/layer{i-1}_he_n.npy), and for any head whose
Σmax · current_exp_c[i,h] would exceed the he_inv ceiling (→ divergence),
overwrite exp_c[i,h] = TARGET / Σmax (place the inflated Σmax near the ceiling).
Heads that are already safe are left untouched (keeps the plaintext-calibrated
bulk values). This is the per-layer realization of HE-base calibration: it uses
the ACTUAL HE Σ (which the plaintext faithful cascade cannot see), patching only
the HE-noise-inflated outlier heads.

Run: python3 server/data/generator/patch_expc_he.py --task sst2_train_b0 --layer 2
(server/data/generator/he_calib_on_train.sh runs it between the encrypted layers of a training batch.)
"""
import argparse, pathlib, sys
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_he_faithful as ehf
from eval_obelisk_softmax import P_EXP1_T, P_EXP2_T, SM1_MID, SM2_MID, _polyval_lowtohigh

DATA = pathlib.Path(__file__).resolve().parents[1]          # server/data
B, S, NH, HD = 256, 128, 12, 64
CEIL = 0.093
TARGET = 0.065            # place inflated Σmax here (0.7×ceiling, headroom for run-to-run HE noise)
TRIGGER = 0.7 * CEIL      # patch a head only if repos Σmax would exceed this


def sigma_max_per_head(Xn, w, layer_id, mask):
    mb = (mask != 0).reshape(B, 1, 1, S)
    with torch.no_grad():
        Q = Xn @ w["W_Q"] + w["b_Q"]
        K = Xn @ w["W_K"] + w["b_K"]
        Qh = Q.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        Kh = K.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
        scores = Qh @ Kh.transpose(-1, -2)
        mid, scale, P = (SM2_MID, 64.0, P_EXP2_T) if layer_id == 2 else (SM1_MID, 32.0, P_EXP1_T)
        eu = _polyval_lowtohigh(P, scores - (mid / scale)) ** 2
        eu = torch.where(mb.expand_as(eu), eu, torch.zeros_like(eu))
        sig = eu.sum(-1)
        qm = mask.bool()
        return np.array([float(sig[:, h, :][qm].max()) for h in range(NH)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sst2")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--force-all", action="store_true",
                    help="patch EVERY head at this layer (not just over-trigger) to TARGET/Σmax — "
                         "use for known-divergent layers (L1) where the probe under-estimates")
    ap.add_argument("--target", type=float, default=TARGET,
                    help="placement target for patched heads (default 0.065=0.7×ceiling; "
                         "use floor 0.0088 for max HE-inflation headroom)")
    ap.add_argument("--table", default=None,
                    help="exp_c table to patch in place (default server/data/<task>/softmax_exp_c.npy)")
    args = ap.parse_args()
    i = args.layer
    ehf.LN_MODE = "hybrid"; ehf.MASK_ON = True
    cref = DATA / args.task / "cascade_ref"
    layers, _, _ = ehf.load_folded(args.task)
    mask = torch.as_tensor(np.load(cref / "mask.npy"), dtype=ehf.DT, device=ehf.DEV)
    he_prev = DATA / args.task / "he_chain" / f"layer{i-1}_he_n.npy"
    Xn = torch.as_tensor(np.load(he_prev), dtype=ehf.DT, device=ehf.DEV)
    smax = sigma_max_per_head(Xn, layers[i], i, mask)

    tbl_path = pathlib.Path(args.table) if args.table else DATA / args.task / "softmax_exp_c.npy"
    tbl = np.load(tbl_path)
    target = args.target
    SMAX_CAP = 1.0e6   # guard: probe poly can overflow to inf on huge inputs → cap so exp_c never hits 0
    patched = []
    for h in range(NH):
        sm = smax[h]
        if not np.isfinite(sm) or sm > SMAX_CAP:
            sm = SMAX_CAP          # huge/inf → tiny-but-nonzero exp_c (never 0, which would kill the layer)
        repos = sm * tbl[i, h]
        if args.force_all or repos > TRIGGER:
            new = target / sm
            if new < tbl[i, h]:    # only tighten, never loosen a head that's already safer
                old = tbl[i, h]; tbl[i, h] = new
                patched.append((h, sm, old, new))
    if patched:
        np.save(tbl_path, tbl)
        for h, sm, old, new in patched:
            print(f"  L{i} h{h}: HE Σmax={sm:.3e}  exp_c {old:.4f} → {new:.4e}  (repos was {sm*old:.3f} > {TRIGGER:.3f})")
        print(f"  PATCHED {len(patched)} head(s) at L{i}")
    else:
        print(f"  L{i}: no over-ceiling head (all repos ≤ {TRIGGER:.3f}) — no patch")


if __name__ == "__main__":
    main()

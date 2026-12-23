"""Build a NO-PEEK, deployable exp_c table from HE-on-train measurements.

This is the legitimate calibration: TRAIN is the model owner's own data (decryptable
offline); VALIDATION is never peeked. Given K TRAIN batches that were each run through
the HE cascade (surviving via force-all-L1 floor patching; he_calib_on_train.sh),
measure the REAL per-(layer,head) HE Σmax from each batch's decrypted he_chain outputs,
take the CONSERVATIVE max over all train batches (× safety factor), and set
    exp_c[L,h] = FLOOR / (Σmax_conservative · safety).
Layer 0 keeps the plaintext-calib value (L0 input = embedding, no upstream HE error).

The resulting table is FIXED — apply it to validation with NO per-batch patching.

Run (he_calib_on_train.sh does this as its last step):
  python3 server/data/generator/build_he_on_train_expc.py --base sst2 --variants sst2_train_b0 \
      --plaintext-l0 <plaintext table of calibrate_softmax_exp_c.py --out> --out <new table> --safety 1.5
"""
import argparse, pathlib, sys, os
import numpy as np, torch
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_he_faithful as ehf
from patch_expc_he import sigma_max_per_head, NH  # reuse the deployed-poly Σ measurement
DATA = pathlib.Path(__file__).resolve().parents[1]          # server/data
S = 128
FLOOR = 0.0088   # he_inv window floor (place each head's HE Σmax here for max ceiling headroom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base task (sst2) for folded weights")
    ap.add_argument("--variants", nargs="+", required=True,
                    help="TRAIN variant dirs that already have he_chain/layer*_he_n.npy "
                         "(e.g. sst2_train_b0 sst2_train_b256 ...). NEVER pass validation variants.")
    ap.add_argument("--plaintext-l0", required=True,
                    help="a plaintext-calib exp_c .npy to copy L0 (and any layer with no train data) from")
    ap.add_argument("--out", required=True, help="output exp_c .npy path")
    ap.add_argument("--safety", type=float, default=1.5,
                    help="extra headroom multiplier on Σmax (≥1; bigger = safer but more clamp)")
    args = ap.parse_args()
    ehf.LN_MODE = "hybrid"; ehf.MASK_ON = True
    layers, _, _ = ehf.load_folded(args.base)

    base_tbl = np.load(args.plaintext_l0)
    expc = base_tbl.copy()           # start from plaintext-calib (keeps L0 + any untouched layer)
    covered = np.zeros((12, NH), dtype=bool)

    for L in range(1, 12):           # L0 keeps plaintext (no upstream HE error)
        smax = np.zeros(NH)
        any_data = False
        for v in args.variants:
            he_prev = DATA / v / "he_chain" / f"layer{L-1}_he_n.npy"
            mask_p = DATA / v / "cascade_ref" / "mask.npy"
            if not he_prev.exists():
                print(f"  [skip] {v} L{L}: {he_prev.name} missing"); continue
            mask = torch.as_tensor(np.load(mask_p), dtype=ehf.DT, device=ehf.DEV)
            Xn = torch.as_tensor(np.load(he_prev), dtype=ehf.DT, device=ehf.DEV)
            # Skip diverged inputs: a blown-up layer{L-1} (e.g. a train batch that
            # diverged upstream) cannot yield a valid Σ for layer L. Its clean layers
            # (e.g. L1 from a clean L0) are still used; only the corrupted ones drop.
            xmax = float(Xn.abs().max())
            if (not torch.isfinite(Xn).all()) or xmax > 100.0:
                print(f"  [skip] {v} L{L}: input layer{L-1} diverged (|max|={xmax:.2e}) — excluded from Σ"); continue
            any_data = True
            s = sigma_max_per_head(Xn, layers[L], L, mask)   # real HE Σmax, deployed poly
            smax = np.maximum(smax, s)                       # conservative: max over train batches
        if not any_data:
            print(f"  [warn] L{L}: no train data — keeping plaintext-calib value"); continue
        for h in range(NH):
            sm = smax[h] * args.safety
            if sm > 1e-30:
                expc[L, h] = FLOOR / sm
                covered[L, h] = True
    np.save(args.out, expc)
    print(f"built {args.out}: covered {int(covered.sum())}/{11*NH} (layer,head) from HE-on-train "
          f"(safety×{args.safety}); L0 + uncovered kept plaintext.")
    for h in [0, 1, 4, 6, 11]:
        print(f"  L1 h{h}: exp_c={expc[1,h]:.4e}")


if __name__ == "__main__":
    main()

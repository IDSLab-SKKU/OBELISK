"""Per-(layer,head) softmax exp_c calibration for cross-task HE cascade survival.

The softmax he_inv (1/Σ) diverges when a head's row-sum Σ exceeds its ceiling
(~0.1) and clamps when Σ < floor. A single global exp_c cannot fit sm1's full Σ
range (~4.8 decades > he_inv's ~3.5-decade window), so we calibrate a PER-(layer,
head) exp_c that centers each head's Σ inside the window. exp_c is mask-folded in
the HE block (level-free), and softmax is scale-invariant, so it only repositions
Σ for he_inv without changing the softmax result.

For each task we run the faithful plaintext cascade (eval_he_faithful, healthy at
every layer thanks to the range-free he_inv_sim), record per-(layer,head) Σmax over
the real-key rows, and set
    exp_c[layer, head] = TARGET / Σmax[layer, head]
so the worst row lands at TARGET — guaranteeing NO ceiling overshoot (divergence).
Heads whose intra-Σ range exceeds the window get bounded floor-clamp on their
smallest rows (no divergence). 99.4% of heads fit fully.

Output: server/data/<task>/softmax_exp_c.npy  shape [12, 12] float64 (layer, head).

Run: python3 server/data/generator/calibrate_softmax_exp_c.py --task rte

Calibration reads the training fixture (cascade_calib/, train[0:256]; never the
validation split) and places each head's Σmax at the he_inv floor (8.8e-3),
which leaves 10.6x headroom below the he_inv ceiling (0.093) for the encryption
noise. Rows whose Σ falls below the floor only clamp (bounded
under-normalization).
"""

# NOTE: server/data/<task>/softmax_exp_c.npy ships with this repository; it is the table every
# reported run used, and it comes from training data only, by one of two routes:
#   plaintext route  this script on train[0:256] (cascade_calib) at a per-task --target
#   encrypted route  this script's table as the start, then train[0:256] run under encryption
#                    and each head re-placed from the decrypted layer outputs
#                    (he_calib_on_train.sh -> patch_expc_he.py, build_he_on_train_expc.py)
# The plaintext pass cannot see the row-sum inflation that encryption adds, so where it drives
# he_inv(1/sum) out of its window the task needs the encrypted route (README.md, "Calibration
# tables"). Write a rebuilt table elsewhere with --out and compare it before replacing the
# shipped one; without --out this script overwrites server/data/<task>/softmax_exp_c.npy.

import argparse, sys, pathlib
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE))
import eval_he_faithful as ehf
from _common import DT, DEV, TASKS

DATA = pathlib.Path(__file__).resolve().parents[1]
N_LAYERS, N_HEADS = 12, 12
CEILING = 0.10            # he_inv divergence ceiling (re-confirmed by --he-inv-sweep-narrow, Task 1)


def measure_sigma_max(task, fixture_dir):
    """Run the faithful cascade; return Σmax[layer, head] over real rows."""
    smax = np.zeros((N_LAYERS, N_HEADS), dtype=np.float64)
    P1, P2 = ehf.P_EXP1_T, ehf.P_EXP2_T
    orig = ehf.softmax_he

    def patched(scores, layer_id, key_mask, relerr=0.01):
        mid, scale, P = (ehf.SM2_MID, 64.0, P2) if layer_id == 2 else (ehf.SM1_MID, 32.0, P1)
        exp_u = ehf._polyval_lowtohigh(P, scores - (mid / scale)) ** 2
        if key_mask is not None:
            mb = (key_mask != 0)
            exp_u = torch.where(mb, exp_u, torch.zeros_like(exp_u))
        sig = exp_u.sum(-1)  # [B, H, Sq]
        for h in range(sig.shape[1]):
            sh = sig[:, h, :].flatten()
            sh = sh[sh > 1e-30]
            if sh.numel():
                smax[layer_id, h] = max(smax[layer_id, h], float(sh.max()))
        return orig(scores, layer_id, key_mask, relerr)

    ehf.LN_MODE = "hybrid"
    layers, pooler, classifier = ehf.load_folded(task)
    emb_path = DATA / task / fixture_dir / "embedding.npy"
    mask_path = DATA / task / fixture_dir / "mask.npy"
    if not emb_path.exists() or not mask_path.exists():
        raise FileNotFoundError(
            f"calibration fixture missing for task={task} fixture_dir={fixture_dir}\n"
            f"  expected: {emb_path}\n            {mask_path}\n"
            f"  generate: python3 server/data/generator/dump_calib_fixture.py --task {task}")
    emb = torch.as_tensor(np.load(emb_path), dtype=DT, device=DEV)
    mask = torch.as_tensor(np.load(mask_path), dtype=DT, device=DEV)
    ehf.softmax_he = patched
    try:
        with torch.no_grad():
            ehf.cascade(emb, layers, pooler, classifier, mask)
    finally:
        ehf.softmax_he = orig
    return smax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rte", choices=list(TASKS.keys()))
    ap.add_argument("--fixture-dir", default="cascade_calib",
                    help="calibration fixture (training split)")
    ap.add_argument("--target", type=float, default=8.8e-3,
                    help="ABSOLUTE Σ placement for each head's calib Σmax. Default = measured "
                         "he_inv floor (sweep 2026-06-11: floor 0.0088, ceiling 0.093 → 10.6x "
                         "ceiling headroom). Alternative 3.5e-3 = ceiling/26.4 covers the worst "
                         "measured trajectory inflation at the cost of soft sub-floor clamping.")
    ap.add_argument("--out", default=None,
                    help="output .npy (default: overwrite server/data/<task>/softmax_exp_c.npy)")
    args = ap.parse_args()

    target = args.target
    smax = measure_sigma_max(args.task, args.fixture_dir)
    if (smax <= 0).any():
        bad = np.argwhere(smax <= 0)
        raise RuntimeError(f"{args.task}: Σmax==0 at (layer,head) {bad.tolist()} — cascade may have diverged")

    exp_c = target / smax
    out = pathlib.Path(args.out) if args.out else DATA / args.task / "softmax_exp_c.npy"
    np.save(out, np.ascontiguousarray(exp_c))

    print(f"=== {args.task} per-(layer,head) exp_c  fixture={args.fixture_dir}  "
          f"TARGET={target:.2e} (ceiling headroom {CEILING/target:.1f}x) ===")
    print(f"  Σmax range [{smax.min():.2e}, {smax.max():.2e}]")
    print(f"  exp_c range [{exp_c.min():.3f}, {exp_c.max():.1f}]")
    for l in range(N_LAYERS):
        tag = "sm2" if l == 2 else "sm1"
        print(f"   L{l:<2}[{tag}] exp_c {exp_c[l].min():8.3f} .. {exp_c[l].max():10.2f}   (Σmax {smax[l].max():.2e})")
    print(f"  wrote {out}  shape={exp_c.shape}")


if __name__ == "__main__":
    main()

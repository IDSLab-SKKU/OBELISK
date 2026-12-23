#!/usr/bin/env python3
"""Widen the RMSNorm invsqrt basin for deep layers (HE-drift robustness).

Each deep layer's calibrated invsqrt Chebyshev fits a narrow basin [lo, hi≈10.5]
tuned to the PLAINTEXT S·mean(x²) envelope. In the HE cascade, accumulated noise
drifts a few cells ~2× past hi (measured L25 rmsnorm1: worst 1.96× hi), and the
deg-6 poly extrapolates catastrophically outside its fit interval → the cell's
invsqrt explodes → attention amplifies it → cascade death.

Fix: refit each deep layer's deg-6 invsqrt over a WIDER basin [lo, WIDEN·(hi-lo)+lo]
using that layer's own S/eps. The extra width costs almost nothing on the bulk
because the 1 Goldschmidt refinement iteration cleans up the looser init (verified:
hi 10.5→30 keeps rmsnorm cos ≥ 0.9999987). Cells beyond the wide basin are still
the guard's job (they are corrupted, ~30×+, not legit drift).

Writes  <OUT>/layer<L>.npy  = flat [prescale, eps, mid, half, coef×(deg+1)]  —
same layout as weights/rmsnorm_invsqrt_cheb_coeffs.npy, loaded by the harness
knob OBELISK_LLAMA_RMSNORM_WIDE_DIR.
"""
import os, pathlib
import numpy as np
import numpy.polynomial.chebyshev as C

# Repo-relative default (script at reference/pytorch_refs/llama/); ROOT/OUT env-overridable.
_REPO = pathlib.Path(__file__).resolve().parents[3]
ROOT = pathlib.Path(os.environ.get("ROOT", _REPO / "reference" / "data" / "llama"))
OUT  = pathlib.Path(os.environ.get(
    "OUT", _REPO / "reference" / "data" / "llama_sst2" / "rmsnorm_wide"))
FROM = int(os.environ.get("WIDE_FROM", 18))    # first layer to widen
TO   = int(os.environ.get("WIDE_TO", 31))      # last layer (inclusive)
WIDEN = float(os.environ.get("WIDEN", 3.0))    # hi_new = lo + WIDEN·(hi_old − lo)
DEG  = 6
OUT.mkdir(parents=True, exist_ok=True)

print(f"[wide-rms] widen ×{WIDEN} basin for layers {FROM}..{TO} → {OUT}")
for L in range(FROM, TO + 1):
    src = ROOT / f"layer{L}" / "weights" / "rmsnorm_invsqrt_cheb_coeffs.npy"
    c = np.load(src)
    S, eps, mid, half = float(c[0]), float(c[1]), float(c[2]), float(c[3])
    lo, hi = mid - half, mid + half
    hi_new = lo + WIDEN * (hi - lo)
    xf = np.linspace(lo, hi_new, 4000, dtype=np.float64)
    target = 1.0 / np.sqrt(xf + S * eps)                 # eps-shifted, exact HE recipe
    cheb = C.Chebyshev.fit(xf, target, DEG, domain=[lo, hi_new])
    approx = cheb(xf)
    rel = np.abs(approx / target - 1.0).max()
    mid_new, half_new = (lo + hi_new) / 2.0, (hi_new - lo) / 2.0
    flat = np.concatenate([[S, eps, mid_new, half_new], cheb.coef]).astype(np.float64)
    np.save(OUT / f"layer{L}.npy", np.ascontiguousarray(flat))
    print(f"  L{L:2d}: S={S:6.0f} basin [{lo:.2f},{hi:.2f}]→[{lo:.2f},{hi_new:.2f}]  "
          f"init rel-err={rel:.2e}  (Goldschmidt refines to ~{rel/10:.1e})")
print(f"[wide-rms] done → {OUT}")

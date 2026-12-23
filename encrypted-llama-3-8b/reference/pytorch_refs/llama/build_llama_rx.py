#!/usr/bin/env python3
"""Build the LLaMA prescription tables from TRAIN-prompt calibration only.

Inputs (all from SST-2 train prompts, exact-function mirror runs):
  --calib  calib_train_b{k}.npz  (he_mirror_cascade.py --stats): RMSNorm t, SiLU |s| maxima
  --ref    ref_b{k}/ref_L{l}.npz (calib_softmax_ref.py): shifted-score ranges per head

Outputs (--out DIR), read by he_mirror_cascade.py --rx DIR:
  softmax  sm_ref [32,32] (0 = BOS key, 1 = own key), sm_dom [32,32,2] (lo, hi of the
           shifted score d), sm_cheb [32,32,12] (P(d) ~ e^{8d}, Chebyshev on u=(d-mid)/half),
           sm_kappa [32,32] (E = kappa*P^2 replaces exp_c*C/(sq+1)*P^2), meta sigma floor
  rmsnorm  rms_coef [32,11] (same layout as rmsnorm_invsqrt_cheb_coeffs.npy, same S and eps,
           basin [0.5, max(old hi, RMS_MARGIN * train max)]), meta gs_iters
  silu     silu_W [32] (window in s = gate/8 per layer), silu_deg [32], silu_cheb [32,129]
           (Chebyshev coefficients in u = s/W)
"""
import argparse
import json
import pathlib

import numpy as np
from numpy.polynomial import chebyshev as C

D = "reference/data/llama"
NL, NH, FF = 32, 32, 14336
SM_DEG = 11
SM_LO_MARGIN = 1.30          # lo = 1.30 * train min of d
SM_HI_PAD = 0.20             # hi = train max of d + 0.20 (b0/b1 max differ by up to 0.17)
SM_CUT = -0.45               # relative accuracy above, small absolute value below
SM_GAMMA = 0.05              # allowed |P| below the cut, relative to e^{8*cut}
SIGMA_TOP = 0.01             # kappa puts the largest train row sum at sigma'' = floor + 0.01 (100x below 1.0078;
                             # one batch's row-sum max reached 27.7x the other two's)
GS_UPDATE_ITERS = 9          # Goldschmidt iterations after he_inv (deployed 5) and in the renorm (deployed 6):
GS_RENORM_ITERS = 9          # single ciphertext per head, after a bootstrap, so the extra levels are free
SIGMA_FLOOR = 0.002
HEINV_EPS_LOG2 = 9            # he_inv Newton schedule covers sigma'' in [2^-9, 1]
R_MARGIN = 1.10
RMS_MARGIN = 1.5
RMS_GS = 2
SILU_MARGIN = 2.5            # per-layer window W_l = max(1, 2.5 * train max); one batch's layer max reached 1.6x the other two's
SILU_DEGS = [16, 24, 32, 48, 64, 96, 127]   # 127 = 8 levels in the Chebyshev BSGS (128 needs T_128, 9 levels)
SILU_TOL = 2e-3             # smallest degree whose max |error| on the window is below this


def silu(x):
    return x / (1.0 + np.exp(-x))


def fit_exp(lo, hi, iters=60):
    """Lawson-reweighted LS: relative error of e^{8d} above SM_CUT, absolute below."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    u = np.cos(np.pi * (np.arange(12000) + 0.5) / 12000)
    d = mid + half * u
    f = np.exp(8 * d)
    cut = max(SM_CUT, lo)
    w = np.where(d >= cut, 1 / f, 1 / (SM_GAMMA * np.exp(8 * cut)))
    V = C.chebvander(u, SM_DEG)
    lw = np.ones_like(u)
    for _ in range(iters):
        sw = w * np.sqrt(lw)
        c = np.linalg.lstsq(V * sw[:, None], f * sw, rcond=None)[0]
        e = np.abs(V @ c - f) * w
        lw = lw * e / e.mean(); lw /= lw.mean()
    return c


def fit_silu(W, deg, iters=30):
    """Lawson minimax of silu(8*W*u) on u in [-1, 1]; Chebyshev coefficients."""
    x = np.cos(np.pi * (np.arange(8000) + 0.5) / 8000)
    f = silu(8 * W * x)
    V = C.chebvander(x, deg)
    lw = np.ones_like(x)
    for _ in range(iters):
        c = np.linalg.lstsq(V * np.sqrt(lw)[:, None], f * np.sqrt(lw), rcond=None)[0]
        e = np.abs(V @ c - f); lw = lw * e / e.mean(); lw /= lw.mean()
    u = np.linspace(-1, 1, 20001)
    return c, float(np.abs(C.chebval(u, c) - silu(8 * W * u)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True, help="ref_b{k} directories")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cal = [np.load(p) for p in args.calib]
    meta = {"sigma_floor": SIGMA_FLOOR, "sigma_top": SIGMA_TOP, "rms_gs": RMS_GS,
            "silu_margin": SILU_MARGIN, "rms_margin": RMS_MARGIN, "sources": {"calib": args.calib, "ref": args.ref}}

    # ── softmax ────────────────────────────────────────────────────────────
    refs = [[np.load(f"{r}/ref_L{l}.npz") for l in range(NL)] for r in args.ref]
    agg = lambda k, fn: fn(np.stack([refs[i][l][k] for i in range(len(refs))]), axis=0)
    sm_ref = np.zeros((NL, NH), np.int64); sm_dom = np.zeros((NL, NH, 2))
    sm_cheb = np.zeros((NL, NH, SM_DEG + 1)); sm_kappa = np.zeros((NL, NH))
    report = []
    for l in range(NL):
        Rr = np.max([refs[i][l]["R16max_real"] for i in range(len(refs))], 0)
        Rp = np.max([refs[i][l]["R16max_pad"] for i in range(len(refs))], 0)
        dmin = np.minimum(np.min([refs[i][l]["dmin_real"] for i in range(len(refs))], 0),
                          np.min([refs[i][l]["dmin_pad"] for i in range(len(refs))], 0))
        dmax = np.maximum(np.max([refs[i][l]["dmax_real"] for i in range(len(refs))], 0),
                          np.max([refs[i][l]["dmax_pad"] for i in range(len(refs))], 0))
        R = np.maximum(Rr, Rp)
        for h in range(NH):
            r = int(np.argmin(R[h]))
            sm_ref[l, h] = r
            lo = SM_LO_MARGIN * min(dmin[h, r], -0.4)
            hi = max(dmax[h, r], 0.05) + SM_HI_PAD
            c = fit_exp(lo, hi)
            sm_dom[l, h] = (lo, hi); sm_cheb[l, h] = c
            p0 = C.chebval((0 - (lo + hi) / 2) / ((hi - lo) / 2), c)
            sm_kappa[l, h] = SIGMA_TOP / (p0 * p0 * R[h, r] * R_MARGIN)
            report.append((l, h, r, lo, hi, R[h, r]))
    np.save(out / "sm_ref.npy", sm_ref); np.save(out / "sm_dom.npy", sm_dom)
    np.save(out / "sm_cheb.npy", sm_cheb); np.save(out / "sm_kappa.npy", sm_kappa)

    # ── RMSNorm ────────────────────────────────────────────────────────────
    rms = np.zeros((NL, 11))
    for l in range(NL):
        cf = np.load(f"{D}/layer{l}/weights/rmsnorm_invsqrt_cheb_coeffs.npy")
        S, eps, mid, half = cf[:4]
        tmax = max(float(z[f"{nm}_t_L{l}"].max()) for z in cal for nm in ("rms1", "rms2"))
        lo, hi = 0.5, max(mid + half, RMS_MARGIN * tmax)
        xf = np.linspace(lo, hi, 40000)
        coef = C.Chebyshev.fit(xf, 1 / np.sqrt(xf + S * eps), 6, domain=[lo, hi]).coef
        rms[l] = [S, eps, (lo + hi) / 2, (hi - lo) / 2, *coef]
    np.save(out / "rms_coef.npy", rms)

    # ── SiLU: one window per layer, Chebyshev degree chosen for SILU_TOL ───
    silu_W = np.zeros(NL); silu_deg = np.zeros(NL, np.int64); silu_err = np.zeros(NL)
    silu_cheb = np.zeros((NL, max(SILU_DEGS) + 1))
    for l in range(NL):
        m = max(float(z[f"{nm}_L{l}"].max()) for z in cal for nm in ("silu_chmax_real", "silu_chmax_pad")
                if f"{nm}_L{l}" in z.files)
        W = max(1.0, SILU_MARGIN * m)
        for deg in SILU_DEGS:
            c, err = fit_silu(W, deg)
            if err <= SILU_TOL:
                break
        silu_W[l], silu_deg[l], silu_err[l] = W, deg, err
        silu_cheb[l, : deg + 1] = c
    np.save(out / "silu_W.npy", silu_W); np.save(out / "silu_deg.npy", silu_deg)
    np.save(out / "silu_cheb.npy", silu_cheb)
    meta["silu_err"] = silu_err.tolist()
    meta["heinv_eps_log2"] = HEINV_EPS_LOG2
    meta["gs_update_iters"] = GS_UPDATE_ITERS; meta["gs_renorm_iters"] = GS_RENORM_ITERS
    json.dump(meta, open(out / "meta.json", "w"), indent=1)

    nself = int((sm_ref == 1).sum())
    print(f"[rx] softmax: {nself} heads use their own key; domain lo {sm_dom[..., 0].min():.2f}..{sm_dom[..., 0].max():.2f}, "
          f"hi {sm_dom[..., 1].min():.2f}..{sm_dom[..., 1].max():.2f}; kappa*P(0)^2 min {(sm_kappa).min():.2e}")
    print(f"[rx] rmsnorm: hi {rms[:, 2].min() + rms[:, 3].min():.2f}..{(rms[:, 2] + rms[:, 3]).max():.2f}, gs {RMS_GS}")
    print(f"[rx] silu: W {np.round(silu_W, 2).tolist()}")
    print(f"[rx] silu: degree {silu_deg.tolist()}, max err {silu_err.max():.1e}")
    print(f"[rx] wrote {out}")


if __name__ == "__main__":
    main()

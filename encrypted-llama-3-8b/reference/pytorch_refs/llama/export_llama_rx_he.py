#!/usr/bin/env python3
"""Export a prescription (build_llama_rx.py) into the files the HE decoder reads.

  python reference/pytorch_refs/llama/export_llama_rx_he.py --rx reference/data/llama_sst2/rx_v3

Writes into <rx>/he/:
  k0.npy          [32,1024]  BOS key per layer: rmsnorm(sink_ref[l]) @ W_k (RoPE at position 0 is
                             the identity). Subtracted from every post-RoPE K ciphertext, so each
                             score becomes q.(k_j - k0) = t_j - t_BOS (0 levels).
  sm_ref.npy      [32,32]    0 = BOS reference, 1 = own key (subtract score ciphertext 0 as well)
  sm_half.npy     [32,32]    W_q of head h is scaled by 1/half (the 1/32 softmax scale stays)
  sm_off.npy      [32,32]    -mid/half, added to every score ciphertext before the polynomial
  sm_mono.npy     [32,32,12] P(u) in the monomial basis of u = (d - mid)/half, low to high
  sm_kappa.npy    [32,32]    causal mask value (replaces exp_c * C / len)
  rms/layer{l}.npy [11]      RMSNorm coefficients, same layout as rmsnorm_invsqrt_cheb_coeffs.npy
  silu_W.npy      [32]       W_gate of layer l is scaled by 1/(8 W_l) instead of 1/8
  silu_cheb.npy   [32,129]   Chebyshev coefficients of silu(8 W_l u) on u in [-1,1]
  silu_deg.npy    [32]
  env.sh                     the environment the run needs (floor, epsilon, Goldschmidt counts, ...)
"""
import argparse
import json
import pathlib

import numpy as np
from numpy.polynomial import chebyshev as C

D = "reference/data"
NL, NH, NKV, HD, H = 32, 32, 8, 128, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rx", required=True)
    args = ap.parse_args()
    rx = pathlib.Path(args.rx); out = rx / "he"; (out / "rms").mkdir(parents=True, exist_ok=True)
    meta = json.load(open(rx / "meta.json"))
    sink = np.load(f"{D}/llama_sst2/sink_ref.npy")                 # [33, 4096], layer-l input row 0
    rms = np.load(rx / "rms_coef.npy")

    k0 = np.zeros((NL, NKV * HD))
    for l in range(NL):
        S, eps = float(rms[l, 0]), float(rms[l, 1])
        x0 = sink[l]
        n0 = x0 / np.sqrt(S * ((x0 * x0).mean() + eps))
        k0[l] = n0 @ np.load(f"{D}/llama/layer{l}/folded/W_k.npy")
    np.save(out / "k0.npy", k0)

    dom = np.load(rx / "sm_dom.npy"); cheb = np.load(rx / "sm_cheb.npy")
    mid = (dom[..., 0] + dom[..., 1]) / 2; half = (dom[..., 1] - dom[..., 0]) / 2
    mono = np.zeros_like(cheb)
    for l in range(NL):
        for h in range(NH):
            mono[l, h] = C.cheb2poly(cheb[l, h])
    u = np.linspace(-1, 1, 4001)
    err = max(float(np.abs(np.polynomial.polynomial.polyval(u, mono[l, h]) - C.chebval(u, cheb[l, h])).max())
              for l in range(NL) for h in range(NH))
    # every file is float64: the C++ loader (io::load_npy_f64) reads only f8
    np.save(out / "sm_ref.npy", np.load(rx / "sm_ref.npy").astype(np.float64)); np.save(out / "sm_half.npy", half)
    np.save(out / "sm_off.npy", -mid / half); np.save(out / "sm_mono.npy", mono)
    np.save(out / "sm_kappa.npy", np.load(rx / "sm_kappa.npy"))

    for l in range(NL):
        np.save(out / "rms" / f"layer{l}.npy", rms[l])
    for k in ("silu_W", "silu_deg"):
        np.save(out / f"{k}.npy", np.load(rx / f"{k}.npy").astype(np.float64))
    cheb = np.load(rx / "silu_cheb.npy")                           # pad to the fixed [32,129] the C++ reads
    assert cheb.shape[0] == NL and cheb.shape[1] <= 129
    np.save(out / "silu_cheb.npy", np.pad(cheb, ((0, 0), (0, 129 - cheb.shape[1]))).astype(np.float64))

    env = {
        "OBELISK_LLAMA_RX_DIR": str(out.resolve()),
        "OBELISK_CAUSAL_SM_SIGMA_FLOOR": meta["sigma_floor"],
        "OBELISK_CAUSAL_SM_INV_EPS_LOG2": meta["heinv_eps_log2"],
        "OBELISK_CAUSAL_SM_GS_ITERS": meta["gs_update_iters"],
        "OBELISK_CAUSAL_SM_RENORM_GS_ITERS": meta["gs_renorm_iters"],
        "OBELISK_CAUSAL_SM_C": 1,
        "OBELISK_LLAMA_C_FLOOR_L": 99,
        "OBELISK_LLAMA_RMSNORM_WIDE_DIR": str((out / "rms").resolve()),
        "OBELISK_LLAMA_RMSNORM_WIDE_FROM": 0,
        "OBELISK_RMSNORM_GS_ITERS": meta["rms_gs"],
        "OBELISK_RMSNORM_LOWENTRY": 1,
    }
    with open(out / "env.sh", "w") as f:
        f.write(f"# from {rx} ({meta.get('sources', {})})\n")
        for k, v in env.items():
            f.write(f"export {k}={v}\n")
    print(f"[export] k0 |max| {np.abs(k0).max():.3g}; sm monomial |c| max {np.abs(mono).max():.3g} "
          f"(Chebyshev->monomial error {err:.1e}); half {half.min():.3f}..{half.max():.3f}; "
          f"off {(-mid / half).min():.3f}..{(-mid / half).max():.3f}")
    print(f"[export] wrote {out}")


if __name__ == "__main__":
    main()

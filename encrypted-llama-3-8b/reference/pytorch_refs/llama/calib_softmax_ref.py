#!/usr/bin/env python3
"""Per-head reference-key statistics for the shifted causal softmax (prescription).

The HE softmax evaluates E = kappa * P(t)^2 with P ~ c0*e^{8t} and normalizes twice, so
any per-row constant subtracted from the scores cancels. Subtracting a reference score
t_ref (the BOS key, whose hidden state is input-independent, or the query's own key,
anti-diagonal ciphertext 0) bounds the polynomial's input. This script measures, on
saved layer inputs (he_mirror_cascade.py --save-hidden, exact functions, TRAIN prompts),
for every layer, head and reference in {BOS, SELF}:

  d = t - t_ref over the valid causal keys of each query row,
  dmax / dmin per row, R16 = sum exp(16 d) (the P^2 row sum relative to the reference),
  R32 = sum exp(32 d) (the softmax denominator), how often the reference is the row max,
  and the d-range of keys that carry softmax mass (p >= 1e-3, p >= 1e-5).

Real rows (sq < seq_len) and pad rows are kept apart: real rows set accuracy, pad rows
only need to stay bounded (a huge pad slot garbles a whole bootstrap).

  python reference/pytorch_refs/llama/calib_softmax_ref.py --hidden DIR --seqlen NPY \
      --layers 0-31 --threads 6 --out OUT_PREFIX      (writes OUT_PREFIX_L{l}.npz)
"""
import argparse

import numpy as np
import torch

D = "reference/data/llama"
B, SEQ, NH, NKV, HD = 256, 128, 32, 8, 128
REFS = ("bos", "self")
HBINS = np.linspace(-4.0, 3.0, 141)        # 0.05-wide bins of d


def rope(v, cosT, sinT):
    c = cosT[None, :, None, :]; s = sinT[None, :, None, :]
    a, b = v[..., :64], v[..., 64:]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def parse_layers(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--seqlen", required=True)
    ap.add_argument("--layers", default="0-31")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dt = torch.float64
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dt)

    seq_len = np.load(args.seqlen).astype(int)
    real = torch.zeros(B, SEQ, dtype=torch.bool)
    for b in range(B):
        real[b, : seq_len[b]] = True
    pad = ~real
    causal = torch.tril(torch.ones(SEQ, SEQ, dtype=torch.bool))
    valid = causal.unsqueeze(0).expand(B, SEQ, SEQ)
    cosT = T(np.load(f"{D}/layer0/weights/rope_cos.npy")).T
    sinT = T(np.load(f"{D}/layer0/weights/rope_sin.npy")).T
    eye = torch.eye(SEQ, dtype=torch.bool)

    for l in parse_layers(args.layers):
        x = T(np.load(f"{args.hidden}/layer{l}_in.npy"))
        cf = np.load(f"{D}/layer{l}/weights/rmsnorm_invsqrt_cheb_coeffs.npy")
        S, eps = float(cf[0]), float(cf[1])
        n = x / torch.sqrt(S * ((x * x).mean(-1, keepdim=True) + eps))
        del x
        Wq = T(np.load(f"{D}/layer{l}/folded/W_q.npy")); Wk = T(np.load(f"{D}/layer{l}/folded/W_k.npy"))
        Q = rope((n @ Wq).view(B, SEQ, NH, HD), cosT, sinT)
        K = rope((n @ Wk).view(B, SEQ, NKV, HD), cosT, sinT)
        del n, Wq, Wk

        o = {k: np.zeros((NH, len(REFS)), dtype=np.float64) for k in
             ["dmax_real", "dmax_pad", "dmin_real", "dmin_pad", "R16max_real", "R16max_pad",
              "R16q999_real", "R16min_real", "R16min_pad", "argmax_frac_real",
              "dmax_q9999_real", "imp3_lo", "imp5_lo", "imp3_hi"]}
        o["R16max_pos"] = np.zeros((NH, len(REFS), SEQ))      # per query position, all rows
        o["R16min_pos"] = np.zeros((NH, len(REFS), SEQ))
        o["hist_all"] = np.zeros((NH, len(REFS), len(HBINS) - 1))   # valid keys, real rows
        o["hist_mass"] = np.zeros((NH, len(REFS), len(HBINS) - 1))  # weighted by softmax prob
        o["tmax_real"] = np.zeros(NH); o["tmin_real"] = np.zeros(NH)
        for h in range(NH):
            t = torch.einsum("bqd,bkd->bqk", Q[:, :, h], K[:, :, h // 4]) / 32.0
            tv = torch.where(valid, t, torch.full_like(t, float("nan")))
            o["tmax_real"][h] = float(torch.nan_to_num(tv, nan=-1e9).amax(-1)[real].max())
            o["tmin_real"][h] = float(torch.nan_to_num(tv, nan=1e9).amin(-1)[real].min())
            amax = torch.nan_to_num(tv, nan=-1e9).argmax(-1)                # [B, SEQ]
            for r, ref in enumerate(REFS):
                if ref == "bos":
                    tr = t[:, :, 0]
                    is_ref = amax == 0
                else:
                    tr = t[:, eye]                                          # [B, SEQ] own key
                    is_ref = amax == torch.arange(SEQ)[None, :]
                d = tv - tr.unsqueeze(-1)
                dmax = torch.nan_to_num(d, nan=-1e9).amax(-1)
                dmin = torch.nan_to_num(d, nan=1e9).amin(-1)
                e16 = torch.nan_to_num(torch.exp(16.0 * d), nan=0.0)
                R16 = e16.sum(-1)
                e32 = torch.nan_to_num(torch.exp(32.0 * (d - dmax.unsqueeze(-1))), nan=0.0)
                p = e32 / e32.sum(-1, keepdim=True)                         # softmax probs
                o["dmax_real"][h, r] = float(dmax[real].max())
                o["dmax_pad"][h, r] = float(dmax[pad].max()) if pad.any() else -1e9
                o["dmin_real"][h, r] = float(dmin[real].min())
                o["dmin_pad"][h, r] = float(dmin[pad].min()) if pad.any() else 1e9
                o["dmax_q9999_real"][h, r] = float(torch.quantile(dmax[real][:2**24], 0.9999))
                Rr = R16[real]
                o["R16max_real"][h, r] = float(Rr.max()); o["R16min_real"][h, r] = float(Rr.min())
                o["R16q999_real"][h, r] = float(torch.quantile(Rr, 0.999))
                o["R16max_pad"][h, r] = float(R16[pad].max()) if pad.any() else 0.0
                o["R16min_pad"][h, r] = float(R16[pad].min()) if pad.any() else 0.0
                o["R16max_pos"][h, r] = R16.amax(0).numpy()
                o["R16min_pos"][h, r] = R16.amin(0).numpy()
                o["argmax_frac_real"][h, r] = float(is_ref[real].double().mean())
                rv = valid & real.unsqueeze(-1)
                dr = d[rv]; pr = p[rv]
                o["imp3_lo"][h, r] = float(dr[pr >= 1e-3].min())
                o["imp5_lo"][h, r] = float(dr[pr >= 1e-5].min())
                o["imp3_hi"][h, r] = float(dr[pr >= 1e-3].max())
                o["hist_all"][h, r] = np.histogram(dr.numpy(), HBINS)[0]
                o["hist_mass"][h, r] = np.histogram(dr.numpy(), HBINS, weights=pr.numpy())[0]
            del t, tv
        np.savez(f"{args.out}_L{l}.npz", hbins=HBINS, **o)
        best = [REFS[int(np.argmin(o['R16max_real'][h]))] for h in range(NH)]
        print(f"[ref] L{l:2d} BOS argmax {o['argmax_frac_real'][:, 0].mean()*100:5.1f}%  "
              f"BOS d [{o['dmin_real'][:, 0].min():+.2f}, {o['dmax_real'][:, 0].max():+.2f}] "
              f"R16 max {o['R16max_real'][:, 0].max():.3g} (pad {o['R16max_pad'][:, 0].max():.3g})  "
              f"SELF d [{o['dmin_real'][:, 1].min():+.2f}, {o['dmax_real'][:, 1].max():+.2f}] "
              f"R16 max {o['R16max_real'][:, 1].max():.3g}  "
              f"heads better with SELF: {[h for h in range(NH) if best[h] == 'self']}", flush=True)
        del Q, K


if __name__ == "__main__":
    main()

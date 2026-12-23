#!/usr/bin/env python3
"""Plaintext mirror of the LLaMA-3-8B HE decoder cascade (`obelisk_llama --llama-sst2 32`).

Extends he_mirror_cascade.py: adds --cuda and
--dc-shrink. The FHE-MP-CNN bootstrap shrinks the slot mean m of every ciphertext by K*m^3 (K = (2*pi/32)^2/6,
boot units; see the GD switch in encrypted-bert-base/README.md). The decoder's full-width boots (BOOT#1, BOOT#3, boundary) take v/2 (the
pairing x0.5) with no prescale or DC correction, so channel h moves by -K*(m_h/2)^3*2 = -K*m_h^3/4, m_h the mean
of v[:, :, h] over all 256x128 slots. Records the largest |m_h| per boot site and layer.
--b2 (10/14): the B=2 schedule. No boundary boot (no noise, no shrink); from layer 1 on, RMSNorm1 front-boots
its statistic ct_m = S*m instead (one ciphertext, input ct_m/D with D the power of two that brings the basin top
to <= 4): noise at the same relative level, and with --dc-shrink the shift -K*mean(ct_m/D)^3*D.

Follows the deployed approximations step by step, in float64, for the 10/12 run's
configuration:
  RMSNorm   t = S*mean(x^2) (sink rows: S0*mean(x^2) for l>=1), degree-6 Chebyshev
            seed of 1/sqrt on the per-layer basin, one Newton step, sink correction.
  attention RoPE, scores t = q.k/32 (1/sqrt(128) is folded into W_q), exp polynomial
            P (degree 11, ~c0*e^{8t} on t in [-0.5, 0.5]), E = exp_c*C/(sq+1)*P^2,
            sigma'' = sum E + 0.02, he_inv (6 fixed-k Newton steps), update_inv_D
            (square, Goldschmidt-5), renorm (Goldschmidt-6). No pad mask.
  FFN       s = n2@W_gate/8, SiLU polynomial p(s) (degree 16, window s in [-1, 1]),
            h = p(s)*up, ffn = h@W_down.
  boundary  row 0 (sink) overwritten with sink_ref[l+1]; bootstraps are the identity.
Records, per layer, how far each approximation's input leaves its design domain,
for real tokens and pad tokens separately, plus the last-token cosine against the
plaintext reference and the final SST-2 accuracy.

  python reference/pytorch_refs/llama/he_mirror_cascade.py [--layers 32] [--threads 24]
      [--out scratch.json] [--c-floor-from 17]
"""
import argparse
import json
import os
import math
import pathlib
import time

import numpy as np
import torch

D = "reference/data"
NL, NH, NKV, HD, H = 32, 32, 8, 128, 4096
SEQ, B = 128, 256

# exp polynomial, low -> high (causal_softmax.cu:51-65)
EXP_C = [8.6159793567255026e-05, 6.8771848224159944e-04, 2.7930963256543929e-03,
         7.498977565401359e-03, 1.4215211061580003e-02, 2.2272822496801577e-02,
         3.5185529331158344e-02, 4.209303463048366e-02, 2.3485771203205663e-02,
         1.732028450707452e-02, 4.6178575312360214e-02, 3.6300583669139803e-02]
EXP_ROOT = -0.6087          # P(t) changes sign here (score -19.5)
# he_inv fixed Newton constants (causal_softmax.cu:644-710)
HEINV_K = [1.9844961240310077, 1.940301987990439, 1.7923842413723456,
           1.4575907973820654, 1.1169373902851631, 1.0068842454252434]
UPDATE_SCALE = 0.9999867306466963   # 2k*delta_a in update_inv_D
SIGMA_FLOOR = 0.02
UPDATE_FLOOR = 1e-3


def heinv_schedule(eps_log2, alpha=0.01):
    """k_j of he_inv (causal_softmax.cu): kn = 2/(en+1), en <- kn*en*(2-kn*en) while en < 1-alpha."""
    en, ks = 2.0 ** -eps_log2, []
    while en < 1.0 - alpha and len(ks) < 30:
        kn = 2.0 / (en + 1.0); ks.append(kn); en = kn * en * (2.0 - kn * en)
    return ks


def chebval_t(u, c):
    """Clenshaw sum of c_k T_k(u) on a torch tensor (multi-threaded, unlike numpy chebval)."""
    c = [float(v) for v in c]
    b1 = torch.zeros_like(u); b2 = torch.zeros_like(u)
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + 2.0 * u * b1 - b2
        b2, b1 = b1, b0
    return c[0] + u * b1 - b2


def horner(coeffs, x):
    y = torch.zeros_like(x) + coeffs[-1]
    for c in reversed(coeffs[:-1]):
        y = y * x + c
    return y


def goldschmidt(x, iters):
    """(1 - (1-x)^(2^(iters+1))) / x, the loop of goldschmidt_inverse."""
    y = 1.0 - x
    res = 1.0 + y
    for _ in range(iters):
        y = y * y
        res = res * (1.0 + y)
    return res


def cheb_invsqrt(t, cf):
    mid, half = float(cf[2]), float(cf[3])
    c = [float(v) for v in cf[4:11]]
    y = (t - mid) / half
    b1 = torch.zeros_like(y); b2 = torch.zeros_like(y)
    for k in range(6, 0, -1):
        b0 = c[k] + 2.0 * y * b1 - b2
        b2, b1 = b1, b0
    return c[0] + y * b1 - b2, y


def stats(v):
    if v.numel() == 0:
        return None
    return [float(v.min()), float(v.max())]


def rmsnorm(x, l, cf, s0, real, diag, tag, exact=False, gs=1, t_fn=None):
    S, eps = float(cf[0]), float(cf[1])
    m = (x * x).mean(-1)                            # [B, SEQ]
    t = S * m
    if l >= 1:
        t[:, 0] = s0 * m[:, 0]
    if t_fn is not None:                            # B=2 front boot of ct_m (after the sink prescale)
        t = t_fn(t)
    X = t + S * eps
    r0, y = cheb_invsqrt(t, cf)
    r = r0
    for _ in range(gs):
        r = r * (1.5 - 0.5 * X * r * r)
    if exact:
        r = 1.0 / torch.sqrt(S * (m + eps))
    elif l >= 1:
        r[:, 0] = r[:, 0] * math.sqrt(s0 / S)
    lo, hi = float(cf[2]) - float(cf[3]), float(cf[2]) + float(cf[3])
    bulk = real.clone(); bulk[:, 0] = False
    pad = ~real
    diag["_t_" + tag] = t.detach().clone()
    diag[tag] = {
        "basin": [lo, hi],
        "t_real": stats(t[bulk]), "t_pad": stats(t[pad]), "t_sink": stats(t[:, 0]),
        "over_real": int((y[bulk].abs() > 1).sum()), "over_pad": int((y[pad].abs() > 1).sum()),
        "ymax_real": float(y[bulk].abs().max()), "ymax_pad": float(y[pad].abs().max()) if pad.any() else 0.0,
        "rel_err_real_max": float(((r * torch.sqrt(S * (m + eps))) - 1.0)[bulk].abs().max()),
    }
    return x * r.unsqueeze(-1)


def rope(v, cosT, sinT):
    # v [B, SEQ, heads, 128]; cosT/sinT [SEQ, 64]
    c = cosT[None, :, None, :]; s = sinT[None, :, None, :]
    a, b = v[..., :64], v[..., 64:]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=NL)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", default="")
    ap.add_argument("--c-floor-from", type=int, default=17)
    ap.add_argument("--c-floor-log2", type=float, default=31.0)
    # exact-function swaps (oracle attribution: replace one deployed approximation at a time)
    ap.add_argument("--exact-silu", action="store_true", help="SiLU(8s) instead of the degree-16 polynomial")
    ap.add_argument("--exact-exp", action="store_true", help="c0*exp(8t) instead of the exp polynomial P")
    ap.add_argument("--exact-rms", action="store_true", help="exact 1/sqrt(S(m+eps)) instead of Chebyshev + Newton")
    ap.add_argument("--exact-inv", action="store_true", help="exact 1/sigma, 1/x, 1/rs instead of he_inv and Goldschmidt")
    # calibration on other inputs (e.g. SST-2 train prompts from dump_sst2_train_embed.py)
    ap.add_argument("--embed", required=True, help="layer-0 input .npy [256,128,4096] of a training batch")
    ap.add_argument("--seqlen", default="", help="matching seq_len .npy")
    ap.add_argument("--labels", default="", help="matching labels .npy")
    ap.add_argument("--stats", default="", help="write per-layer calibration arrays (.npz)")
    ap.add_argument("--save-hidden", default="", help="directory: save each layer's input x as float32 layer{l}_in.npy")
    # prescription tables (build_llama_rx.py) and a bootstrap-noise model
    ap.add_argument("--rx", default="", help="prescription directory (build_llama_rx.py)")
    ap.add_argument("--rx-parts", default="sm,rms,silu", help="which prescription parts to apply")
    ap.add_argument("--noise-bts", type=float, default=0.0,
                    help="Gaussian noise at BOOT#1, BOOT#3 and the boundary boot, std = this x the RMS of the real-token values")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--cuda", action="store_true", help="run on the GPU (float64)")
    ap.add_argument("--dc-shrink", action="store_true", help="bootstrap DC shrink -K*m^3/4 per channel at the three boots")
    ap.add_argument("--dump-layer", type=int, default=-1, help="save this layer's block tensors (float32 [256,128,4096])")
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--save-layers", default="", help="with --save-hidden: only these layer inputs (comma list)")
    ap.add_argument("--dc-all-half", action="store_true", help="old model: m/2 operand at every site")
    ap.add_argument("--dc-table", default="", help="write the per-layer channel means at the three boot inputs (.npz)")
    ap.add_argument("--head", default="", help="with --embed: label-head dir (W_head.npy) of the task, e.g. <batch dir>/head")
    ap.add_argument("--save-last", default="", help="save the final last-token hidden states [B,4096] float64 (.npy)")
    ap.add_argument("--data", default="", help="batch dir (dump_glue.py) instead of reference/data/llama_sst2")
    ap.add_argument("--b2", action="store_true",
                    help="B=2 schedule: no boundary boot; RMSNorm1 front-boots its statistic from layer 1 on")
    ap.add_argument("--fb-from", type=int, default=1,
                    help="first layer whose RMSNorm1 front-boots (0: the embedding enters at L3 like every later layer)")
    ap.add_argument("--coef-shrink", action="store_true",
                    help="full coefficient model: every coefficient c of the paired message loses K*c^3 (includes the DC term)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    DEV = "cuda" if args.cuda else "cpu"
    torch.set_default_device(DEV)
    KDC = (2 * math.pi / 32) ** 2 / 6
    dt = torch.float64
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV, dt)

    DD = args.data or f"{D}/llama_sst2"     # any batch dir from dump_glue.py (K label rows, n_valid in meta.json)
    x = T(np.load(args.embed or f"{DD}/embed.npy"))         # [B, SEQ, H]
    seq_len = np.load(args.seqlen or f"{DD}/seq_len_f64.npy").astype(int)
    labels = np.load(args.labels or f"{DD}/labels_f64.npy").astype(int)
    has_ref = not args.embed
    calib = {}
    sink_ref = T(np.load(f"{DD}/sink_ref.npy" if os.path.exists(f"{DD}/sink_ref.npy") else f"{D}/llama_sst2/sink_ref.npy"))
    hid_last = np.load(f"{DD}/hidden_lasttok.npy", mmap_mode="r") if has_ref else np.load(f"{D}/llama_sst2/hidden_lasttok.npy", mmap_mode="r")
    W_head = T(np.load(f"{args.head}/W_head.npy" if args.head else
                       f"{DD}/head/W_head.npy" if os.path.exists(f"{DD}/head/W_head.npy") else f"{D}/llama_sst2/head/W_head.npy"))
    g_final = T(np.load(f"{D}/llama_sst2/head/final_norm_gamma.npy"))
    n_valid = len(labels)
    if os.path.exists(f"{DD}/meta.json") and has_ref:
        n_valid = int(json.load(open(f"{DD}/meta.json")).get("n_valid", len(labels)))
    exp_c = np.load(f"{D}/llama/cascade/causal_softmax_exp_c.npy")
    C_all = np.load(f"{D}/llama/cascade/causal_softmax_C.npy").copy()
    s0_all = np.load(f"{D}/llama/cascade/sink_s0.npy")
    for l in range(args.c_floor_from, NL):
        C_all[l] = max(C_all[l], 2.0 ** args.c_floor_log2)
    cosT = T(np.load(f"{D}/llama/layer0/weights/rope_cos.npy")).T      # [SEQ, 64]
    sinT = T(np.load(f"{D}/llama/layer0/weights/rope_sin.npy")).T
    silu_c = [float(v) for v in np.load(f"{D}/llama/layer0/weights/silu_coeffs.npy")]

    rx = {}
    parts = set(args.rx_parts.split(",")) if args.rx else set()
    if args.rx:
        for k in ["sm_ref", "sm_dom", "sm_cheb", "sm_kappa", "rms_coef", "silu_cls", "silu_coef",
                  "silu_W", "silu_deg", "silu_cheb"]:
            if pathlib.Path(f"{args.rx}/{k}.npy").exists():
                rx[k] = np.load(f"{args.rx}/{k}.npy")
        rx.update(json.load(open(f"{args.rx}/meta.json")))
        print(f"[mirror] prescription {args.rx}: parts {sorted(parts)}", flush=True)
    gen = torch.Generator(device=DEV).manual_seed(args.noise_seed)
    heinv_k = heinv_schedule(int(rx["heinv_eps_log2"])) if "sm" in parts and "heinv_eps_log2" in rx else HEINV_K
    upd_scale = 1.0 if heinv_k is not HEINV_K else UPDATE_SCALE
    gs_up = int(rx.get("gs_update_iters", 5)) if "sm" in parts else 5
    gs_rn = int(rx.get("gs_renorm_iters", 6)) if "sm" in parts else 6
    if args.rx:
        print(f"[mirror] he_inv schedule: {len(heinv_k)} steps, Goldschmidt {gs_up}/{gs_rn}", flush=True)

    # CKKS slots <-> coefficients (N = 2^16, n = 2^15 slots, slot j at the root zeta^(5^j)). Column packing puts
    # token s of batch row b in slot s*256 + b. A paired boot carries channels 2p and 2p+1 as real and imaginary
    # part of one message, after the x0.5 of boot_tensor; the x2 of the unpack restores it.
    N2 = 2 * 2 ** 16; NN = 2 ** 16; NS = 2 ** 15
    SLOT_E = torch.as_tensor([pow(5, j, N2) for j in range(NS)], dtype=torch.long, device=DEV)

    def coef_shrink(v):
        Z = v.permute(2, 1, 0).reshape(H, NS) * 0.5
        out = torch.empty_like(Z)
        stat = 0.0
        for p0 in range(0, H // 2, 256):
            p1 = min(H // 2, p0 + 256)
            zc = torch.complex(Z[2 * p0:2 * p1:2], Z[2 * p0 + 1:2 * p1:2])
            A = torch.zeros(p1 - p0, N2, dtype=torch.complex128, device=DEV)
            A[:, SLOT_E] = zc; A[:, N2 - SLOT_E] = zc.conj()
            m = torch.fft.fft(A, dim=-1)[:, :NN].real / NN
            stat = max(stat, float(m.abs().max()))
            Bk = torch.zeros(p1 - p0, N2, dtype=torch.complex128, device=DEV)
            Bk[:, :NN] = -KDC * m ** 3
            dz = torch.fft.ifft(Bk, dim=-1)[:, SLOT_E] * N2
            out[2 * p0:2 * p1:2] = dz.real; out[2 * p0 + 1:2 * p1:2] = dz.imag
            del A, Bk, m, dz, zc
        return v + (2 * out).reshape(H, SEQ, B).permute(2, 1, 0), stat

    dc_tab = {"boot1": np.zeros((NL, H)), "boot3": np.zeros((NL, H)), "boundary": np.zeros((NL, H))}

    def bts_noise(v, site=None, diag=None):
        if site is not None and diag is not None:
            m = v.mean(dim=(0, 1))
            dc_tab[site][diag["layer"]] = m.cpu().numpy()
            diag.setdefault("dc", {})[site] = {"max_abs_mean": float(m.abs().max()),
                                              "max_shrink": float((KDC * m.abs() ** 3 / 4).max()),
                                              "rms_real": float(v[real].pow(2).mean().sqrt())}
            if args.coef_shrink:
                v, cmax = coef_shrink(v)
                diag["dc"][site]["max_abs_coef"] = cmax
            elif args.dc_shrink:
                # BOOT#1 takes normed_x at L>=2: boot_tensor halves it before the paired boot, the
                # operand mean is m/2 and the shift K*(m/2)^3*2 = K*m^3/4. BOOT#3 and the boundary
                # boot take an L1 input: the x0.5 comes after the boot, the operand mean is m and the
                # shift is K*m^3 (10/14 block dumps: BOOT#3 shift 2.65 against 0.74 predicted with /4).
                v = v - KDC * m ** 3 * (0.25 if site == "boot1" or args.dc_all_half else 1.0)
        if args.noise_bts <= 0:
            return v
        sd = args.noise_bts * float(v[real].pow(2).mean().sqrt())
        return v + sd * torch.randn(v.shape, generator=gen, dtype=v.dtype)

    def front_boot(t, cf, diag):
        hi = float(cf[2]) + float(cf[3]); fbD = 1.0           # not D: that is the data root
        while hi / fbD > 4.0:
            fbD *= 2.0
        mb = float((t / fbD).mean())
        diag["front_boot"] = {"D": fbD, "mean_in": mb, "shift_S_m": KDC * mb ** 3 * fbD,
                              "rel_shift_median_t": KDC * mb ** 3 * fbD / float(t[real].median())}
        if args.dc_shrink:
            t = t - KDC * mb ** 3 * fbD
        if args.noise_bts > 0:
            sd = args.noise_bts * float(t[real].pow(2).mean().sqrt())
            t = t + sd * torch.randn(t.shape, generator=gen, dtype=t.dtype)
        return t

    real = torch.zeros(B, SEQ, dtype=torch.bool)
    for b in range(B):
        real[b, : seq_len[b]] = True
    qpos = torch.arange(SEQ, dtype=dt)
    causal = torch.tril(torch.ones(SEQ, SEQ, dtype=torch.bool))     # [query, key]
    rows = torch.arange(B)

    report = {"config": vars(args), "layers": []}
    for l in range(args.layers):
        t0 = time.time()
        if args.save_hidden and (not args.save_layers or l in {int(v) for v in args.save_layers.split(",")}):
            np.save(f"{args.save_hidden}/layer{l}_in.npy", x.cpu().numpy())
        Lp = f"{D}/llama/layer{l}"
        W = {k: T(np.load(f"{Lp}/folded/{k}.npy")) for k in
             ["W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"]}
        cf = np.load(f"{Lp}/weights/rmsnorm_invsqrt_cheb_coeffs.npy")
        gs = 1
        if "rms" in parts:
            cf = rx["rms_coef"][l]; gs = int(rx["rms_gs"])
        diag = {"layer": l}

        fb = (lambda t: front_boot(t, cf, diag)) if (args.b2 and l >= args.fb_from) else None
        n1 = rmsnorm(x, l, cf, float(s0_all[l]), real, diag, "rms1", args.exact_rms, gs, fb)
        dump = (l == args.dump_layer and args.dump_dir)
        save = (lambda name, t: np.save(f"{args.dump_dir}/{name}.npy", t.float().cpu().numpy())) if dump else (lambda name, t: None)
        save("n1", n1)
        n1 = bts_noise(n1, "boot1", diag)                               # BOOT#1
        Q = rope((n1 @ W["W_q"]).view(B, SEQ, NH, HD), cosT, sinT)
        K = rope((n1 @ W["W_k"]).view(B, SEQ, NKV, HD), cosT, sinT)
        V = (n1 @ W["W_v"]).view(B, SEQ, NKV, HD)
        del n1

        ctx = torch.empty(B, SEQ, NH, HD, dtype=dt)
        sm = {"t_min_real": 1e9, "t_max_real": -1e9, "t_min_any": 1e9, "n_below_root": 0,
              "n_below_root_realq": 0, "n_out_window": 0, "sigma": [1e9, -1e9],
              "n_sigma_over_1.0078": 0, "n_sigma_over_0.093": 0, "n_sigma_over_0.5": 0, "gs5_x": [1e9, -1e9],
              "gs6_rs": [1e9, -1e9], "rowsum_err_max": 0.0}
        realq = real.unsqueeze(-1).expand(B, SEQ, SEQ)
        realk = real.unsqueeze(1).expand(B, SEQ, SEQ)
        for h in range(NH):
            g = h // 4
            t = torch.einsum("bqd,bkd->bqk", Q[:, :, h], K[:, :, g]) / 32.0
            valid = causal.unsqueeze(0).expand(B, SEQ, SEQ)
            vr = valid & realq & realk
            tv = t[valid]
            sm["t_min_any"] = min(sm["t_min_any"], float(tv.min()))
            sm["t_min_real"] = min(sm["t_min_real"], float(t[vr].min()))
            sm["t_max_real"] = max(sm["t_max_real"], float(t[vr].max()))
            sm["n_below_root"] += int((tv < EXP_ROOT).sum())
            sm["n_below_root_realq"] += int((t[valid & realq] < EXP_ROOT).sum())
            sm["n_out_window"] += int((tv.abs() > 0.5).sum())
            if args.stats:
                Pd = horner(EXP_C, t)
                eu = torch.where(valid, Pd * Pd, torch.zeros_like(Pd))
                me = eu.sum(-1) / (qpos + 1.0)[None, :]               # mean_exp per row [B, SEQ]
                calib.setdefault(f"mean_exp_L{l}", torch.zeros(NH, B, SEQ, dtype=torch.float32))[h] = me.float()
                tvq = torch.where(valid, t, torch.full_like(t, float("nan")))
                calib.setdefault(f"score_min_L{l}", torch.zeros(NH, B, SEQ, dtype=torch.float32))[h] = torch.nan_to_num(tvq, nan=1e9).amin(-1).float()
                calib.setdefault(f"score_max_L{l}", torch.zeros(NH, B, SEQ, dtype=torch.float32))[h] = torch.nan_to_num(tvq, nan=-1e9).amax(-1).float()
            if "sm" in parts:
                # shifted scores: d = t - t_ref (BOS key, or the query's own key)
                tref = t[:, :, 0] if rx["sm_ref"][l, h] == 0 else torch.diagonal(t, dim1=1, dim2=2)
                d = t - tref.unsqueeze(-1)
                lo, hi = (float(v) for v in rx["sm_dom"][l, h])
                dv = d[valid]
                sm.setdefault("rx_out_lo", 0); sm.setdefault("rx_out_hi", 0)
                sm.setdefault("rx_d", [1e9, -1e9])
                sm["rx_out_lo"] += int((dv < lo).sum()); sm["rx_out_hi"] += int((dv > hi).sum())
                sm["rx_d"] = [min(sm["rx_d"][0], float(dv.min())), max(sm["rx_d"][1], float(dv.max()))]
                if args.exact_exp:
                    P = torch.exp(8.0 * d)
                else:
                    u = (d - (lo + hi) / 2) / ((hi - lo) / 2)
                    P = chebval_t(u, rx["sm_cheb"][l, h])
                E = float(rx["sm_kappa"][l, h]) * P * P
                floor = float(rx["sigma_floor"])
                del d
            else:
                P = EXP_C[0] * torch.exp(8.0 * t) if args.exact_exp else horner(EXP_C, t)
                E = exp_c[l, h] * C_all[l] / (qpos + 1.0)[None, :, None] * P * P
                floor = SIGMA_FLOOR
            E = torch.where(valid, E, torch.zeros_like(E))
            sigma = E.sum(-1) + floor                               # [B, SEQ]
            a = torch.ones_like(sigma); bb = sigma.clone()
            for k in heinv_k:
                f = k * (2.0 - k * bb)
                a = a * f; bb = bb * f
            if args.exact_inv:
                a = 1.0 / sigma
            s = upd_scale * E * a.unsqueeze(-1)
            partial = s * s
            xs = partial.sum(-1) + UPDATE_FLOOR
            out = partial * ((1.0 / xs) if args.exact_inv else goldschmidt(xs, gs_up)).unsqueeze(-1)
            rs = out.sum(-1)
            prob = out * ((1.0 / rs) if args.exact_inv else goldschmidt(rs, gs_rn)).unsqueeze(-1)
            sm["sigma"] = [min(sm["sigma"][0], float(sigma[real].min())), max(sm["sigma"][1], float(sigma[real].max()))]
            sm["n_sigma_over_1.0078"] += int((sigma[real] > 1.0078).sum())
            sm["n_sigma_over_0.093"] += int((sigma[real] > 0.093).sum())
            sm["n_sigma_over_0.5"] += int((sigma > 0.5).sum())
            sm["gs5_x"] = [min(sm["gs5_x"][0], float(xs[real].min())), max(sm["gs5_x"][1], float(xs[real].max()))]
            sm["gs6_rs"] = [min(sm["gs6_rs"][0], float(rs[real].min())), max(sm["gs6_rs"][1], float(rs[real].max()))]
            sm["rowsum_err_max"] = max(sm["rowsum_err_max"], float((prob.sum(-1)[real] - 1.0).abs().max()))
            ctx[:, :, h] = torch.einsum("bqk,bkd->bqd", prob, V[:, :, g])
            del t, P, E, partial, out, prob
        diag["softmax"] = sm
        del Q, K, V
        attn_o = ctx.reshape(B, SEQ, H) @ W["W_o"]
        save("attn", attn_o)
        post = x + attn_o
        del attn_o
        save("post", post)
        del ctx
        post = bts_noise(post, "boot3", diag)                           # BOOT#3
        n2 = rmsnorm(post, l, cf, float(s0_all[l]), real, diag, "rms2", args.exact_rms, gs)
        save("n2", n2)

        ffn = torch.zeros_like(post)
        fs = {"s_real": [1e9, -1e9], "s_pad": [1e9, -1e9], "n_out_real": 0, "n_out_pad": 0}
        n2f = n2.reshape(-1, H)
        bulk = real.clone(); bulk[:, 0] = False          # real tokens without the sink row
        realf = bulk.reshape(-1); padf = (~real).reshape(-1)
        for c0 in range(0, 14336, 2048):
            c1 = c0 + 2048
            s = (n2f @ W["W_gate"][:, c0:c1]) / 8.0
            sr, sp = s[realf], s[padf]
            fs["s_real"] = [min(fs["s_real"][0], float(sr.min())), max(fs["s_real"][1], float(sr.max()))]
            if sp.numel():
                fs["s_pad"] = [min(fs["s_pad"][0], float(sp.min())), max(fs["s_pad"][1], float(sp.max()))]
            fs["n_out_real"] += int((sr.abs() > 1).sum()); fs["n_out_pad"] += int((sp.abs() > 1).sum())
            if args.stats:
                sa = s.abs()
                calib.setdefault(f"silu_chmax_real_L{l}", torch.zeros(14336, dtype=torch.float32))[c0:c1] = sa[realf].amax(0).float()
                if padf.any():
                    calib.setdefault(f"silu_chmax_pad_L{l}", torch.zeros(14336, dtype=torch.float32))[c0:c1] = sa[padf].amax(0).float()
                tm = calib.setdefault(f"silu_tokmax_L{l}", torch.zeros(B * SEQ, dtype=torch.float32))
                torch.maximum(tm, sa.amax(1).float(), out=tm)
            if args.exact_silu:
                act = (8.0 * s) * torch.sigmoid(8.0 * s)
            elif "silu" in parts and "silu_W" in rx and rx["silu_W"].ndim == 1:
                Wl = float(rx["silu_W"][l]); dl = int(rx["silu_deg"][l])
                uk = s / Wl
                fs.setdefault("rx_out_real", 0); fs.setdefault("rx_out_pad", 0)
                fs["rx_out_real"] += int((uk[realf].abs() > 1).sum())
                fs["rx_out_pad"] += int((uk[padf].abs() > 1).sum())
                fs["rx_umax_real"] = max(fs.get("rx_umax_real", 0.0), float(uk[realf].abs().max()))
                act = chebval_t(uk, rx["silu_cheb"][l, : dl + 1])
            elif "silu" in parts:
                act = torch.empty_like(s)
                cls_c = torch.from_numpy(rx["silu_cls"][l, c0:c1]).to(DEV)
                for k, Wk in enumerate(rx["silu_classes"]):
                    cols = (cls_c == k).nonzero().squeeze(-1)
                    if cols.numel() == 0:
                        continue
                    uk = s[:, cols] / Wk
                    fs.setdefault("rx_out_real", 0); fs.setdefault("rx_out_pad", 0)
                    fs["rx_out_real"] += int((uk[realf].abs() > 1).sum())
                    fs["rx_out_pad"] += int((uk[padf].abs() > 1).sum())
                    act[:, cols] = horner([float(v) for v in rx["silu_coef"][k]], uk)
            else:
                act = horner(silu_c, s)
            hcol = act * (n2f @ W["W_up"][:, c0:c1])
            ffn += (hcol @ W["W_down"][c0:c1, :]).view(B, SEQ, H)
            del s, hcol
        diag["silu"] = fs
        if args.stats:
            calib[f"rms1_t_L{l}"] = diag["_t_rms1"].float(); calib[f"rms2_t_L{l}"] = diag["_t_rms2"].float()
        diag.pop("_t_rms1", None); diag.pop("_t_rms2", None)
        del n2, n2f
        save("ffn", ffn)
        y = post + ffn
        save("out", y)
        del post, ffn

        last = y[rows, torch.as_tensor(seq_len - 1, device=DEV)]                  # [B, H]
        if has_ref:
            ref = torch.from_numpy(np.ascontiguousarray(hid_last[:, l + 1])).to(DEV)
            cos = float((last * ref).sum() / (last.norm() * ref.norm()))
        else:
            cos = float("nan")
        diag["lasttok_cos"] = cos
        diag["absmax_real"] = float(y[bulk].abs().max())
        diag["absmax_sink"] = float(y[:, 0].abs().max())
        diag["absmax_pad"] = float(y[~real].abs().max()) if (~real).any() else 0.0
        diag["finite"] = bool(torch.isfinite(y).all())
        diag["sec"] = round(time.time() - t0, 1)
        report["layers"].append(diag)
        print(f"[mirror] L{l:2d} cos {cos:.6f}  absmax real {diag['absmax_real']:.3g} pad {diag['absmax_pad']:.3g}  "
              f"rms1 over {diag['rms1']['over_real']}/{diag['rms1']['over_pad']} rms2 over {diag['rms2']['over_real']}/{diag['rms2']['over_pad']}  "
              f"t_min real {sm['t_min_real']:.3f} any {sm['t_min_any']:.3f} below_root {sm['n_below_root']} (realq {sm['n_below_root_realq']})  "
              f"sigma {sm['sigma'][0]:.3g}..{sm['sigma'][1]:.3g} >1.0078 {sm['n_sigma_over_1.0078']}  "
              f"silu s real {fs['s_real'][0]:.2f}..{fs['s_real'][1]:.2f} out {fs['n_out_real']}/{fs['n_out_pad']}  {diag['sec']}s",
              flush=True)
        if parts:
            print(f"[mirror]      rx: d {sm.get('rx_d', ['-', '-'])}  out of domain lo/hi {sm.get('rx_out_lo', '-')}/{sm.get('rx_out_hi', '-')}  "
                  f"sigma>0.5 (all rows) {sm['n_sigma_over_0.5']}  rowsum err {sm['rowsum_err_max']:.2e}  gs5_x {sm['gs5_x'][0]:.2e}..{sm['gs5_x'][1]:.2e}  "
                  f"rs {sm['gs6_rs'][0]:.3f}..{sm['gs6_rs'][1]:.3f}  silu |u|>1 real/pad {fs.get('rx_out_real', '-')}/{fs.get('rx_out_pad', '-')} (max |u| real {fs.get('rx_umax_real', 0):.2f})  "
                  f"rms y max {diag['rms1']['ymax_real']:.2f}/{diag['rms2']['ymax_real']:.2f}", flush=True)
        if not diag["finite"] or (has_ref and cos < 0.5):
            print(f"[mirror] stop at layer {l}: finite={diag['finite']} cos={cos:.4f}")
            x = y
            break
        if l < NL - 1:
            y[:, 0, :] = sink_ref[l + 1]
            if not args.b2:
                y = bts_noise(y, "boundary", diag)                      # BOUNDARY boot (B=3)
        x = y
        del W

    if args.dc_table:
        np.savez(args.dc_table, **dc_tab)
        print(f"[mirror] DC table -> {args.dc_table} (boot1/boot3 [L,4096] = input of layer L's boots; "
              f"boundary [L] = the boundary boot after layer L, i.e. layer L+1's input)", flush=True)
    if len(report["layers"]) == NL and report["layers"][-1]["finite"]:
        last = x[rows, torch.as_tensor(seq_len - 1, device=DEV)]
        xn = last / torch.sqrt((last * last).mean(-1, keepdim=True) + 1e-5) * g_final
        pred = (xn @ W_head).argmax(-1).cpu().numpy()
        if args.save_last:
            np.save(args.save_last, last.cpu().numpy())
        report["accuracy"] = float((pred[:n_valid] == labels[:n_valid]).mean())
        report["pred"] = pred.tolist(); report["n_valid"] = n_valid
        print(f"[mirror] accuracy {report['accuracy']*100:.2f}% ({int((pred[:n_valid] == labels[:n_valid]).sum())}/{n_valid})")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    if args.stats:
        calib["real"] = real; calib["seq_len"] = torch.as_tensor(seq_len)
        np.savez_compressed(args.stats, **{k: v.numpy() for k, v in calib.items()})
        print(f"[mirror] wrote calibration arrays to {args.stats}")


if __name__ == "__main__":
    main()

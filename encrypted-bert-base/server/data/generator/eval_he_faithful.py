"""FAITHFUL HE-mirror full 12-layer cascade — folded weights + EXACT deployed
HE nonlinear approximations, evaluated across all 4 GLUE databases.

Unlike obelisk/eval_4task.py (which uses the OBELISK *design* approximations:
deg-31∘27 GELU, Chebyshev-init invsqrt LN), THIS driver mirrors what the
DEPLOYED HE blocks actually compute, with their exact degrees/params:

  • GELU  = THOR composite p1(deg-15) ∘ p2(deg-28), x·(p2(p1(x/64))+0.5),
            coeffs loaded from thor_gelu_p1/p2_coeffs.npy (the SAME arrays the
            HE block hardcodes). Fit window Inter∈[−64,150]; diverges outside.
            (gelu block: server/1_blocks/gelu)
  • softmax = per-layer variant (sm1 scale=32/mid=−2.7612 for layers≠2;
            sm2 scale=64/mid=0 for layer 2), exp = P_EXP(shifted)² (deg-15),
            1/Σ via he_inv (modeled as the OBELISK sim's ~1% NR-truncation
            noise, the project's own faithful sim — eval_obelisk_softmax.py),
            update_inv_D (sm←sm²/Σsm²) ×1 (sm1) / ×2 (sm2), layer-0 row-renorm
            on ALL heads (deployed head_needs_row_renorm → layer_id==0).
            (softmax blocks: server/1_blocks/softmax/{softmax_l13,softmax2_l13})
  • LayerNorm = u=x−mean, ct=var, r=invsqrt via AFFINE init (a·var+b) + Newton
            (r←1.5r−0.5·var·r³), NO Goldschmidt, NO var clamp. Exact deployed
            constants:  LN1 a=−8.7455880e−2 b=8.9815330e−1, 7 Newton (3+4 across
            a BTS); LN2 a=−7.92773395e−2 b=9.54062532e−1, 4 Newton. The affine
            init is fit to layer-0 var∈[0.96,6.79]; a<0 ⇒ r₀<0 once var exceeds
            ~10 (LN1) / ~12 (LN2) ⇒ Newton DIVERGES. This is the known
            "12-layer blocker is LayerNorm" regime — the verification will show
            whether real cascade variances stay inside the basin.
            (LN blocks: bert_ln_l16 / bert_ln2_l2)

FOLDING (all applied — folded_12L bundle from dump_folded_12L.py):
  Weights loaded from server/data/<task>/folded_12L/. LN affine γ,β are
  folded into downstream linears (LN1→W_inter, LN2_{i−1}→layer_i QKV,
  LN2_11→pooler) and qk/gelu scales are baked in. The LN blocks therefore run
  fuse_affine=false (emit normalized n on the matmul path) but still produce the
  affine a=γ⊙n+β for the residual add — this driver carries BOTH (dual path):
    X_n  → folded QKV / folded W_inter (normalized input)
    X_a  → residual adds (affine input)
  Because qk is folded in, QKᵀ arrives already ÷(√HD·denom): softmax SKIPS its
  own prescale (shifted = score − mid/scale). Because W_inter is folded ×1/64,
  the FFN1 output IS Inter/64 = s: GELU takes s directly.

FIDELITY CAVEAT: he_inv is the ONE part not bit-reproduced — the deployed
Goldschmidt-with-inline-BTS doesn't translate cleanly to plaintext, so (as in
the project's own eval_obelisk_softmax.py) it is modeled as 1/Σ·(1+𝒩·relerr),
relerr=0.01 ≈ he_inv's alpha. Seeded for reproducibility. Everything else
(GELU, LN, exp poly, fold) is the exact deployed computation.

Run:
  python3 server/data/generator/eval_he_faithful.py            # 4 tasks, full n
  python3 server/data/generator/eval_he_faithful.py --n 200 --tasks sst2
"""
import argparse
import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))            # _common
sys.path.insert(0, str(HERE))                   # eval_obelisk_softmax
from _common import DT, DEV, LN_EPS, MAXLEN, TASKS
# Reuse the EXACT softmax constants + he_inv noise model from the project's sim.
from eval_obelisk_softmax import (
    P_EXP1_T, P_EXP2_T, SM1_MID, SM2_MID, _polyval_lowtohigh, he_inv_sim,
)

DATA_ROOT = pathlib.Path(__file__).resolve().parents[1]
HIDDEN, HEAD_DIM, N_HEADS, N_LAYERS = 768, 64, 12, 12

# ── GELU (deg-15 ∘ deg-28), coeffs = the deployed HE block's arrays ──────────
_P1 = torch.as_tensor(
    np.load(DATA_ROOT / "bert_base/layer0/weights/thor_gelu_p1_coeffs.npy"),
    dtype=DT, device=DEV)                                    # (16,) low→high
_P2 = torch.as_tensor(
    np.load(DATA_ROOT / "bert_base/layer0/weights/thor_gelu_p2_coeffs.npy"),
    dtype=DT, device=DEV)                                    # (32,) low→high, 0.5 baked in


def _horner_lowhigh(coeffs, x):
    acc = torch.full_like(x, float(coeffs[-1]))
    for i in range(len(coeffs) - 2, -1, -1):
        acc = acc * x + coeffs[i]
    return acc


def gelu_he(s_folded):
    """Input s_folded = (a1·W_inter + b_inter)/64 = Inter/64 (W_inter pre-folded
    ×1/64). Mirror of the HE block: Inter = s·64; GELU = Inter·(p2(p1(s))+0.5)."""
    inter = s_folded * 64.0
    comp = _horner_lowhigh(_P2, _horner_lowhigh(_P1, s_folded))
    return inter * (comp + 0.5)


# ── Softmax (folded-aware, exact deployed variant) ──────────────────────────
def softmax_he(scores_folded, layer_id, key_mask, relerr=0.01):
    """scores_folded = QKᵀ ÷(√HD·denom) already (qk folded in W_Q/W_K), so we
    only subtract mid/scale. exp = P_EXP(shifted)²; 1/Σ via he_inv noise model;
    update_inv_D ×n; layer-0 → renorm ALL heads (deployed behavior)."""
    if layer_id == 2:
        mid, scale, PEXP, n_updates = SM2_MID, 64.0, P_EXP2_T, (1 if SM2_ONE_PASS else 2)
    else:
        mid, scale, PEXP, n_updates = SM1_MID, 32.0, P_EXP1_T, 1
    if SOFTMAX_PLAIN:
        n_updates = 0          # skip update_inv_D (HE inverse collapses for small Σsm²)
    shifted = scores_folded - (mid / scale)
    exp_u = _polyval_lowtohigh(PEXP, shifted) ** 2

    mask_bool = None
    if key_mask is not None:
        mask_bool = (key_mask != 0)
        exp_u = torch.where(mask_bool, exp_u, torch.zeros_like(exp_u))

    sigma = exp_u.sum(dim=-1, keepdim=True)
    sm = exp_u * he_inv_sim(sigma, relerr=relerr)
    for _ in range(n_updates):
        sm2 = sm * sm
        s2 = sm2.sum(dim=-1, keepdim=True)
        # Model the HE update_inv_D conditioning CEILING: its goldschmidt inverse
        # can't exceed ~1/floor (post-BTS noise floor on the refinement sum), so
        # for spread rows (s2 < floor) the inverse is too small → the row
        # UNDER-normalizes to ~s2/floor (no blowup — the floor bounds it), exactly
        # the measured real-row cos≈0.89 / |Σ−1|≈0.5. Peaked rows (s2 > floor) are
        # unaffected. This is the HE behavior the exact-inverse model couldn't show.
        s2_eff = s2.clamp(min=SOFTMAX_UPDATE_FLOOR) if SOFTMAX_UPDATE_FLOOR > 0.0 else s2
        sm = sm2 * he_inv_sim(s2_eff, relerr=relerr)

    # Deployed: head_needs_row_renorm(layer_id)==(layer_id==0) → ALL layer-0 heads.
    if layer_id == 0:
        row_sum = sm.sum(dim=-1, keepdim=True)
        sm = sm * he_inv_sim(row_sum, relerr=relerr)

    # Model the robust-renorm residual: most rows normalize (small per-row sum
    # noise); the CLS query row (sq=0) is the worry (a tiny fraction overshoot at
    # the goldschmidt basin edge). CLS_OVERSHOOT perturbs the CLS row sum by a
    # random factor in [1−m, 1+m] for a swept fraction of (sample,head) — to test
    # whether the ~0.02% basin-edge outliers (incl some CLS) hurt task accuracy.
    if SOFTMAX_RENORM_NOISE > 0.0:
        sm = sm * (1.0 + torch.randn_like(sm[..., :1]) * SOFTMAX_RENORM_NOISE)
    if SOFTMAX_CLS_OVERSHOOT > 0.0 and sm.dim() == 4:
        B_, NH_, Sq_, Sk_ = sm.shape
        m = SOFTMAX_CLS_OVERSHOOT
        hit = (torch.rand(B_, NH_, 1, 1, device=sm.device) < SOFTMAX_CLS_FRAC).double()
        fac = 1.0 + (torch.rand(B_, NH_, 1, 1, device=sm.device) * 2 - 1) * m * hit
        sm[:, :, 0:1, :] = sm[:, :, 0:1, :] * fac

    if mask_bool is not None:
        sm = torch.where(mask_bool, sm, torch.zeros_like(sm))
    return sm


# ── LayerNorm invsqrt — two modes (A/B) ─────────────────────────────────────
#   NARROW (deployed HE blocks bert_ln_l16 / bert_ln2_l2): affine init r₀=a·var+b
#     fit to layer-0 var∈[0.96,6.79] + Newton only. Basin ~var≲12 (a<0).
#   WIDE (OBELISK design, eval_4task.py): Chebyshev-6 init on [0.5,2600] +
#     4 Newton + 2 Goldschmidt. Wide convergence basin for deep-layer var.
LN_MODE = "narrow"                 # set by --ln; "narrow" | "wide" | "hybrid"
LN1_A, LN1_B, LN1_NEWTON = -8.7455880e-02, 8.9815330e-01, 7
LN2_A, LN2_B, LN2_NEWTON = -7.92773395e-02, 9.54062532e-01, 4

# Per-layer LN version assignment (hybrid mode). LN1 var is always tiny (<2.2 all
# layers) → LN1 always uses the cheap narrow (deg-1 affine) version. Only LN2 has
# wide per-token var spread (L9 up to ~1357), so LN2 uses the wide (Cheb) version
# on the layers whose var ratio exceeds the deg-1 basin (~30-40x). Easy LN2 layers
# (narrow): {0,1,11}. Hard LN2 layers (wide): the rest. NOTE L7 is HARD: its var
# stays <10 on sst2/qnli but reaches ~16 (>basin 12) on mrpc/rte → narrow diverges
# on ~3.8% of tokens there (cost MRPC −6.62pp). Assignment must be the UNION of
# hard layers across ALL tasks, not per-task.
HARD_LN2_LAYERS = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11}   # wide LN2 on layers 2-11 (narrow only on 0 and 1, where every training-split token stays inside the narrow basin)


def _ln1_wide(layer_id):
    return LN_MODE == "wide"


def _ln2_wide(layer_id):
    if LN_MODE == "wide":
        return True
    if LN_MODE == "narrow":
        return False
    return layer_id in HARD_LN2_LAYERS   # hybrid

LN_WIDE_NEWT, LN_WIDE_GOLD = 4, 2
# Monomial low-to-high coeffs committed by gen_invsqrt_coeffs.py (deg-6, padded to 8).
# Same source of truth as the HE Paterson-Stockmeyer evaluator.
_WIDE_MONO = torch.as_tensor(
    np.load(DATA_ROOT / "bert_base/layer0/weights/invsqrt_cheb_coeffs.npy"),
    dtype=DT, device=DEV)                                # (8,) low→high, coeff[7]=0


def _invsqrt_narrow(var, a, b, n_newton):
    """Deployed: affine init r₀=a·var+b then n Newton r←1.5r−0.5·var·r³."""
    r = a * var + b
    for _ in range(n_newton):
        r = 1.5 * r - 0.5 * var * (r ** 3)
    return r


def _invsqrt_wide(var):
    """OBELISK design: monomial-Horner init (deg-6 from .npy) + 4 Newton + 2 Goldschmidt."""
    # Horner evaluation of degree-6 monomial polynomial (low-to-high, coeffs[:7]).
    coeffs = _WIDE_MONO[:7]
    r = torch.full_like(var, float(coeffs[-1]))
    for i in range(len(coeffs) - 2, -1, -1):
        r = r * var + coeffs[i]
    for _ in range(LN_WIDE_NEWT):
        r = 1.5 * r - 0.5 * var * (r ** 3)
    yv = r
    xv = var * yv
    h = yv * 0.5
    for _ in range(LN_WIDE_GOLD):
        rr = 0.5 - xv * h
        xv = xv + xv * rr
        h = h + h * rr
    return 2.0 * h


# Models the HE LayerNorm BTS-precision error as per-element RELATIVE noise on the
# block output: out *= (1 + 𝒩·relerr). Calibrated from the measured wide-LN2 HE
# gate (mean|e|=0.0016, max|e|=0.6 on the L9 fixture → relerr≈0.005). Set via
# --ln-bts-relerr to test cascade tolerance to the LN BTS floor.
LN_BTS_RELERR = 0.0
SOFTMAX_PLAIN = False   # if True, skip softmax update_inv_D (the HE-unstable sharpening)
MASK_ON = True          # if False, attention does NOT mask padding (mirrors current HE)
SOFTMAX_UPDATE_FLOOR = 0.0   # ceiling on update_inv_D inverse: clamp summation at this floor (HE conditioning model; spread rows under-normalize, no blowup)
SOFTMAX_RENORM_NOISE = 0.0   # small per-row sum noise (robust-renorm typical residual, ~0.02)
SOFTMAX_CLS_OVERSHOOT = 0.0  # CLS-row sum perturbation magnitude m (factor in [1-m,1+m])
SOFTMAX_CLS_FRAC = 1.0       # fraction of (sample,head) CLS rows perturbed
SM2_ONE_PASS = False         # force layer-2 sm2 to 1 update_inv_D pass (softer; reclaims a level)


def ln_he(x, gamma, beta, a, b, n_newton, eps=LN_EPS, wide=False):
    """Returns (n, aff): n = normalized (x−mean)/√var (folded matmul path),
    aff = γ⊙n+β (residual path). Mirrors fuse_affine=false dual output.
    `wide` selects the wide (Cheb) invsqrt; else the narrow (deg-1 affine) one."""
    mean = x.mean(dim=-1, keepdim=True)
    u = x - mean
    var = (u ** 2).mean(dim=-1, keepdim=True) + eps
    r = _invsqrt_wide(var) if wide else _invsqrt_narrow(var, a, b, n_newton)
    n = u * r
    aff = n * gamma + beta
    if LN_BTS_RELERR > 0.0:
        n = n * (1.0 + torch.randn_like(n) * LN_BTS_RELERR)
        aff = aff * (1.0 + torch.randn_like(aff) * LN_BTS_RELERR)
    return n, aff


# ── 12-layer cascade with folded weights + dual path ────────────────────────
def load_folded(task):
    d = DATA_ROOT / task / "folded_12L"
    names = ("W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_O", "b_O",
             "W_inter", "b_inter", "W_outer", "b_outer",
             "LN1_gamma", "LN1_beta", "LN2_gamma", "LN2_beta")
    layers = []
    for i in range(N_LAYERS):
        ld = d / f"layer_{i}"
        layers.append({nm: torch.as_tensor(np.load(ld / f"{nm}.npy"),
                                            dtype=DT, device=DEV) for nm in names})
    pooler = {
        "W": torch.as_tensor(np.load(d / "pooler_W_folded.npy"), dtype=DT, device=DEV),
        "b": torch.as_tensor(np.load(d / "pooler_b_folded.npy"), dtype=DT, device=DEV),
    }
    classifier = {
        "W": torch.as_tensor(np.load(d / "classifier_W.npy"), dtype=DT, device=DEV),
        "b": torch.as_tensor(np.load(d / "classifier_b.npy"), dtype=DT, device=DEV),
    }
    return layers, pooler, classifier


def cascade(emb, layers, pooler, classifier, mask):
    """Returns (logits, diverged_layer or -1). emb: [B,S,H]. mask: [B,S]."""
    B, S, H = emb.shape
    km = None if (mask is None or not MASK_ON) else mask.reshape(B, 1, 1, S)
    X_n = emb       # normalized input on the QKV/W_inter matmul path
    X_a = emb       # affine input on the residual path (layer 0: both = embedding)
    for i, w in enumerate(layers):
        Q = X_n @ w["W_Q"] + w["b_Q"]      # folded: qk (+ LN2_{i-1} for i≥1)
        K = X_n @ w["W_K"] + w["b_K"]
        V = X_n @ w["W_V"] + w["b_V"]      # folded: LN2_{i-1} for i≥1 (no qk)
        Qh = Q.reshape(B, S, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        Kh = K.reshape(B, S, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        Vh = V.reshape(B, S, N_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        scores = Qh @ Kh.transpose(-1, -2)  # already ÷(√HD·denom) via qk fold
        P = softmax_he(scores, i, km)
        if km is not None:
            P = torch.nan_to_num(P, nan=0.0)
        O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]

        n1, a1 = ln_he(X_a + O, w["LN1_gamma"], w["LN1_beta"],
                       LN1_A, LN1_B, LN1_NEWTON, wide=_ln1_wide(i))
        s = n1 @ w["W_inter"] + w["b_inter"] * (1.0 / 64.0)   # = Inter/64
        G = gelu_he(s)
        FFN = G @ w["W_outer"] + w["b_outer"]
        n2, a2 = ln_he(a1 + FFN, w["LN2_gamma"], w["LN2_beta"],
                       LN2_A, LN2_B, LN2_NEWTON, wide=_ln2_wide(i))

        if torch.isnan(n2).any() or torch.isinf(n2).any():
            return None, i
        X_n, X_a = n2, a2

    # LN2_11 folded into pooler → use normalized n2 of last layer.
    pooled = torch.tanh(X_n[:, 0] @ pooler["W"] + pooler["b"])
    return pooled @ classifier["W"] + classifier["b"], -1


def run_task(task, n_cap, chunk=128):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset

    cfgt = TASKS[task]
    N = cfgt["default_n"] if n_cap is None else min(n_cap, cfgt["default_n"])
    tok = AutoTokenizer.from_pretrained(cfgt["ckpt"])
    model = AutoModelForSequenceClassification.from_pretrained(cfgt["ckpt"]).eval().to(DEV)
    layers, pooler, classifier = load_folded(task)

    ds = load_dataset("nyu-mll/glue", cfgt["glue"])["validation"]
    labels = np.array(ds["label"][:N])
    cols = [ds[f][:N] for f in cfgt["fields"]]
    enc = tok(*cols, padding="max_length", truncation=True,
              max_length=MAXLEN, return_tensors="pt")
    ii, aa = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
    tt = enc.get("token_type_ids")
    tt = tt.to(DEV) if tt is not None else None

    pred_hf = np.empty(N, np.int64)
    pred_he = np.empty(N, np.int64)
    diverged_layer = -1
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        with torch.no_grad():
            le = model(input_ids=ii[s:e], attention_mask=aa[s:e],
                       token_type_ids=None if tt is None else tt[s:e]).logits
            emb = model.bert.embeddings(
                ii[s:e], token_type_ids=None if tt is None else tt[s:e]).to(DT)
            logits, dl = cascade(emb, layers, pooler, classifier, aa[s:e].to(DT))
        pred_hf[s:e] = le.argmax(-1).cpu().numpy()
        if dl != -1:
            diverged_layer = dl
            break
        pred_he[s:e] = logits.argmax(-1).cpu().numpy()

    if diverged_layer != -1:
        return {"task": task, "n": N, "diverged_layer": diverged_layer,
                "acc_hf": float("nan"), "acc_he": float("nan"), "dpp": float("nan")}
    acc_hf = (pred_hf == labels).mean() * 100
    acc_he = (pred_he == labels).mean() * 100
    return {"task": task, "n": N, "diverged_layer": -1,
            "acc_hf": acc_hf, "acc_he": acc_he, "dpp": acc_he - acc_hf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="cap samples/task (default full)")
    ap.add_argument("--tasks", nargs="*", default=["sst2", "qnli", "rte", "mrpc"])
    ap.add_argument("--ln", choices=["narrow", "wide", "hybrid"], default="narrow",
                    help="narrow = deployed affine init everywhere; wide = Cheb everywhere; "
                         "hybrid = LN1 narrow all + LN2 wide only on HARD_LN2_LAYERS")
    ap.add_argument("--ln-bts-relerr", type=float, default=0.0,
                    help="inject per-element relative BTS noise on LN outputs (e.g. 0.005)")
    ap.add_argument("--softmax-plain", action="store_true",
                    help="skip softmax update_inv_D (the HE-unstable sharpening)")
    ap.add_argument("--no-mask", action="store_true",
                    help="disable attention padding mask (mirrors current HE, which has none)")
    ap.add_argument("--softmax-update-floor", type=float, default=0.0,
                    help="clamp update_inv_D summation at this floor (model HE inverse ceiling; e.g. 0.034)")
    ap.add_argument("--renorm-noise", type=float, default=0.0, help="small per-row sum noise (~0.02)")
    ap.add_argument("--cls-overshoot", type=float, default=0.0, help="CLS-row sum perturbation magnitude m")
    ap.add_argument("--cls-frac", type=float, default=1.0, help="fraction of CLS rows perturbed")
    ap.add_argument("--sm2-one-pass", action="store_true", help="layer-2 sm2 uses 1 update pass (softer, reclaims a level)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    global LN_MODE, LN_BTS_RELERR, SOFTMAX_PLAIN, MASK_ON, SOFTMAX_UPDATE_FLOOR
    LN_MODE = args.ln
    LN_BTS_RELERR = args.ln_bts_relerr
    SOFTMAX_PLAIN = args.softmax_plain
    MASK_ON = not args.no_mask
    SOFTMAX_UPDATE_FLOOR = args.softmax_update_floor
    global SOFTMAX_RENORM_NOISE, SOFTMAX_CLS_OVERSHOOT, SOFTMAX_CLS_FRAC
    SOFTMAX_RENORM_NOISE = args.renorm_noise
    SOFTMAX_CLS_OVERSHOOT = args.cls_overshoot
    SOFTMAX_CLS_FRAC = args.cls_frac
    global SM2_ONE_PASS
    SM2_ONE_PASS = args.sm2_one_pass

    print("=" * 78)
    print("  FAITHFUL HE-mirror cascade — folded_12L weights + exact deployed approx")
    print(f"  LN invsqrt mode = {LN_MODE.upper()}  "
          f"(he_inv modeled as 1% NR noise, seed={args.seed}; GELU/fold exact)")
    print("=" * 78)
    results = []
    for t in args.tasks:
        print(f"\n--- {t.upper()} ---", flush=True)
        r = run_task(t, args.n)
        results.append(r)
        if r["diverged_layer"] != -1:
            print(f"  >>> DIVERGED (NaN/inf) at layer {r['diverged_layer']}")
        else:
            print(f"  HF={r['acc_hf']:.2f}%  HE-mirror={r['acc_he']:.2f}%  "
                  f"Δ={r['dpp']:+.2f}pp  n={r['n']}")

    print("\n" + "=" * 78)
    print(f"  {'task':<8}{'n':>7}{'HF %':>9}{'HE %':>9}{'Δpp':>9}{'diverged@layer':>16}")
    print("-" * 78)
    for r in results:
        if r["diverged_layer"] != -1:
            print(f"  {r['task']:<8}{r['n']:>7}{'nan':>9}{'nan':>9}{'nan':>9}"
                  f"{r['diverged_layer']:>16}")
        else:
            print(f"  {r['task']:<8}{r['n']:>7}{r['acc_hf']:>9.2f}{r['acc_he']:>9.2f}"
                  f"{r['dpp']:>+9.2f}{'—':>16}")
    print("=" * 78)


if __name__ == "__main__":
    main()

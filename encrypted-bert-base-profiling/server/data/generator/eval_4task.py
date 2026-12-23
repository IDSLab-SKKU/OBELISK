"""THOR full 12-layer cascade — 4 GLUE task evaluation.

Faithfully mirrors THOR's HE softmax/LN/GELU (THOR/src/thor/nonlinear/):
  - softmax: per-layer polynomial exp on bounded domain + update_inv_D iterations
              he_softmax2 (range [-70,70], 2 update iters) for layer 2
              he_softmax1 (range [-27.25,21.73], 1 update iter) for other layers
  - layernorm: THOR aSOR invsqrt with per-layer max_var
              LN1: max_var=10   (post-attention, all layers)
              LN2: max_var=150  (post-FFN, layers ≠ 9, 10)
              LN3: max_var=2500 (post-FFN, layers 9, 10 — outlier-heavy)
  - gelu: THOR composite (p2 ∘ p1, deg 27 ∘ 31, scale 1/64) — same as OBELISK uses

Sub-functions:
  - softmax_thor      : poly exp + iterative update_inv_D normalization
  - layernorm_thor1   : LN1 (max_var=10)
  - layernorm_thor2   : LN2 (max_var=150)
  - layernorm_thor3   : LN3 (max_var=2500, layers 9 & 10)
  - gelu_thor         : composite tanh, depth-11
  - encoder_layer     : assembles, selects sm1/sm2 and ln2/ln3 by layer_id
  - main              : runs run_glue_4tasks

Run:
  python eval_4task.py                   # all 4 tasks
  python eval_4task.py qnli --n 100
"""
import argparse
import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from _common import DT, DEV, LN_EPS, TASKS, run_glue_4tasks, make_single_layer_encoder


# ─────────────────────────────────────────────────────────────────────────
# Softmax: THOR he_softmax1 / he_softmax2 polynomial exp + update_inv_D
# Source: THOR/src/thor/nonlinear/softmax.py
# ─────────────────────────────────────────────────────────────────────────
# he_softmax1 polynomial (he_exp1): exp(4x) approx on [-M/32, M/32]
# NOTE on coefficient order: THOR source code stores these lists as listed,
# then calls .reverse() BEFORE passing to evaluate_polynomial_stockmeyer, which
# expects "increasing order" (low-to-high = constant term first). So the
# effective coefficient order in evaluation is the REVERSE of what's listed.
# We replicate this by reversing here.
P_EXP1 = np.array([
    0.032855468333339584, 0.05948672763856172, 0.03881607331549499,
    0.0670090353368128,   0.15202099984697098, 0.20618261949210986,
    0.23721029007596767,  0.26787311936472025, 0.27220647178765545,
    0.2379982262906916,   0.1780344447042791,  0.11128698173597897,
    0.05566510463488879,  0.020873931555133732, 0.005218196900295354,
    0.0006522770224130905,
])[::-1].copy()   # ← reverse to LOW-to-HIGH per THOR convention
# he_softmax2 polynomial (he_exp2): exp(8x) approx on [-M/64, M/64]
P_EXP2 = np.array([
    0.008201736399899691,  0.014226972463907047, -0.008386712802267769,
    -0.009262268572236316, 0.0397324053296174,    0.04817928878801878,
    0.016604320800445653,  0.02336452059478656,   0.04217318306400685,
    0.03517495704921328,   0.022268203231858744,  0.014216636671807894,
    0.00749909544008294,   0.0027930565779849003, 0.0006877176070101981,
    8.615994668877663e-05,
])[::-1].copy()   # ← reverse to LOW-to-HIGH per THOR convention
P_EXP1_T = torch.as_tensor(P_EXP1, dtype=DT, device=DEV)
P_EXP2_T = torch.as_tensor(P_EXP2, dtype=DT, device=DEV)

# Option A validation: swap sm2 (layer 2) exp poly to deg-11 (saves 1 HE level so
# sm2 hits L_out=3). Coeffs = "d11_narrow" winner from obelisk/fit_sm2_deg11.py
# (Chebyshev LSQ on shifted∈[-0.5,0.5], low-to-high). Toggle: OBELISK_SM2_DEG11=1.
import os as _os
if _os.getenv("OBELISK_SM2_DEG11"):
    _P11_NARROW = np.array([
        8.6159793567255026e-05, 0.00068771848224159944, 0.0027930963256543929,
        0.007498977565401359,   0.014215211061580003,   0.022272822496801577,
        0.035185529331158344,   0.04209303463048366,    0.023485771203205663,
        0.01732028450707452,    0.046178575312360214,   0.036300583669139803,
    ])  # already low-to-high
    P_EXP2_T = torch.as_tensor(_P11_NARROW, dtype=DT, device=DEV)
    print("[eval_4task] sm2 (layer 2) using deg-11 narrow poly — Option A")

# THOR's softmax1 domain
SM1_MIN_X, SM1_MAX_X = -27.2493, 21.72692
SM1_MID = (SM1_MIN_X + SM1_MAX_X) / 2.0
# THOR's softmax2 domain (wider, for layer 2 which has outliers)
SM2_MIN_X, SM2_MAX_X = -70.0, 70.0
SM2_MID = (SM2_MIN_X + SM2_MAX_X) / 2.0


def _polyval_lowtohigh(coeffs_t, x):
    """Evaluate Horner-style; coefficients in LOW-to-HIGH order (THOR convention)."""
    acc = torch.full_like(x, float(coeffs_t[-1]))
    for c in reversed(coeffs_t[:-1]):
        acc = acc * x + c
    return acc


def softmax_thor(scores_raw, head_dim, key_mask=None, layer_id=None):
    """THOR per-layer softmax.
       - layer 2 uses he_softmax2 (wide-range, 2 update iters → effective T=1)
       - others use he_softmax1 (narrow-range, 1 update iter → effective T=2)

       Math:  exp_u = poly(shifted)² (poly + 1 squaring approximates scaled exp)
              sm = exp_u / sum(exp_u)   (initial normalization)
              # update_inv_D iters halve effective temperature each iteration:
              for _ in range(l):  sm ← sm² / sum(sm²)
    """
    if layer_id is None:
        raise ValueError("softmax_thor requires layer_id (variant selection)")
    Score = scores_raw / math.sqrt(head_dim)
    if layer_id == 2:
        # he_softmax2: wider domain, more update iters
        shifted = (Score - SM2_MID) / 64.0
        exp_u = _polyval_lowtohigh(P_EXP2_T, shifted) ** 2
        n_updates = 2
    else:
        # he_softmax1: narrower domain, 1 update iter
        shifted = (Score - SM1_MID) / 32.0
        exp_u = _polyval_lowtohigh(P_EXP1_T, shifted) ** 2
        n_updates = 1

    mask_bool = None
    if key_mask is not None:
        mask_bool = (key_mask != 0)
        exp_u = torch.where(mask_bool, exp_u, torch.zeros_like(exp_u))

    # Initial normalization
    sigma = exp_u.sum(dim=-1, keepdim=True)
    sm = exp_u / (sigma + 1e-30)
    # update_inv_D: sm ← sm² / sum(sm²) repeatedly (halves T each iter)
    for _ in range(n_updates):
        sm2 = sm * sm
        sm = sm2 / (sm2.sum(dim=-1, keepdim=True) + 1e-30)
    if mask_bool is not None:
        sm = torch.where(mask_bool, sm, torch.zeros_like(sm))
    return sm


# ─────────────────────────────────────────────────────────────────────────
# LayerNorm: THOR aSOR invsqrt with per-layer max_var
# Source: THOR/src/thor/nonlinear/layernorm.py (precompute_invsqrt_kns + thor_invsqrt)
# ─────────────────────────────────────────────────────────────────────────
def _precompute_invsqrt_kns(epsilon, alpha, max_iter=30):
    """Pre-compute THOR's aSOR (anti-self-orthogonal recurrence) `kn` constants."""
    en = float(epsilon)
    kns = []
    while en < 1 - alpha and len(kns) < max_iter:
        roots = np.roots([1 - en ** 3, 6 * en ** 2 - 6, 9 - 9 * en])
        kn = float(np.real(roots[1]))
        kns.append(kn)
        en = kn * en * (3 - kn * en) ** 2 / 4
    return kns


def _thor_invsqrt_kernel(x, kns):
    """Evaluate 1/sqrt via aSOR iterations using precomputed kn constants."""
    a = x.clone()
    r = torch.ones_like(x)
    for kn in kns:
        sk = kn ** 0.5
        bracket = 3.0 - kn * a
        r = r * sk * bracket / 2.0
        a = kn * a * bracket * bracket / 4.0
    return r


def _build_ln_kns(max_var, min_var, alpha=0.001, var_eps=1e-5):
    """Per-LN normalization constants."""
    M = max_var * 1.05 + var_eps
    eps = min_var / M
    kns = _precompute_invsqrt_kns(eps, alpha)
    return kns, M, math.sqrt(M)


# Three LN variants matching THOR's per-layer assignment
LN1_KNS, LN1_M, LN1_SQRT_M = _build_ln_kns(max_var=10.0,   min_var=0.15)
LN2_KNS, LN2_M, LN2_SQRT_M = _build_ln_kns(max_var=150.0,  min_var=0.20)
LN3_KNS, LN3_M, LN3_SQRT_M = _build_ln_kns(max_var=2500.0, min_var=0.75)


def _thor_ln_core(x, gamma, beta, kns, M, sqrt_M, eps=LN_EPS):
    """THOR he_layernorm: ROTATION-FREE formulation matching their HE code.
       numerator   = n * x - sum(x)         = n * (x - mean)
       denominator = sqrt(n * sum(x²) - sum(x)²) = n * sqrt(var)
       result      = γ ⊙ (numerator / denominator) + β = γ ⊙ (x-mean)/sqrt(var) + β
       Source: THOR/src/thor/nonlinear/layernorm.py::he_layernorm"""
    n = x.shape[-1]
    sum_x = x.sum(dim=-1, keepdim=True)                           # = n*mean
    sq_sum_x = sum_x * sum_x                                       # = n²*mean²
    numerator = n * x - sum_x                                      # = n*(x-mean)
    sigma_x2 = (x ** 2).sum(dim=-1, keepdim=True)                  # = n*E[x²]
    variance = n * sigma_x2 - sq_sum_x                             # = n²*var
    variance = variance + eps                                       # ε for stability
    # Normalize by max_var bound (aSOR converges on (0, 1])
    M_n2 = M * (n ** 2)                                            # scale into aSOR domain
    var_norm = variance / M_n2
    var_norm = torch.clamp(var_norm, min=1e-8, max=1.0)
    inv_sqrt = _thor_invsqrt_kernel(var_norm, kns)                 # 1/sqrt(var_norm)
    # numerator / sqrt(variance) = numerator / (sqrt(var_norm) * sqrt(M_n2))
    #                            = numerator * inv_sqrt / sqrt(M_n2)
    r = inv_sqrt / math.sqrt(M_n2)
    return numerator * r * gamma + beta


def layernorm_thor1(x, gamma, beta):
    """LN1 (post-attention): max_var = 10. Used at all layers."""
    return _thor_ln_core(x, gamma, beta, LN1_KNS, LN1_M, LN1_SQRT_M)


def layernorm_thor2(x, gamma, beta):
    """LN2 (post-FFN, non-outlier layers): max_var = 150."""
    return _thor_ln_core(x, gamma, beta, LN2_KNS, LN2_M, LN2_SQRT_M)


def layernorm_thor3(x, gamma, beta):
    """LN3 (post-FFN, layers 9 & 10): max_var = 2500. Outlier-heavy layers."""
    return _thor_ln_core(x, gamma, beta, LN3_KNS, LN3_M, LN3_SQRT_M)


# ─────────────────────────────────────────────────────────────────────────
# GELU: THOR composite (depth-11)
# ─────────────────────────────────────────────────────────────────────────
_P1 = np.array([
    -1.06240033e-05, 1.64454894e-04, -5.83533517e-04, -3.80912692e-04,
    2.24431193e-03, 8.92295204e-03, -1.05277477e-02, -1.91827040e-02,
    -2.04634786e-01, 4.54014410e-01, -5.40759203e-01, 5.67745523e+00,
    -1.36433727e+01, 1.82574621e+01, -8.48849601e+01, 1.28686741e+02,
    3.66720281e+02, -1.01400159e+03, -1.26278856e+02, 2.21728878e+03,
    -9.95421415e+02, -2.31059465e+03, 1.73583957e+03, 1.27394360e+03,
    -1.27836230e+03, -3.66781716e+02, 4.79663919e+02, 4.94610178e+01,
    -9.06754761e+01, -2.36515790e+00, 8.74311855e+00, 1.62838703e-02,
])
_P2 = np.array([
    -1.70270667e+02, 6.81076279e+01, 1.79197364e+03, -6.81621043e+02,
    -8.49256169e+03, 3.05629446e+03, 2.39579397e+04, -8.10435126e+03,
    -4.48145152e+04, 1.41297616e+04, 5.86197512e+04, -1.70371505e+04,
    -5.51326382e+04, 1.45532495e+04, 3.77866438e+04, -8.87673890e+03,
    -1.89514802e+04, 3.84972853e+03, 6.94169727e+03, -1.16901058e+03,
    -1.84658407e+03, 2.41693754e+02, 3.54452276e+02, -3.24499570e+01,
    -4.91918227e+01, 2.58122977e+00, 5.78392852e+00, -9.45171527e-02,
]) * 0.5

_P1t = torch.as_tensor(_P1, dtype=DT, device=DEV)
_P2t = torch.as_tensor(_P2, dtype=DT, device=DEV)


def _polyval_horner_hightolow(coeffs, x):
    """Horner with coefficients high-to-low (np.polyval convention)."""
    acc = torch.full_like(x, float(coeffs[0]))
    for c in coeffs[1:]:
        acc = acc * x + c
    return acc


def gelu_thor(Inter):
    """THOR composite GELU: GELU(x) = x · (p2(p1(x/64)) + 0.5)."""
    s = Inter / 64.0
    comp = _polyval_horner_hightolow(_P2t, _polyval_horner_hightolow(_P1t, s))
    return Inter * (comp + 0.5)


# ─────────────────────────────────────────────────────────────────────────
# Encoder layer assembling the sub-functions
# ─────────────────────────────────────────────────────────────────────────
def encoder_layer(X, w, NH, HD, key_mask, layer_id):
    """One BERT encoder layer using THOR nonlinearities."""
    B, S, H = X.shape
    Q = X @ w["W_Q"] + w["b_Q"]
    K = X @ w["W_K"] + w["b_K"]
    V = X @ w["W_V"] + w["b_V"]
    Qh = Q.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    Kh = K.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    Vh = V.reshape(B, S, NH, HD).permute(0, 2, 1, 3)
    km = None if key_mask is None else key_mask.reshape(B, 1, 1, S)
    P = softmax_thor(Qh @ Kh.transpose(-1, -2), HD, key_mask=km, layer_id=layer_id)
    O = (P @ Vh).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
    # LN1 is always max_var=10
    LN1_out = layernorm_thor1(X + O, w["LN1_gamma"], w["LN1_beta"])
    Inter = LN1_out @ w["W_inter"] + w["b_inter"]
    G = gelu_thor(Inter)
    FFN_out = G @ w["W_outer"] + w["b_outer"]
    # LN2 vs LN3 by layer_id (9, 10 have outlier-heavy FFN outputs)
    if layer_id in (9, 10):
        LN2_out = layernorm_thor3(LN1_out + FFN_out, w["LN2_gamma"], w["LN2_beta"])
    else:
        LN2_out = layernorm_thor2(LN1_out + FFN_out, w["LN2_gamma"], w["LN2_beta"])
    return LN2_out


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tasks", nargs="*", choices=list(TASKS.keys()), default=None)
    ap.add_argument("--n", type=int, default=None, help="Cap samples per task")
    ap.add_argument("--single-layer", type=int, default=None, metavar="L",
                    help="Apply THOR poly only at layer L (default 0); use exact "
                         "PyTorch BERT for other 11 layers.")
    args = ap.parse_args()

    tasks = args.tasks if args.tasks else None
    if args.single_layer is not None:
        target_l = args.single_layer
        fn = make_single_layer_encoder(encoder_layer, target_layer_id=target_l)
        label = f"THOR single-layer L{target_l}"
    else:
        fn = encoder_layer
        label = "THOR (all 12 layers)"
    run_glue_4tasks(fn, label=label, n_cap=args.n, tasks=tasks)


if __name__ == "__main__":
    main()

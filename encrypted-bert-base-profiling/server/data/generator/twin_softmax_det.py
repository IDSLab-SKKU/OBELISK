"""The deployed softmax normalizer, ported to plaintext (used by twin_eval.py --det-inverse).

A2 already evaluates the deployed exp polynomials and update count; it differs from the
encrypted softmax only in taking exact reciprocals. This module replaces them with the
deployed arithmetic, with every bootstrap treated as the identity:
  he_inv      THOR's scaled Newton iteration (softmax_l13.cu he_inv), en/kn schedule,
              alpha 0.01, epsilon 2^-15 (sm1) / 2^-18 (sm2), applied to sigma = sum exp_c*exp_u
  update      partial_i = (c * exp_c*exp_u_i * a)^2 with c = 2*k*D, k = max(int(1/(2D)), 1),
              where D is the output delta of he_inv (data independent, tracked as in the C++);
              new_inv = Goldschmidt_5(sum partial + 1e-5)
  sm1 renorm  pre-fold renorm, every layer: inv_corr = Goldschmidt_4(new_inv * (sum partial + 1e-5))
  sm2 renorm  fused renorm: inv = Goldschmidt_8((new_inv * sum partial + 0.002) / 4) / 4
The exp_c tables are the deployed per-(layer, head) tables (server/data/<task>/softmax_exp_c.npy).
Iteration counts follow the measured level contract (BTS output at L16, sum at L15).
"""
import numpy as np
import torch

K_POST_BTS = 1.0 / (16.0 * 1.2)
ALPHA = 0.01
EPS = {"sm1": 2.0 ** -15, "sm2": 2.0 ** -18}
L_SIGMA = {"sm1": 6, "sm2": 7}        # level at which sigma enters he_inv (masked cascade)
L_BTS_OUT = 16


def _capped(bn_delta, divisor, cap=4096):
    return min(max(int(1.0 / (bn_delta * divisor)), 1), cap)


def he_inv_schedule(kind):
    """kn per iteration and the output delta D of he_inv (both data independent)."""
    eps = EPS[kind]
    L = L_SIGMA[kind]
    trigger = L - 2 if L >= 6 else 4
    an_d = bn_d = 1.0
    en, it, kns = eps, 0, []
    while en < 1.0 - ALPHA and it < 30:
        if L < trigger:                         # inline (paired) bootstrap
            s = _capped(bn_d, 4.0)
            if s > 1:
                bn_d *= s
            an_d *= 16.0
            bn_d *= 16.0
            L = L_BTS_OUT - 1                   # BTS, then the post-BTS constant multiply
            an_d *= K_POST_BTS
            bn_d *= K_POST_BTS
        it += 1
        kn = 2.0 / (en + 1.0)
        kns.append(kn)
        an_d = an_d * bn_d / (kn * kn)
        bn_d = bn_d * bn_d / (kn * kn)
        L -= 1
        en = kn * en * (2.0 - kn * en)
        s = _capped(bn_d, 256.0)
        if s > 1:
            bn_d *= s
            an_d *= s
    return kns, an_d


def he_inv(sigma, kns):
    a = torch.ones_like(sigma)
    b = sigma.clone()
    en = None
    for kn in kns:
        en_p1 = 2.0 / kn
        t = en_p1 - b
        a = a * t * kn * kn
        b = b * t * kn * kn
    return a


def goldschmidt(x, n):
    y = 1.0 - x
    res = 1.0 + y
    for _ in range(n):
        y = y * y
        res = res * (1.0 + y)
    return res


_SCHED = {}


def normalize(exp_u, layer_id, head_exp_c):
    """exp_u: masked P(shifted)^2, shape [B, NH, S, S]; head_exp_c: [NH] for this layer."""
    kind = "sm2" if layer_id == 2 else "sm1"
    if kind not in _SCHED:
        _SCHED[kind] = he_inv_schedule(kind)
    kns, D = _SCHED[kind]
    e = exp_u * head_exp_c.view(1, -1, 1, 1)
    sigma = e.sum(-1, keepdim=True)
    a = he_inv(sigma, kns)
    k = max(int(1.0 / D / 2.0), 1)
    c = 2.0 * k * D
    partial = (c * e * a) ** 2
    X = partial.sum(-1, keepdim=True)
    new_inv = goldschmidt(X + 1e-5, 5)
    if kind == "sm1":
        inv_corr = goldschmidt(new_inv * (X + 1e-5), 4)
        return partial * (new_inv * inv_corr)
    rs = new_inv * X
    inv = goldschmidt((rs + 0.002) / 4.0, 8) / 4.0
    return partial * (new_inv * inv)


def info():
    out = {}
    for kind in ["sm1", "sm2"]:
        kns, D = he_inv_schedule(kind)
        k = max(int(1.0 / D / 2.0), 1)
        out[kind] = {"iters": len(kns), "D": D, "k": k, "c": 2.0 * k * D}
    return out


if __name__ == "__main__":
    print(info())
    s = torch.tensor(np.logspace(-5, 0, 11))
    for kind in ["sm1", "sm2"]:
        kns, _ = he_inv_schedule(kind)
        print(kind, [f"{float(v):.4f}" for v in (he_inv(s, kns) * s)])


# ── drop-in replacement for eval_he_faithful.softmax_he ─────────────
_EXP_C = {"table": None}


def set_task(data_dir):
    """Load the deployed per-(layer, head) exp_c table of the task."""
    import pathlib
    _EXP_C["table"] = np.load(pathlib.Path(data_dir) / "softmax_exp_c.npy")


def install(ehf):
    """Replace ehf.softmax_he with the deployed-normalizer softmax (one update pass)."""
    def softmax_det(scores_folded, layer_id, key_mask, relerr=0.0):
        if layer_id == 2:
            mid, scale, pexp = ehf.SM2_MID, 64.0, ehf.P_EXP2_T
        else:
            mid, scale, pexp = ehf.SM1_MID, 32.0, ehf.P_EXP1_T
        exp_u = ehf._polyval_lowtohigh(pexp, scores_folded - (mid / scale)) ** 2
        mask_bool = None
        if key_mask is not None:
            mask_bool = key_mask != 0
            exp_u = torch.where(mask_bool, exp_u, torch.zeros_like(exp_u))
        ec = torch.as_tensor(_EXP_C["table"][layer_id], dtype=exp_u.dtype, device=exp_u.device)
        sm = normalize(exp_u, layer_id, ec)
        if mask_bool is not None:
            sm = torch.where(mask_bool, sm, torch.zeros_like(sm))
        return sm
    ehf.softmax_he = softmax_det

"""Graceful-saturation calibration helper — mirrors the causal_softmax block's
rational input clamp + bounded-exp surrogate so exp_c is calibrated for the SAME
exp_u the HE block computes.

The block (obelisk/server/1_blocks/llama/causal_softmax/src/causal_softmax.cu):
  t_c   = t / (1 + a·t²)            if OBELISK_CAUSAL_SM_RCLAMP_A > 0   (else t)
  exp_u = P(t_c)²                   P = OBELISK_CAUSAL_SM_EXP_COEFFS (deg-15
                                        bounded surrogate) if set, else KSM2 deg-11

Both are env-gated: with neither var set this is a byte-identical no-op, so the
un-clamped wiki/sst2 calibration is unchanged. dtype-agnostic (numpy or torch).
"""
import os


def rclamp_a():
    """Rational-clamp strength a (mirror OBELISK_CAUSAL_SM_RCLAMP_A). 0 = OFF."""
    e = os.environ.get("OBELISK_CAUSAL_SM_RCLAMP_A")
    if e:
        try:
            v = float(e)
            if v > 0.0:
                return v
        except ValueError:
            pass
    return 0.0


def clamp_score(t):
    """t_c = t/(1+a·t²) (no-op if a<=0). Works on numpy arrays or torch tensors."""
    a = rclamp_a()
    return t / (1.0 + a * t * t) if a > 0.0 else t


def exp_coeffs(default):
    """Exp-poly coeffs low->high: OBELISK_CAUSAL_SM_EXP_COEFFS (8/12/16) else default."""
    e = os.environ.get("OBELISK_CAUSAL_SM_EXP_COEFFS")
    if e:
        c = [float(x) for x in e.split(",") if x.strip()]
        if len(c) in (8, 12, 16):
            return c
    return list(default)


def active():
    """True iff either graceful-sat env is set (for logging)."""
    return rclamp_a() > 0.0 or bool(os.environ.get("OBELISK_CAUSAL_SM_EXP_COEFFS"))

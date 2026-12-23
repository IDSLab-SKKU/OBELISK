"""Generate the wide-range 1/sqrt(var) Chebyshev init coeffs for the HE LN blocks.
Domain [0.5, 2600] covers the measured 12-layer LN2 variance envelope (L9 ≈ 1357).
Emitted as MONOMIAL low-to-high (deg 6 → 7 coeffs, zero-padded to 8 for PS 4-chunk
alignment), matching eval_poly_ps's convention (same as thor_gelu_*_coeffs.npy)."""
import numpy as np, pathlib
from numpy.polynomial import chebyshev as C, polynomial as P
LO, HI, DEG = 0.5, 2600.0, 6
xf = np.linspace(LO, HI, 20000)
cheb = C.Chebyshev.fit(xf, 1.0/np.sqrt(xf), DEG, domain=[LO, HI])
mono = cheb.convert(kind=P.Polynomial).coef            # low-to-high, len 7
mono = np.concatenate([mono, np.zeros(8 - mono.size)]) # pad to 8 (PS 2-chunk)
out = pathlib.Path(__file__).resolve().parents[1] / "bert_base/layer0/weights/invsqrt_cheb_coeffs.npy"
np.save(out, np.ascontiguousarray(mono.astype(np.float64)))
approx = P.polyval(xf, mono[:7])
print(f"init max rel-err on [{LO},{HI}] = {np.abs(approx*np.sqrt(xf)-1).max():.3e}")
print(f"wrote {out}  coeffs(low->high, padded 8) = {mono}")

# ── Chebyshev-BASIS coeffs for the HE wide LN block (Clenshaw eval) ──────────
# The monomial form above is fine in float64 (PyTorch reference) but suffers
# catastrophic cancellation in CKKS at large var (terms ~30 cancelling to ~0.02).
# The HE block evaluates the SAME polynomial via Clenshaw in the Chebyshev basis,
# mapping y=(var-mid)/half ∈ [-1,1] (all intermediates O(1), conditioning-safe).
cheb_coef = cheb.coef                                  # Chebyshev-basis coeffs (len 7)
mid = (LO + HI) / 2.0
half = (HI - LO) / 2.0
out2 = pathlib.Path(__file__).resolve().parents[1] / "bert_base/layer0/weights/invsqrt_cheb_basis.npz"
np.savez(out2, coef=cheb_coef.astype(np.float64), mid=np.float64(mid), half=np.float64(half),
         lo=np.float64(LO), hi=np.float64(HI))
print(f"wrote {out2}  cheb-basis coef(len {len(cheb_coef)}) mid={mid} half={half}")
print(f"  cheb coef = {cheb_coef}")

# ── WIDER basin [0.5, 3500] (bert_ln2_wide OBELISK_LN2WIDE_HI3500=1) ─────────
# The [0.5,2600] window is OVERFLOWED at RTE layer 9: the per-token LN2 variance
# reaches ~2928 (measured, decrypted from the cascade), so y=(var-mid)/half>1 for
# ~0.10% of tokens, where the deg-6 Clenshaw extrapolates explosively → garbage
# 1/sqrt seed → LN2 output blows to ~1e6. Re-fitting the SAME deg-6 over [0.5,3500]
# covers the var envelope with ~555 margin at NO extra level cost (same degree,
# Clenshaw path, vscale=128 BTS boundary; the BTS only ever sees real var ≤ 2928).
LO_W, HI_W = 0.5, 3500.0
xfw = np.linspace(LO_W, HI_W, 40000)
chebw = C.Chebyshev.fit(xfw, 1.0/np.sqrt(xfw), DEG, domain=[LO_W, HI_W])
midw, halfw = (LO_W+HI_W)/2.0, (HI_W-LO_W)/2.0
out3 = pathlib.Path(__file__).resolve().parents[1] / "bert_base/layer0/weights/invsqrt_cheb_basis_wide.npz"
np.savez(out3, coef=chebw.coef.astype(np.float64), mid=np.float64(midw), half=np.float64(halfw),
         lo=np.float64(LO_W), hi=np.float64(HI_W))
print(f"wrote {out3}  WIDE cheb-basis coef(len {len(chebw.coef)}) mid={midw} half={halfw}")
print(f"  WIDE cheb coef = {chebw.coef}")

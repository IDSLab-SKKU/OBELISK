"""Dump a fully-folded LLaMA layer-0 weight bundle so the Phase-3 causal_attention /
ffn_llama pipeline gates load weights with ZERO run-time folding.

LLaMA analog of the BERT `dump_folded_12L.py`. A LLaMA decoder layer has NO biases
and its norms are RMSNorm (pure diagonal per-dim scale, NO mean-centering, NO beta),
so the fold is a single class: the downstream linear carries `√S · gamma` (from the
rmsnorm block's gamma-free / prescaled output contract) plus, for W_q only, the
`1/√HD` attention scale.

What the `rmsnorm` block emits:

    block_out(x)_h = x_h · r_pre,   r_pre = invsqrt(S·(m + eps)) = (1/√S)·1/sqrt(m + eps)

i.e. the mean-square-normalized value WITHOUT gamma and WITH a `1/√S` prescale-restore
factor. `gamma` and the `√S` restore are recovered downstream, exactly and at zero
level, by folding `√S · gamma` into the next linear (norm1 → W_q/W_k/W_v,
norm2 → W_gate/W_up). Because the fold's `√S` cancels the block's `1/√S`:

    block_out(x) @ (diag(√S·gamma)·W) = (gamma ⊙ (x/sqrt(m+eps))) @ W = rmsnorm(x) @ W

which is the true `_llama_common` matmul path. `1/√HD` additionally folds into W_q
only (so QK^T needs no runtime scale; RoPE is linear in x, so the scalar commutes
through it and the RoPE tables stay pure cos/sin).

Folds applied (W in [in,out] form, Y = X @ W; diag(v)·W == v[:,None]*W):
  norm1 (gamma = rms_in_gamma):
    W_q'   = (1/√HD) · diag(√S · rms_in_gamma)   · W_q
    W_k'   =           diag(√S · rms_in_gamma)   · W_k
    W_v'   =           diag(√S · rms_in_gamma)   · W_v
  norm2 (gamma = rms_post_gamma):
    W_gate'=           diag(√S · rms_post_gamma) · W_gate
    W_up'  =           diag(√S · rms_post_gamma) · W_up
  unfolded (no preceding norm to fold):
    W_o, W_down  — copied verbatim.

Validation (three gates, all must pass BEFORE any file is written):
  1. Fold exactness — on a fixed-seed random [seq, hidden] input, the folded path
     `block_out(x) @ W'` reproduces the true `_llama_common` path
     `(gamma ⊙ rmsnorm_nogamma(x)) @ W` (with 1/√HD for W_q) to max|Δ| < 1e-8.
  2. Fixture cross-check — the folds applied to the committed inputs reproduce the
     committed reference fixtures to max|Δ| < 1e-8:
       block_out(llama_embed) @ W_q'  == results/rope_q_in  · (1/√HD)   (pre-RoPE q)
       block_out(llama_embed) @ W_k'  == results/rope_k_in                (pre-RoPE k)
       block_out(post_res1)   @ W_gate' == results/gate
       block_out(post_res1)   @ W_up'   == results/up
     A discrepancy here means the fold derived from the rmsnorm spec disagrees with
     the committed reference — reported loudly.
  3. Round-trip / no-NaN — dividing the applied fold constants back out recovers the
     raw weight (rtol 0, atol 1e-12); unfolded weights are byte-identical; no NaN/inf.

Output: reference/data/<data_dir>/layer0/folded/{W_q,W_k,W_v,W_o,W_gate,W_up,W_down}.npy
        + fold_meta.json (S, √S, HD, 1/√HD, eps, per-weight fold record).

Usage:
  python reference/pytorch_refs/llama/dump_folded_layer0_llama.py                 # 8B
  python reference/pytorch_refs/llama/dump_folded_layer0_llama.py --check-only
"""
import argparse
import json
import pathlib

import numpy as np

DATA_ROOT = pathlib.Path(__file__).resolve().parents[2] / "data"

FOLD_TOL = 1e-8        # gates 1 & 2
RT_ATOL = 1e-12        # gate 3 round-trip


def rmsnorm_nogamma(x, eps):
    """Mean-square normalize WITHOUT gamma — mirrors _llama_common.rmsnorm minus the
    final `* gamma`. No mean-centering (LLaMA RMSNorm). x: [seq, H]."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps)


def block_out(x, S, eps):
    """The rmsnorm block's exact float64 output: x · r_pre, r_pre = (1/√S)·invsqrt(m+eps).
    (gamma-free, prescale-restore 1/√S included — the √S is carried by the fold.)"""
    return rmsnorm_nogamma(x, eps) / np.sqrt(S)


def load_weights(wdir):
    def L(name):
        return np.ascontiguousarray(np.load(wdir / f"{name}.npy").astype(np.float64))
    names = ("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down",
             "rms_in_gamma", "rms_post_gamma")
    return {n: L(n) for n in names}


def compute_folds(w, sqrtS, inv_sqrt_HD):
    """Return (folded_dict, fold_const_dict). fold_const[nm] is the per-input-dim
    row multiplier applied to raw W (shape [H,1] or scalar) for the round-trip."""
    gin = w["rms_in_gamma"]
    gpost = w["rms_post_gamma"]
    c_in = (sqrtS * gin)[:, None]         # norm1: √S·gamma_in  (per input dim)
    c_post = (sqrtS * gpost)[:, None]     # norm2: √S·gamma_post

    folded = {
        "W_q":   np.ascontiguousarray(inv_sqrt_HD * c_in * w["W_q"]),
        "W_k":   np.ascontiguousarray(c_in * w["W_k"]),
        "W_v":   np.ascontiguousarray(c_in * w["W_v"]),
        "W_gate": np.ascontiguousarray(c_post * w["W_gate"]),
        "W_up":  np.ascontiguousarray(c_post * w["W_up"]),
        "W_o":   np.ascontiguousarray(w["W_o"].copy()),      # unfolded
        "W_down": np.ascontiguousarray(w["W_down"].copy()),  # unfolded
    }
    fold_const = {
        "W_q":   inv_sqrt_HD * c_in,
        "W_k":   c_in,
        "W_v":   c_in,
        "W_gate": c_post,
        "W_up":  c_post,
    }
    return folded, fold_const


def gate_fold_exactness(w, folded, S, eps, inv_sqrt_HD):
    """Gate 1: folded path == true _llama_common path on a fixed-seed random input."""
    H = w["W_q"].shape[0]
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((16, H))
    bo = block_out(x, S, eps)                      # block emits this (gamma-free, /√S)

    rn_in = rmsnorm_nogamma(x, eps) * w["rms_in_gamma"]      # = rmsnorm(x, gamma_in)
    rn_post = rmsnorm_nogamma(x, eps) * w["rms_post_gamma"]  # = rmsnorm(x, gamma_post)
    true = {
        "W_q":   (rn_in @ w["W_q"]) * inv_sqrt_HD,
        "W_k":   rn_in @ w["W_k"],
        "W_v":   rn_in @ w["W_v"],
        "W_gate": rn_post @ w["W_gate"],
        "W_up":  rn_post @ w["W_up"],
    }
    res = {}
    for nm in ("W_q", "W_k", "W_v", "W_gate", "W_up"):
        d = np.abs(bo @ folded[nm] - true[nm]).max()
        res[nm] = float(d)
        assert d < FOLD_TOL, f"[gate1] {nm} fold not exact: max|Δ|={d:.3e} >= {FOLD_TOL:g}"
    return res


def gate_fixture_crosscheck(layer_dir, folded, S, eps, inv_sqrt_HD, dims, rms1_input_p):
    """Gate 2: folds applied to committed inputs reproduce committed reference fixtures.
    Skips (returns {}) if the committed fixtures are absent.
    rms1_input_p = the norm1 input for THIS layer (embed for layer0, else the previous
    layer's cascade hidden state); post_res1 is this layer's norm2 input."""
    res_dir = layer_dir / "results"
    post_res1_p = res_dir / "post_res1.npy"
    if not rms1_input_p.exists() or not post_res1_p.exists():
        return {}

    H = dims["hidden"]
    kv_hidden = dims["n_kv_heads"] * dims["head_dim"]
    emb = np.load(rms1_input_p).astype(np.float64)
    pr1 = np.load(post_res1_p).astype(np.float64)
    seq = emb.shape[0]

    bo1 = block_out(emb, S, eps)
    bo2 = block_out(pr1, S, eps)

    checks = {}
    if (res_dir / "rope_q_in.npy").exists():
        rq_in = np.load(res_dir / "rope_q_in.npy").astype(np.float64).reshape(seq, H)
        # W_q carries 1/√HD, so folded q == pre-rope-q · (1/√HD).
        checks["W_q(->rope_q_in/√HD)"] = np.abs(bo1 @ folded["W_q"] - rq_in * inv_sqrt_HD).max()
    if (res_dir / "rope_k_in.npy").exists():
        rk_in = np.load(res_dir / "rope_k_in.npy").astype(np.float64).reshape(seq, kv_hidden)
        checks["W_k(->rope_k_in)"] = np.abs(bo1 @ folded["W_k"] - rk_in).max()
    if (res_dir / "gate.npy").exists():
        gate = np.load(res_dir / "gate.npy").astype(np.float64)
        checks["W_gate(->gate)"] = np.abs(bo2 @ folded["W_gate"] - gate).max()
    if (res_dir / "up.npy").exists():
        up = np.load(res_dir / "up.npy").astype(np.float64)
        checks["W_up(->up)"] = np.abs(bo2 @ folded["W_up"] - up).max()
    res = {}
    for nm, d in checks.items():
        d = float(d)
        res[nm] = d
        assert d < FOLD_TOL, (f"[gate2] fold vs committed fixture mismatch on {nm}: "
                              f"max|Δ|={d:.3e} >= {FOLD_TOL:g} — rmsnorm-spec/fold "
                              f"DISAGREES with the committed reference")
    return res


def gate_roundtrip(w, folded, fold_const):
    """Gate 3: divide fold constants back out -> raw weight (atol 1e-12); unfolded
    weights byte-identical; all folded weights finite."""
    for nm, c in fold_const.items():
        recovered = folded[nm] / c
        assert np.allclose(recovered, w[nm], rtol=0, atol=RT_ATOL), \
            f"[gate3] {nm} round-trip failed (atol {RT_ATOL:g})"
    for nm in ("W_o", "W_down"):
        assert np.array_equal(folded[nm], w[nm]), \
            f"[gate3] {nm} must be unfolded but changed"
    for nm, arr in folded.items():
        assert np.isfinite(arr).all(), f"[gate3] {nm} has NaN/inf"


def dump_bundle(layer_dir, folded, meta):
    dst = layer_dir / "folded"
    dst.mkdir(parents=True, exist_ok=True)
    for nm in ("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"):
        np.save(dst / f"{nm}.npy", folded[nm])
    with open(dst / "fold_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return dst


def process(data_dir, l, check_only):
    root = DATA_ROOT / data_dir
    layer_dir = root / f"layer{l}"
    wdir = layer_dir / "weights"
    basis_p = wdir / "rmsnorm_invsqrt_cheb_basis.npz"
    cfg_p = wdir / "config.json"

    if not basis_p.exists():
        print(f"  [layer{l}] SKIP — rmsnorm coeffs/prescale not present "
              f"({basis_p} missing). Run gen_rmsnorm_coeffs_cascade.py first.")
        return False

    basis = np.load(basis_p)
    S = float(basis["prescale"])
    eps = float(basis["eps"])
    sqrtS = float(np.sqrt(S))

    cfg = json.loads(cfg_p.read_text())
    HD = int(cfg["head_dim"])
    inv_sqrt_HD = 1.0 / np.sqrt(float(HD))
    dims = {"hidden": int(cfg["hidden"]), "n_heads": int(cfg["n_heads"]),
            "n_kv_heads": int(cfg["n_kv_heads"]), "head_dim": HD}

    # norm1 input for THIS layer: embed (layer0) else previous layer's cascade hidden
    if l == 0:
        rms1_input_p = layer_dir / "inputs" / "llama_embed.npy"
    else:
        rms1_input_p = root / "cascade" / "hidden" / f"layer{l-1}_out.npy"

    w = load_weights(wdir)
    gin_min = float(np.abs(w["rms_in_gamma"]).min())
    gpost_min = float(np.abs(w["rms_post_gamma"]).min())
    assert gin_min > 1e-9 and gpost_min > 1e-9, \
        "gamma has ~zero entries — round-trip division unsafe"

    folded, fold_const = compute_folds(w, sqrtS, inv_sqrt_HD)

    # layer0 parity: folded weights must reproduce the committed layer0 bundle
    fdst = layer_dir / "folded"
    if l == 0 and (fdst / "W_q.npy").exists() and not check_only:
        for nm in ("W_q", "W_k", "W_gate", "W_up"):
            committed = np.load(fdst / f"{nm}.npy")
            if committed.shape == folded[nm].shape:
                d = float(np.abs(committed - folded[nm]).max())
                assert d < 1e-9, f"layer0 folded {nm} regenerated != committed (max|Δ|={d:.2e})"

    g1 = gate_fold_exactness(w, folded, S, eps, inv_sqrt_HD)
    g2 = gate_fixture_crosscheck(layer_dir, folded, S, eps, inv_sqrt_HD, dims, rms1_input_p)
    gate_roundtrip(w, folded, fold_const)

    g2str = ("  ".join(f"{k}={v:.2e}" for k, v in g2.items())) if g2 else "SKIPPED"
    print(f"  [layer{l:2d}] gates PASS  S=2^{int(round(np.log2(S)))}={S:g}  √S={sqrtS:.4f}  "
          f"g1max={max(g1.values()):.1e}  g2: {g2str}")

    if check_only:
        return True

    meta = {
        "model": cfg.get("model"),
        "data_dir": data_dir, "layer": l,
        "S": S, "sqrt_S": sqrtS, "HD": HD, "inv_sqrt_HD": inv_sqrt_HD, "eps": eps,
        "dims": dims,
        "rms_in_gamma_absmin": gin_min,
        "rms_post_gamma_absmin": gpost_min,
        "convention": "weights [in,out], Y = X @ W; block emits x·(1/√S)·invsqrt(m+eps)",
        "folds": {
            "W_q":   "diag(sqrt_S * rms_in_gamma) . W_q, then * (1/sqrt_HD)",
            "W_k":   "diag(sqrt_S * rms_in_gamma) . W_k",
            "W_v":   "diag(sqrt_S * rms_in_gamma) . W_v",
            "W_gate": "diag(sqrt_S * rms_post_gamma) . W_gate",
            "W_up":  "diag(sqrt_S * rms_post_gamma) . W_up",
            "W_o":   "unfolded (no preceding norm)",
            "W_down": "unfolded (no preceding norm)",
        },
        "gate1_fold_exactness_maxabs": g1,
        "gate2_fixture_crosscheck_maxabs": g2,
        "gate_tol": FOLD_TOL, "roundtrip_atol": RT_ATOL,
    }
    dst = dump_bundle(layer_dir, folded, meta)
    return True


def parse_layers(spec):
    sel = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-"); sel.update(range(int(a), int(b) + 1))
        else:
            sel.add(int(part))
    return sorted(sel)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="llama",
                    help="dataset root under reference/data/ (llama = LLaMA-3-8B)")
    ap.add_argument("--layers", default="0",
                    help="layers to fold, e.g. 0-31 or 2,3,4 (default 0)")
    ap.add_argument("--check-only", action="store_true",
                    help="run validation gates only; do not write the bundle")
    args = ap.parse_args()

    print("=" * 72)
    print("  dump_folded_llama — per-layer RMSNorm √S_l·gamma fold ∘ 1/√HD attn-scale fold")
    print("=" * 72)
    layers = parse_layers(args.layers)
    n_ok = 0
    for l in layers:
        if process(args.data_dir, l, args.check_only):
            n_ok += 1
    print("=" * 72)
    print(f"  DONE — {n_ok}/{len(layers)} layers folded"
          + ("  (--check-only, no bundles written)" if args.check_only else ""))
    print("=" * 72)


if __name__ == "__main__":
    main()

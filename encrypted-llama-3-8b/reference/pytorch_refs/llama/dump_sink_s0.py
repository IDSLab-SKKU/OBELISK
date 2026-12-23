"""Derive the per-layer attention-sink prescale table cascade/sink_s0.npy [n_layers],
consumed by the HE cascade harness (run_llama_cascade_check) and rmsnorm.cu's
OBELISK_RMSNORM_SINK_S0 per-position prescale.

The sink consumer is the rmsnorm SINK_S0 env and the harness load of cascade/sink_s0.npy.
This derives the table with the SAME rule the bulk per-layer prescale uses (the
largest power of two that keeps S*mean inside the basin), applied to the SINK token (seq 0)
instead of the bulk: the largest power-of-two S_0 with S_0·mean_sink inside the
layer's invsqrt basin [lo,hi] (so the seq-0 slot gets the CORRECT invsqrt r, not the
clamp's over-scaled edge value). Layer 0 has the sink in-basin (harness sets
SINK_CLAMP=0 there), so S_0[0]=0 = no-op.

Per layer the sink mean(x^2) is taken as the MAX over the two RMSNorm sites
(norm1 input = prev cascade hidden / embed; norm2 input = this layer's post_res1),
so one S_0 covers both norms (they are within ~1% — the sink is a stable BOS spike).

Run: CUDA_VISIBLE_DEVICES="" python reference/pytorch_refs/llama/dump_sink_s0.py
     [--data-dir llama] [--n-layers 32]
"""
import argparse, json, pathlib
import numpy as np

ROOT_BASE = pathlib.Path(__file__).resolve().parents[2] / "data"


def sink_meansq(x_row):
    return float(np.mean(x_row.astype(np.float64) ** 2))


def pick_s0(sink_ms, lo, hi):
    """Largest power-of-two S with S*sink_ms in [lo, hi]; prefer landing near hi
    (mirrors gen_rmsnorm_coeffs_cascade.pick_prescale = 2**floor(log2(HI/p)))."""
    if sink_ms <= 0:
        return 0.0
    S = 2.0 ** int(np.floor(np.log2(hi / sink_ms)))
    # guard: if that undershoots below lo (sink_ms tiny), it's the in-basin case → no-op
    if S * sink_ms < lo:
        return 0.0
    return float(S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="llama")
    ap.add_argument("--n-layers", type=int, default=32)
    args = ap.parse_args()
    root = ROOT_BASE / args.data_dir

    s0 = np.zeros((args.n_layers,), dtype=np.float64)
    print(f"{'L':>2} {'sink_ms(n1)':>12} {'sink_ms(n2)':>12} {'basin[lo,hi]':>16} "
          f"{'S_0':>10} {'S0*ms':>8}")
    for l in range(args.n_layers):
        # norm1 input sink (seq 0): embed for l=0, else prev layer's cascade hidden
        if l == 0:
            n1_in = np.load(root / "layer0/inputs/llama_embed.npy")
        else:
            n1_in = np.load(root / f"cascade/hidden/layer{l-1}_out.npy")
        ms1 = sink_meansq(n1_in[0])
        # norm2 input sink (seq 0): this layer's post_res1
        pr1 = np.load(root / f"layer{l}/results/post_res1.npy")
        ms2 = sink_meansq(pr1[0])
        ms = max(ms1, ms2)
        # this layer's bulk invsqrt basin (from the committed per-layer basis npz)
        basis = np.load(root / f"layer{l}/weights/rmsnorm_invsqrt_cheb_basis.npz")
        lo, hi = float(basis["lo"]), float(basis["hi"])
        # layer 0: sink already in basin (bulk S covers it) → no-op
        S0 = 0.0 if l == 0 else pick_s0(ms, lo, hi)
        s0[l] = S0
        print(f"{l:>2} {ms1:>12.5g} {ms2:>12.5g} {f'[{lo:g},{hi:g}]':>16} "
              f"{S0:>10.6g} {(S0*ms if S0 else 0):>8.3f}")

    out = root / "cascade" / "sink_s0.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.ascontiguousarray(s0))
    print(f"\nwrote {out}  (S_0 per layer; layer0=0 no-op, sink in-basin)")


if __name__ == "__main__":
    main()

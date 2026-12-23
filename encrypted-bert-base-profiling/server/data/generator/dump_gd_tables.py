"""GD correction tables: per-layer, per-channel slot means (DC) of the two boot inputs.

The bootstrapping's sine step shrinks the slot mean of each ciphertext it refreshes,
so GD subtracts these means before BTS#1 and the LN2 u-bootstrap and adds them back
after (README, switch GD). This script measures them with the plaintext model (exact
softmax, GELU and LayerNorm on the folded weights) on the first 256 TRAINING samples
(server/data/<task>/cascade_calib, from dump_calib_fixture.py) and writes

    bts1_dc_<task>.npy   [12, 768]   mean over batch and tokens of res_attn = X_a + attention
    ln2_dc_<task>.npy    [12, 768]   mean of u = x - mean_h(x), x = a1 + FFN

to server/data/gd_tables/. No validation sample is used.

    python3 server/data/generator/dump_gd_tables.py --task sst2

Runs on the CPU in float64 with 4 threads (NTHREADS), the setting the shipped tables
were made with; other thread counts can change the last bits.
"""
import argparse
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import LN_EPS  # noqa: E402

DT = torch.float64
B, S, H, NH, HD = 256, 128, 768, 12, 64
NAMES = ("W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_O", "b_O",
         "W_inter", "b_inter", "W_outer", "b_outer",
         "LN1_gamma", "LN1_beta", "LN2_gamma", "LN2_beta")


def load_layers(root, task):
    # the 12 layers of the folded bundle (dump_folded_12L.py), as eval_he_faithful.load_folded
    d = root / task / "folded_12L"
    return [{nm: torch.as_tensor(np.load(d / f"layer_{i}" / f"{nm}.npy"), dtype=DT) for nm in NAMES}
            for i in range(12)]


def tables(root, task):
    d = root / task / "cascade_calib"
    layers = load_layers(root, task)
    X_n = X_a = torch.as_tensor(np.load(d / "embedding.npy"), dtype=DT)
    km = torch.as_tensor(np.load(d / "mask.npy"), dtype=DT).reshape(B, 1, 1, S)
    bts1, ln2 = np.zeros((12, H)), np.zeros((12, H))
    with torch.no_grad():
        for i, w in enumerate(layers):
            denom = 64.0 if i == 2 else 32.0
            Q = (X_n @ w["W_Q"] + w["b_Q"]).reshape(B, S, NH, HD).permute(0, 2, 1, 3)
            K = (X_n @ w["W_K"] + w["b_K"]).reshape(B, S, NH, HD).permute(0, 2, 1, 3)
            V = (X_n @ w["W_V"] + w["b_V"]).reshape(B, S, NH, HD).permute(0, 2, 1, 3)
            sc = ((Q @ K.transpose(-1, -2)) * denom).masked_fill(km == 0, float("-inf"))
            P = torch.nan_to_num(torch.softmax(sc, dim=-1), nan=0.0)
            O = (P @ V).permute(0, 2, 1, 3).reshape(B, S, H) @ w["W_O"] + w["b_O"]
            res = X_a + O
            bts1[i] = res.mean(dim=(0, 1)).numpy()
            u1 = res - res.mean(-1, keepdim=True)
            n1 = u1 * torch.rsqrt((u1 * u1).mean(-1, keepdim=True) + LN_EPS)
            a1 = w["LN1_gamma"] * n1 + w["LN1_beta"]
            inter = (n1 @ w["W_inter"] + w["b_inter"] / 64.0) * 64.0
            x = a1 + torch.nn.functional.gelu(inter) @ w["W_outer"] + w["b_outer"]
            u = x - x.mean(-1, keepdim=True)
            ln2[i] = u.mean(dim=(0, 1)).numpy()
            n2 = u * torch.rsqrt((u * u).mean(-1, keepdim=True) + LN_EPS)
            X_n, X_a = n2, w["LN2_gamma"] * n2 + w["LN2_beta"]
            print(f"  layer {i:2d} done", flush=True)
    return bts1, ln2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["sst2", "qnli", "rte", "mrpc"])
    ap.add_argument("--data", help="data root holding <task>/folded_12L and <task>/cascade_calib "
                                   "(default: server/data)")
    ap.add_argument("--out", help="output directory (default: server/data/gd_tables)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "4")))
    root = pathlib.Path(a.data) if a.data else HERE.parent
    out = pathlib.Path(a.out) if a.out else HERE.parent / "gd_tables"
    out.mkdir(parents=True, exist_ok=True)
    bts1, ln2 = tables(root, a.task)
    np.save(out / f"bts1_dc_{a.task}.npy", bts1)
    np.save(out / f"ln2_dc_{a.task}.npy", ln2)
    print(f"wrote {out}/bts1_dc_{a.task}.npy and ln2_dc_{a.task}.npy")


if __name__ == "__main__":
    main()

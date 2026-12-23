"""Generate thor_gelu_p{1,2}_coeffs.npy from the C++ source of truth.

`eval_he_faithful.py` (imported by the cascade fixture/calib scripts) loads
    server/data/bert_base/layer0/weights/thor_gelu_p1_coeffs.npy  (16, low→high)
    server/data/bert_base/layer0/weights/thor_gelu_p2_coeffs.npy  (32, low→high, 0.5 baked)
at module import, but no script used to *write* them (`gen_gelu_coeffs.py` only
emits the C++ constexpr tables). On a fresh clone the .npy are missing and every
fixture dump dies at import — found on the A100 clean-room run
(docs/A100-SXM4/2026-07-08/PERF_ABLATIONS_B.md §1a).

The git-tracked source of truth is
    obelisk/server/1_blocks/gelu/include/gelu_coeffs.cuh
(kGeluP1Coeffs / kGeluP2Coeffs, monomial low→high — the exact tables the
deployed HE block compiles in). This script parses that header and saves the
two arrays, so plaintext refs and the HE block stay byte-exact by construction.
"""
import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
HEADER = REPO / "server/1_blocks/gelu/include/gelu_coeffs.cuh"
OUT_DIR = REPO / "server/data/bert_base/layer0/weights"

EXPECTED = {"kGeluP1Coeffs": 16, "kGeluP2Coeffs": 32}
OUT_NAME = {"kGeluP1Coeffs": "thor_gelu_p1_coeffs.npy",
            "kGeluP2Coeffs": "thor_gelu_p2_coeffs.npy"}


def parse_array(text: str, name: str) -> np.ndarray:
    m = re.search(rf"{name}\[[^\]]*\]\s*=\s*\{{(.*?)\}};", text, re.DOTALL)
    if m is None:
        raise SystemExit(f"{HEADER}: array {name} not found")
    vals = [float(t) for t in re.findall(r"[+-]?\d+\.\d+e[+-]\d+", m.group(1))]
    if len(vals) != EXPECTED[name]:
        raise SystemExit(f"{name}: parsed {len(vals)} coeffs, expected {EXPECTED[name]}")
    return np.asarray(vals, dtype=np.float64)


def main():
    text = HEADER.read_text()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("kGeluP1Coeffs", "kGeluP2Coeffs"):
        arr = parse_array(text, name)
        out = OUT_DIR / OUT_NAME[name]
        np.save(out, arr)
        print(f"saved {out}  ({arr.size} coeffs, |max|={np.abs(arr).max():.4g})")


if __name__ == "__main__":
    main()

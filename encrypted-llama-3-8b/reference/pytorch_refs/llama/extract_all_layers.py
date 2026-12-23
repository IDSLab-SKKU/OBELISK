"""Extract ALL decoder-layer weights (float64, [in,out]) for the full 32-layer
Llama-3-8B HE cascade, in ONE model load, plus the HF reference hidden states for
the float64-chain cross-check.

Deliverable 1 (all-layer weight extraction) + the HF cross-check reference used by
dump_cascade_reference.py (deliverable 2). Generalizes extract_layer0.py to loop
layers 0..N-1.

Writes, for each layer N:
  reference/data/<dir>/layerN/weights/{W_q,W_k,W_v,W_o,W_gate,W_up,W_down,
      rms_in_gamma,rms_post_gamma,rope_inv_freq}.npy + config.json
  reference/data/<dir>/layerN/weights/{rope_cos,rope_sin}.npy   (layer-agnostic
      rotary tables [HD/2, seq], copied from layer0 so every layer dir is
      self-contained for the cascade harness)

Plus (cascade-level, model-loaded once):
  reference/data/<dir>/layer0/inputs/llama_embed.npy   (regenerated == committed)
  reference/data/<dir>/cascade/input_ids.npy           [seq] token ids
  reference/data/<dir>/cascade/hf_hidden_states.npy    [N+1, seq, H] float64,
      HF output_hidden_states in float32 (tight guard vs the float64 reference)

layer0 weights are re-extracted and asserted byte-identical to the committed
fixtures before writing (proves "extend, don't break").

Run: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 python \
     reference/pytorch_refs/llama/extract_all_layers.py
"""
import json
import os
import pathlib
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _llama_common as L

SEQ = 128
TEXT = ("The history of computing began long before the modern computer. "
        "Ancient civilizations used tools such as the abacus to perform "
        "arithmetic, and over centuries mechanical calculators emerged that "
        "could add, subtract, and eventually multiply numbers automatically.")

DATA_DIR = os.environ.get("OBELISK_LLAMA_DATA_DIR", "llama")
ROOT = pathlib.Path(__file__).resolve().parents[2] / f"data/{DATA_DIR}"

WEIGHT_NAMES = ("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down",
                "rms_in_gamma", "rms_post_gamma", "rope_inv_freq")


def main():
    torch.manual_seed(0)
    # float32 load: bf16->float32 is exact (bf16 subset of float32), so extract_weights'
    # float64 output is byte-identical to a bf16 load, while the HF hidden-state forward
    # runs in float32 for a tighter cross-check than native bf16.
    embed, model, tok = L.load_full(dtype=torch.float32)
    layers = model.model.layers
    n_layers = len(layers)
    print(f"model={L.MODEL}  n_layers={n_layers}  hidden={L.HIDDEN}")

    # ── input embedding (== dump_input.py, right-eos-pad to SEQ) ────────────────
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    ids = tok(TEXT, return_tensors="pt", truncation=True, max_length=SEQ,
              padding="max_length")["input_ids"]
    assert ids.shape[1] == SEQ, f"got seq {ids.shape[1]}, want {SEQ}"
    with torch.no_grad():
        emb = embed(ids).to(L.DT)[0].cpu().numpy().astype(np.float64)     # [SEQ, H]

    (ROOT / "layer0/inputs").mkdir(parents=True, exist_ok=True)
    embed_p = ROOT / "layer0/inputs/llama_embed.npy"
    if embed_p.exists():
        committed = np.load(embed_p)
        assert np.array_equal(committed, emb), \
            "regenerated llama_embed != committed (would break layer0)"
        print("[embed] regenerated == committed llama_embed.npy (byte-identical)")
    np.save(embed_p, np.ascontiguousarray(emb))

    casc = ROOT / "cascade"
    casc.mkdir(parents=True, exist_ok=True)
    np.save(casc / "input_ids.npy", ids[0].cpu().numpy().astype(np.int64))

    # ── HF reference hidden states (float32 forward, pure causal, no pad mask) ──
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states                                    # tuple len n_layers+1
    assert len(hs) == n_layers + 1, (len(hs), n_layers)
    hs_np = np.stack([h[0].to(torch.float64).cpu().numpy() for h in hs]).astype(np.float64)
    np.save(casc / "hf_hidden_states.npy", np.ascontiguousarray(hs_np))    # [N+1,SEQ,H]
    print(f"[hf] saved hf_hidden_states.npy {hs_np.shape} (float32 forward -> float64)")
    assert np.array_equal(hs[0][0].to(torch.float64).cpu().numpy(), emb), \
        "hidden_states[0] != embedding (HF input mismatch)"

    cfg = dict(hidden=L.HIDDEN, n_heads=L.N_HEADS, n_kv_heads=L.N_KV_HEADS,
               head_dim=L.HEAD_DIM, intermediate=L.INTERMEDIATE,
               rms_eps=L.RMS_EPS, rope_theta=L.ROPE_THETA,
               rope_scaling=L.ROPE_SCALING, model=L.MODEL, n_layers=n_layers)
    cfg_json = json.dumps(cfg, indent=2)

    # rope tables are layer-agnostic; source from committed layer0 (C++-loadable [HD/2,seq]).
    rope_cos_src = ROOT / "layer0/weights/rope_cos.npy"
    rope_sin_src = ROOT / "layer0/weights/rope_sin.npy"
    have_rope = rope_cos_src.exists() and rope_sin_src.exists()
    if not have_rope:
        print("[rope] WARN: layer0 rope_cos/sin not found; run dump_rope_io.py first "
              "(per-layer copies skipped).")

    # ── per-layer weight extraction ────────────────────────────────────────────
    for l in range(n_layers):
        w = L.extract_weights(layers[l])
        wdir = ROOT / f"layer{l}/weights"
        wdir.mkdir(parents=True, exist_ok=True)
        for nm in WEIGHT_NAMES:
            arr = np.ascontiguousarray(w[nm].astype(np.float64))
            path = wdir / f"{nm}.npy"
            if l == 0 and path.exists():
                committed = np.load(path)
                assert np.array_equal(committed, arr), \
                    f"layer0 {nm} regenerated != committed (would break layer0)"
            np.save(path, arr)
        (wdir / "config.json").write_text(cfg_json)
        if have_rope and (wdir / "rope_cos.npy").resolve() != rope_cos_src.resolve():
            shutil.copyfile(rope_cos_src, wdir / "rope_cos.npy")
            shutil.copyfile(rope_sin_src, wdir / "rope_sin.npy")
        if l == 0 or l == n_layers - 1 or (l + 1) % 8 == 0:
            print(f"[layer {l:2d}] wrote {len(WEIGHT_NAMES)} weights + config"
                  + ("+rope" if have_rope else ""))

    print(f"\nDONE: extracted {n_layers} layers -> {ROOT}/layer0..{n_layers-1}/weights/")
    print(f"      cascade refs -> {casc}/(input_ids, hf_hidden_states).npy")


if __name__ == "__main__":
    main()

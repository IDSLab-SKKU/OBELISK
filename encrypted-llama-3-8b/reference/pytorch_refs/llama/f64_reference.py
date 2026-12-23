#!/usr/bin/env python3
"""LLaMA-3-8B float64 plaintext reference for an HE batch dir: the reference that scoring uses.

The batch dirs from dump_glue.py come from the bf16 model, and their pred / head_logits / plaintext accuracy apply the
final RMSNorm a second time to hidden_states[-1], which transformers already returns AFTER model.norm (cos(norm(HE
layer-31 output), hidden_lasttok[:,32]) = 0.99988 vs 0.9914 without the norm). That changes RTE/MRPC/ARC predictions,
not SST-2, so those files serve only the in-run sanity line. HE runs are unaffected: the harness normalizes its own
pre-norm output once.

This script runs the same input_ids in float64 on the CPU and writes, next to the batch's own files:
  f64/hidden_lasttok_pre.npy  [B, 33, H]  index l = input of layer l (index 32 = layer-31 output BEFORE the final norm,
                                         i.e. what the HE run outputs and the harness compares)
  f64/logits.npy               [B, K]     lm_head rows of the task labels on the final-normed last token (single norm)
  f64/pred.npy, f64/meta.json   plaintext float64 predictions and accuracy over n_valid
Usage: f64_reference.py <batch dir> [<batch dir> ...]   (env THREADS, default 24; CHUNK prompts per forward, default 16)
"""
import json, os, pathlib, sys, time
import numpy as np, torch
from transformers import AutoModelForCausalLM

MODEL = os.environ.get("OBELISK_LLAMA_MODEL", "NousResearch/Meta-Llama-3-8B")
torch.set_num_threads(int(os.environ.get("THREADS", "24")))
CHUNK = int(os.environ.get("CHUNK", "16"))

def main():
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float64).eval()
    NL, H = model.config.num_hidden_layers, model.config.hidden_size
    eps = float(model.config.rms_norm_eps)
    print(f"[f64-ref] model loaded in {time.time()-t0:.0f} s", flush=True)
    pre_norm = {}
    model.model.norm.register_forward_hook(lambda m, inp, out: pre_norm.__setitem__("x", inp[0].detach()))
    for d in map(pathlib.Path, sys.argv[1:]):
        t1 = time.time()
        ids = np.load(d / "input_ids.npy"); sl = np.load(d / "seq_len.npy") if (d / "seq_len.npy").exists() \
            else np.load(d / "seq_len_f64.npy").astype(np.int64)
        lab = np.load(d / "labels.npy") if (d / "labels.npy").exists() else np.load(d / "labels_f64.npy").astype(np.int64)
        W = np.load(d / "head/W_head.npy")                      # [H, K] float64 rows of the label tokens
        meta = json.load(open(d / "meta.json")) if (d / "meta.json").exists() else {}
        nv = int(meta.get("n_valid", len(ids)))
        B, SEQ = ids.shape
        am = (np.arange(SEQ)[None, :] < sl[:, None]).astype(np.int64)
        hid = np.zeros((B, NL + 1, H)); logits = np.zeros((B, W.shape[1]))
        Wt = torch.from_numpy(np.ascontiguousarray(W))
        for b0 in range(0, B, CHUNK):
            b1 = min(B, b0 + CHUNK)
            with torch.no_grad():
                out = model.model(input_ids=torch.tensor(ids[b0:b1]), attention_mask=torch.tensor(am[b0:b1]),
                                  output_hidden_states=True)
            hs = out.hidden_states                                # NL+1 tensors; the last one is AFTER model.norm
            last = torch.tensor(sl[b0:b1] - 1)
            rows = torch.arange(b1 - b0)
            for li in range(NL):
                hid[b0:b1, li] = hs[li][rows, last].numpy()
            hid[b0:b1, NL] = pre_norm["x"][rows, last].numpy()       # layer-31 output before the final norm
            post = hs[NL][rows, last]                                 # = model.norm(pre) (single norm)
            logits[b0:b1] = (post @ Wt).numpy()
        pred = logits.argmax(1)
        acc = int((pred[:nv] == lab[:nv]).sum())
        o = d / "f64"; o.mkdir(exist_ok=True)
        np.save(o / "hidden_lasttok_pre.npy", hid); np.save(o / "logits.npy", logits); np.save(o / "pred.npy", pred)
        old = np.load(d / "pred.npy") if (d / "pred.npy").exists() else None
        info = {"model": MODEL, "dtype": "float64", "n_valid": nv, "correct": acc, "acc": acc / nv,
                "same_as_bf16_doublenorm_pred": int((old[:nv] == pred[:nv]).sum()) if old is not None else None,
                "seconds": round(time.time() - t1, 1), "note": "logits = lm_head label rows on model.norm(last token), single norm"}
        json.dump(info, open(o / "meta.json", "w"), indent=1)
        print(f"[f64-ref] {d.name}: float64 plaintext {acc}/{nv} = {acc/nv*100:.2f}%  (same as old bf16 pred "
              f"{info['same_as_bf16_doublenorm_pred']}/{nv})  {info['seconds']} s", flush=True)

if __name__ == "__main__":
    main()

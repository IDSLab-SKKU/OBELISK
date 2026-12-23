#!/usr/bin/env python3
"""LLaMA-3-8B GLUE fixtures for the OBELISK HE harness (SST-2, RTE, MRPC, ARC-Easy).

Prompt protocol:
  sst2  2-shot, prefix = first TRAIN example with label 1 then with label 0 (indices 2, 0), "Review: {s}\\nSentiment:"
        -> " negative" 8389 / " positive" 6928
  rte   0-shot "{s1}\\nQuestion: {s2} True or False?\\nAnswer:" -> " True" 3082 (label 0) / " False" 3641
  Prompts over 128 tokens (BOS included): cut the END of the field with the most tokens by exactly the excess.
  Right-padded with EOS 128001. Batch k = validation indices 256k..256k+255; a short last batch repeats its own rows
  and is scored on the real ones (meta.json n_valid).
Per batch, writes the files run_llama_sst2_check reads (OBELISK_LLAMA_DATA_DIR): embed, hidden_lasttok, sink_ref,
seq_len(_f64), labels(_f64), head/W_head [4096,2] (the task's two label rows), head/final_norm_gamma, pred,
head_logits, input_ids, meta.json.

  python reference/pytorch_refs/llama/dump_glue.py --task rte --batch 0 --out data/llama_glue        # one batch
  python reference/pytorch_refs/llama/dump_glue.py --train --task rte --n 768 --out data/llama_glue  # TRAIN prompts (embed only)
"""
import argparse, json, os, pathlib
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL = os.environ.get("OBELISK_LLAMA_MODEL", "NousResearch/Meta-Llama-3-8B")
SEQ, BATCH, PAD_EOS, CHUNK = 128, 256, 128001, 32

def _s(x): return x.strip()
TASKS = {
    "sst2": {"fields": ("sentence",), "words": (" negative", " positive"), "ids": (8389, 6928),
             "template": lambda e: f"Review: {_s(e['sentence'])}\nSentiment:"},
    "mrpc": {"fields": ("sentence1", "sentence2"), "words": (" no", " yes"), "ids": (912, 10035),
             "template": lambda e: (f"Sentence 1: {_s(e['sentence1'])}\nSentence 2: {_s(e['sentence2'])}\n"
                                    "Question: Do both sentences mean the same thing?\nAnswer:")},
    "rte": {"fields": ("sentence1", "sentence2"), "words": (" True", " False"), "ids": (3082, 3641),
            "template": lambda e: f"{_s(e['sentence1'])}\nQuestion: {_s(e['sentence2'])} True or False?\nAnswer:"},
    "arc_easy": {"fields": ("question", "c0", "c1", "c2", "c3"), "words": (" A", " B", " C", " D"), "ids": (362, 426, 356, 423),
                 "template": lambda e: (f"Question: {_s(e['question'])}\nA. {_s(e['c0'])}\nB. {_s(e['c1'])}\n"
                                        f"C. {_s(e['c2'])}\nD. {_s(e['c3'])}\nAnswer:")},
}
SHOTS = {"sst2": 2, "mrpc": 0, "rte": 0, "arc_easy": 0}

def load_task(task):
    """(train, validation split). ARC-Easy: allenai/ai2_arc ARC-Easy validation split (the full
    validation set, as for the GLUE tasks), 4-choice items only (567 of 570), in dataset order."""
    if task != "arc_easy":
        ds = load_dataset("nyu-mll/glue", task); return ds["train"], ds["validation"]
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy")
    def flat(split):
        out = []
        for e in split:
            ch = e["choices"]
            if len(ch["text"]) != 4: continue
            out.append({"question": e["question"], "c0": ch["text"][0], "c1": ch["text"][1], "c2": ch["text"][2],
                        "c3": ch["text"][3], "label": ch["label"].index(e["answerKey"]), "id": e["id"]})
        return out
    return flat(ds["train"]), flat(ds["validation"])

class _Rows(list):
    def select(self, idx): return _Rows(self[i] for i in idx)
    def __getitem__(self, k):
        if isinstance(k, str): return [r[k] for r in self]
        return list.__getitem__(self, k)

def rows(ds, task):
    if isinstance(ds, list): return [dict(r) for r in ds]
    cols = {f: ds[f] for f in TASKS[task]["fields"]}; lab = ds["label"]
    return [dict({f: cols[f][i] for f in cols}, label=int(lab[i])) for i in range(len(lab))]

def prefix(task, train):
    if SHOTS[task] == 0: return "", []
    labels = np.array(train["label"]); picked = [int(np.nonzero(labels == lab)[0][0]) for lab in (1, 0)]
    R = rows(train.select(picked), task)
    return "".join(TASKS[task]["template"](r) + TASKS[task]["words"][r["label"]] + "\n\n" for r in R), picked

def fit(tok, task, e, pre):
    fields = TASKS[task]["fields"]; e = {f: _s(e[f]) for f in fields}; tmpl = TASKS[task]["template"]
    text = pre + tmpl(e); n = len(tok(text, add_special_tokens=True).input_ids)
    if n <= SEQ: return text, None
    n0 = n
    while n > SEQ:
        toks = {f: tok(e[f], add_special_tokens=False).input_ids for f in fields}
        f = max(fields, key=lambda k: (len(toks[k]), -fields.index(k)))
        keep = max(1, len(toks[f]) - (n - SEQ))
        e[f] = _s(tok.decode(toks[f][:keep])); text = pre + tmpl(e)
        n = len(tok(text, add_special_tokens=True).input_ids)
    return text, {"tokens_before": n0, "tokens_after": n}

def encode(tok, texts):
    enc = tok(texts, add_special_tokens=True)["input_ids"]
    sl = np.array([len(t) for t in enc], dtype=np.int64); assert sl.max() <= SEQ, sl.max()
    ids = np.full((len(enc), SEQ), PAD_EOS, dtype=np.int64); am = np.zeros_like(ids)
    for i, t in enumerate(enc): ids[i, :len(t)] = t; am[i, :len(t)] = 1
    return ids, sl, am

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS)); ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first LIMIT validation examples")
    ap.add_argument("--train", action="store_true"); ap.add_argument("--n", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--truncation-only", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    for w, i in zip(TASKS[a.task]["words"], TASKS[a.task]["ids"]):
        assert tok(w, add_special_tokens=False).input_ids == [i], (w, i)
    tr, val = load_task(a.task)
    if isinstance(tr, list): tr, val = _Rows(tr), _Rows(val)
    pre, pidx = prefix(a.task, tr)
    if a.train:   # TRAIN prompts for calibration: seeded permutation without the prefix examples, embeddings only
        rng = np.random.default_rng(a.seed)
        pool = np.array([i for i in range(len(tr)) if i not in pidx])
        picked = [int(i) for i in rng.permutation(pool)[:a.n]]
        R = rows(tr.select(picked), a.task); texts, nt = [], 0
        for e in R:
            t, r = fit(tok, a.task, e, pre); texts.append(t); nt += r is not None
        ids, sl, _ = encode(tok, texts)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
        emb = model.model.embed_tokens.weight.detach()
        out = pathlib.Path(a.out) / f"{a.task}_train"; out.mkdir(parents=True, exist_ok=True)
        lab = np.array([e["label"] for e in R], dtype=np.int64)
        for k in range(a.n // BATCH):
            sl_k = slice(k * BATCH, (k + 1) * BATCH)
            x = emb[torch.tensor(ids[sl_k])].to(torch.float64).numpy()
            np.save(out / f"embed_b{k}.npy", np.ascontiguousarray(x)); np.save(out / f"seq_len_b{k}.npy", sl[sl_k])
            np.save(out / f"labels_b{k}.npy", lab[sl_k])
        (out / "meta.json").write_text(json.dumps({"model": MODEL, "task": a.task, "seed": a.seed, "picked": picked,
            "prefix_idx": pidx, "truncated": nt, "protocol": "obelisk-llama-prompts-v1"}, indent=1))
        print(f"[glue-train] {a.task}: {a.n} prompts, {nt} truncated, max len {sl.max()} -> {out}"); return
    if a.truncation_only:   # every validation item: which prompts the 128-token rule cuts (no model needed)
        allr = rows(val, a.task); cut = {}
        for i, e in enumerate(allr):
            _, r = fit(tok, a.task, e, pre)
            if r is not None: cut[i] = dict(r, id=e.get("id", i))
        pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
        f = pathlib.Path(a.out) / f"{a.task}_truncation.json"
        f.write_text(json.dumps({"task": a.task, "n": len(allr), "n_truncated": len(cut), "truncated": cut}, indent=1))
        print(f"[glue-trunc] {a.task}: {len(cut)}/{len(allr)} truncated -> {f}"); return
    N = len(val) if a.limit <= 0 else min(a.limit, len(val))
    idx = list(range(a.batch * BATCH, min((a.batch + 1) * BATCH, N))); n_valid = len(idx)
    assert n_valid > 0, "empty batch"
    R = rows(val.select(idx), a.task); texts, trunc = [], {}
    for i, e in zip(idx, R):
        t, r = fit(tok, a.task, e, pre); texts.append(t)
        if r is not None: trunc[i] = r
    fill = [k % n_valid for k in range(BATCH)]            # a short last batch repeats its own rows
    texts = [texts[k] for k in fill]; labels = np.array([R[k]["label"] for k in fill], dtype=np.int64)
    ids, sl, am = encode(tok, texts)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    H, NL = model.config.hidden_size, model.config.num_hidden_layers
    W_head = model.lm_head.weight.detach().to(torch.float64).cpu().numpy()[list(TASKS[a.task]["ids"]), :].T.copy()
    gamma = model.model.norm.weight.detach().to(torch.float64).cpu().numpy()
    embed = np.zeros((BATCH, SEQ, H)); hid = np.zeros((BATCH, NL + 1, H)); sink = np.zeros((NL + 1, H))
    for b0 in range(0, BATCH, CHUNK):
        b1 = b0 + CHUNK
        with torch.no_grad():
            hs = model(input_ids=torch.tensor(ids[b0:b1], device=a.device), attention_mask=torch.tensor(am[b0:b1], device=a.device),
                       output_hidden_states=True).hidden_states
        for li, h in enumerate(hs):
            hc = h.to(torch.float64).cpu().numpy()
            if li == 0: embed[b0:b1] = hc
            for j in range(b1 - b0): hid[b0 + j, li] = hc[j, sl[b0 + j] - 1]
            if b0 == 0: sink[li] = hc[0, 0]
    xl = hid[:, NL, :]; xn = xl / np.sqrt((xl * xl).mean(-1, keepdims=True) + float(model.config.rms_norm_eps)) * gamma
    logits = xn @ W_head; pred = logits.argmax(-1).astype(np.int64)
    acc = float((pred[:n_valid] == labels[:n_valid]).mean())
    out = pathlib.Path(a.out) / f"{a.task}_b{a.batch}"; (out / "head").mkdir(parents=True, exist_ok=True)
    for name, arr in [("input_ids", ids), ("seq_len", sl), ("labels", labels), ("seq_len_f64", sl.astype(np.float64)),
                      ("labels_f64", labels.astype(np.float64)), ("embed", embed), ("hidden_lasttok", hid),
                      ("sink_ref", sink), ("pred", pred), ("head_logits", logits)]:
        np.save(out / f"{name}.npy", np.ascontiguousarray(arr))
    np.save(out / "head/W_head.npy", np.ascontiguousarray(W_head)); np.save(out / "head/final_norm_gamma.npy", gamma)
    (out / "meta.json").write_text(json.dumps({"model": MODEL, "task": a.task, "batch": a.batch, "val_indices": idx,
        "n_valid": n_valid, "label_ids": list(TASKS[a.task]["ids"]), "shots": SHOTS[a.task], "prefix_idx": pidx,
        "truncated": trunc, "plaintext_correct": int((pred[:n_valid] == labels[:n_valid]).sum()), "plaintext_acc": acc,
        "majority_label_frac": float(max(np.mean(labels[:n_valid] == k) for k in range(len(TASKS[a.task]["ids"])))),
        "protocol": "obelisk-llama-prompts-v1"}, indent=1))
    print(f"[glue-ref] {a.task} b{a.batch}: n_valid {n_valid}, truncated {len(trunc)}, max len {sl.max()}, "
          f"plaintext {int((pred[:n_valid]==labels[:n_valid]).sum())}/{n_valid} = {acc*100:.2f}%  -> {out}")

if __name__ == "__main__":
    main()

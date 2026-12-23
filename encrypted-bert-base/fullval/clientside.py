#!/usr/bin/env python3
"""Client-side checks of fullval/fullval.py, run in the client's data root (numpy only).

    clientside.py layer <batch> <layer> <start> <n_real> [--keep]
        The divergence guard of run.sh on the decrypted layer output (non-finite, or max |n| >= 100),
        the probe accuracy of the head at this layer, and the layer's row of results_ct.csv. Deletes
        the decrypted .npy files afterwards unless --keep (layer 11's n is always kept for `preds`).
    clientside.py preds <batch> <start> <n_real> <out.tsv> <out_cls.npy>
        Per-example predictions from the decrypted layer-11 [CLS] with the client-side head and the
        divergence guard of score_cascade.py (non-finite, pooler pre-activation or logit above twice
        the training-split maximum = rejected, counted as wrong); with an encrypted head
        (head_logits_he.npy) its predictions too. Also the plaintext cascade reference.
    clientside.py rejected <batch> <start> <n_real> <out.tsv> <reason>
        The predictions file of a batch that stopped before layer 11: every input rejected.
    clientside.py fingerprint <batch>
        Hashes and summary statistics of a batch fixture (JSON), to verify it later or against another copy.
    clientside.py compare <a.npy> <b.npy>
        Largest absolute difference of two decrypted outputs (JSON).
    clientside.py skweight <secret_key.txt> [--n 65536] [--bits 51] [--count 15]
        The Hamming weight of the client's main secret, measured from its saved NTT-form key (JSON with
        the count only; no key material is printed). See cmd_skweight.

Paths are relative to the data root: server/data/<batch>/{cascade_ref,folded_12L,he_chain}, the guard
bounds server/data/guard_bounds.json and the labels fv_ref/labels_<task>.npy (plain64.py).
"""
import csv
import hashlib
import json
import pathlib
import sys

import numpy as np

DATA = pathlib.Path("server/data")
GUARD_FACTOR = 2.0       # score_cascade.py
DIVERGE_ABS = 100.0      # run.sh per-layer check


def base(batch):
    return batch.split("_b")[0]


def head_weights(batch):
    d = DATA / batch / "folded_12L"
    g = lambda n: np.load(d / f"{n}.npy").astype(np.float64)
    return g("pooler_W_folded"), g("pooler_b_folded"), g("classifier_W"), g("classifier_b")


def guard_bounds(task):
    g = json.loads((DATA / "guard_bounds.json").read_text())[task]
    return GUARD_FACTOR * g["max_abs_preact"], GUARD_FACTOR * g["max_abs_logit"]


def head(cls, W):
    Wp, bp, Wc, bc = W
    with np.errstate(all="ignore"):
        z = cls.astype(np.float64) @ Wp + bp
        lg = np.tanh(z) @ Wc + bc
    return z, lg


def labels(batch, start, n_real):
    lab = np.load(pathlib.Path("fv_ref") / f"labels_{base(batch)}.npy")
    return lab[start:start + n_real]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_layer(batch, layer, start, n_real, keep):
    chain = DATA / batch / "he_chain"
    p = chain / f"layer{layer}_he_n.npy"
    out = {"layer": layer}
    if not p.exists():
        out.update(status="MISSING")
    else:
        a = np.load(p)
        finite = bool(np.isfinite(a).all())
        m = float(np.nanmax(np.abs(a))) if np.isfinite(a).any() else float("nan")
        out.update(finite=finite, max_abs=m,
                   status="ok" if (finite and m < DIVERGE_ABS) else "DIVERGED")
        if finite:
            W = head_weights(batch)
            y = labels(batch, start, n_real)
            ref = np.load(DATA / batch / "cascade_ref" / f"layer{layer}_ref_n.npy", mmap_mode="r")
            pe = head(a[:n_real, 0, :], W)[1].argmax(-1)
            pr = head(np.asarray(ref[:n_real, 0, :]), W)[1].argmax(-1)
            out.update(probe_hits=int((pe == y).sum()), probe_hits_ref=int((pr == y).sum()),
                       probe_agree_ref=int((pe == pr).sum()), n=n_real)
        del a
    rc = chain / "results_ct.csv"
    if rc.exists():
        rows = [r for r in csv.DictReader(open(rc)) if r["layer"].strip() == str(layer)]
        if rows:
            out["results_ct"] = {k: float(v) for k, v in rows[-1].items() if k != "layer"}
    if not keep:
        for na in ("n", "a"):
            q = chain / f"layer{layer}_he_{na}.npy"
            if q.exists() and not (layer == 11 and na == "n"):
                q.unlink()
    print(json.dumps(out))


def cmd_preds(batch, start, n_real, out_tsv, out_cls):
    task = base(batch)
    chain = DATA / batch / "he_chain"
    W = head_weights(batch)
    zb, lb = guard_bounds(task)
    y = labels(batch, start, n_real)
    cls = np.load(chain / "layer11_he_n.npy", mmap_mode="r")[:n_real, 0, :].astype(np.float64)
    np.save(out_cls, cls)
    z, lg = head(cls, W)
    with np.errstate(invalid="ignore"):
        fin = np.isfinite(cls).all(-1)
        zmax = np.abs(z).max(-1)
        lmax = np.abs(lg).max(-1)
        ok = fin & (zmax <= zb) & (lmax <= lb)
    pred = np.where(ok, lg.argmax(-1), -1)
    reason = np.where(~fin, "nonfinite", np.where(zmax > zb, "preact", np.where(lmax > lb, "logit", "ok")))
    ref = np.load(DATA / batch / "cascade_ref" / "layer11_ref_n.npy", mmap_mode="r")[:n_real, 0, :]
    pref = head(np.asarray(ref), W)[1].argmax(-1)
    hp = chain / "head_logits_he.npy"
    hl = hpred = None
    if hp.exists():
        hl = np.load(hp)[:n_real, 0, :].astype(np.float64)
        with np.errstate(invalid="ignore"):
            hok = np.isfinite(hl).all(-1) & (np.abs(hl).max(-1) <= lb)
        hpred = np.where(hok, hl.argmax(-1), -1)
    cols = ["idx", "label", "pred", "guard", "logit0", "logit1", "max_abs_preact", "pred_plain_cascade"]
    if hpred is not None:
        cols += ["pred_enc_head", "enc_head_logit0", "enc_head_logit1"]
    with open(out_tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in range(n_real):
            row = [start + r, int(y[r]), int(pred[r]), str(reason[r]), f"{lg[r, 0]:.9g}", f"{lg[r, 1]:.9g}",
                   f"{zmax[r]:.6g}", int(pref[r])]
            if hpred is not None:
                row += [int(hpred[r]), f"{hl[r, 0]:.9g}", f"{hl[r, 1]:.9g}"]
            f.write("\t".join(map(str, row)) + "\n")
    s = {"n": n_real, "correct": int((pred == y).sum()), "rejected": int((pred < 0).sum()),
         "agree_plain_cascade": int((pred == pref).sum()), "plain_cascade_correct": int((pref == y).sum()),
         "max_preact_frac": float(np.nanmax(zmax) / zb), "max_logit_frac": float(np.nanmax(lmax) / lb)}
    if hpred is not None:
        s.update(enc_head_correct=int((hpred == y).sum()), enc_head_agree=int((hpred == pred).sum()))
    print(json.dumps(s))


def cmd_rejected(batch, start, n_real, out_tsv, reason):
    y = labels(batch, start, n_real)
    with open(out_tsv, "w") as f:
        f.write("idx\tlabel\tpred\tguard\tlogit0\tlogit1\tmax_abs_preact\tpred_plain_cascade\n")
        for r in range(n_real):
            f.write(f"{start + r}\t{int(y[r])}\t-1\t{reason}\tnan\tnan\tnan\t-1\n")
    print(json.dumps({"n": n_real, "correct": 0, "rejected": n_real, "reason": reason}))


def stats(p):
    a = np.load(p, mmap_mode="r")
    x = np.asarray(a, dtype=np.float64)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "sum": float(x.sum()),
            "sum_abs": float(np.abs(x).sum()), "sum_sq": float((x * x).sum())}


def cmd_fingerprint(batch):
    c = DATA / batch / "cascade_ref"
    out = {"batch": batch}
    for name in ("embedding", "mask", "labels_tail", "n_real"):
        p = c / f"{name}.npy"
        if p.exists():
            out[name] = {"sha256": sha256(p), **stats(p)}
    if (c / "n_real.npy").exists():
        out["n_real_value"] = int(np.load(c / "n_real.npy")[0])
    p = c / "layer11_ref_n.npy"
    if p.exists():
        out["layer11_ref_n"] = {"sha256": sha256(p), **stats(p)}
    out["ref_layers"] = sorted(int(q.name[5:].split("_")[0]) for q in c.glob("layer*_ref_n.npy"))
    print(json.dumps(out))


def cmd_compare(a, b):
    x, y = np.load(a), np.load(b)
    d = np.abs(x - y)
    print(json.dumps({"identical": bool(np.array_equal(x, y)), "max_abs_diff": float(d.max()),
                      "max_abs": float(np.abs(x).max())}))


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2; r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):      # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _ntt_cyclic(a, w, q):
    """A[k] = sum_j a[j] w^(jk) mod q, length a power of two (iterative radix 2)."""
    n = len(a); lg = n.bit_length() - 1
    a = [a[int(format(i, f"0{lg}b")[::-1], 2)] for i in range(n)]
    m = 1
    while m < n:
        wm = pow(w, n // (2 * m), q)
        tw = [1] * m
        for j in range(1, m):
            tw[j] = tw[j - 1] * wm % q
        for st in range(0, n, 2 * m):
            for j in range(m):
                u = a[st + j]; t = tw[j] * a[st + j + m] % q
                a[st + j] = (u + t) % q; a[st + j + m] = (u - t) % q
        m *= 2
    return a


def cmd_skweight(path, n=65536, bits=51, count=15):
    """The key file holds the secret's RNS limbs in NTT form, limb 0 (modulo q0) first. phantom picks
    q0 like SEAL's CoeffModulus::Create: the primes of one bit size are the largest ones = 1 mod 2N,
    and the first use of a size takes the smallest of them (here the 15th largest 51-bit prime), and
    its NTT evaluates at the powers of the minimal primitive 2N-th root. The inverse transform is
    tried for that prime first (then the other 51-bit candidates) and for natural and bit-reversed
    order; it is accepted only if every coefficient is 0 or +-1, which a wrong guess never gives."""
    v = []
    with open(path) as f:
        for _ in range(n):
            v.append(int(f.readline()))
    primes, x = [], (1 << bits) - 2 * n + 1
    while len(primes) < 20 and x > (1 << (bits - 1)):
        if _is_prime(x):
            primes.append(x)
        x -= 2 * n
    order = [count - 1] + [i for i in range(len(primes)) if i != count - 1]
    lg = n.bit_length() - 1
    for k in order:
        q = primes[k]
        if max(v) >= q:
            continue
        g = None
        for c in range(2, 1000):
            r = pow(c, (q - 1) // (2 * n), q)
            if pow(r, n, q) == q - 1:
                g = r; break
        g2, cur, psi = g * g % q, g, g
        for _ in range(n):                       # minimal primitive 2N-th root (SEAL convention)
            psi = min(psi, cur); cur = cur * g2 % q
        for name in ("bit-reversed", "natural"):
            vn = [v[int(format(i, f"0{lg}b")[::-1], 2)] for i in range(n)] if name == "bit-reversed" else v
            ipsi = pow(psi, q - 2, q); ninv = pow(n, q - 2, q)
            A = _ntt_cyclic(vn, ipsi * ipsi % q, q)
            s, t = [], ninv
            for kk in range(n):
                s.append(A[kk] * t % q); t = t * ipsi % q
            if all(c in (0, 1, q - 1) for c in s):
                hw = sum(c != 0 for c in s)
                print(json.dumps({"hamming_weight": hw, "ternary": True, "q0_bits": q.bit_length(),
                                  "q0_rank": k + 1, "ordering": name, "n": n}))
                return
    print(json.dumps({"hamming_weight": None, "ternary": False}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    c = a[0]
    if c == "layer":
        cmd_layer(a[1], int(a[2]), int(a[3]), int(a[4]), "--keep" in a)
    elif c == "preds":
        cmd_preds(a[1], int(a[2]), int(a[3]), a[4], a[5])
    elif c == "rejected":
        cmd_rejected(a[1], int(a[2]), int(a[3]), a[4], a[5])
    elif c == "fingerprint":
        cmd_fingerprint(a[1])
    elif c == "compare":
        cmd_compare(a[1], a[2])
    elif c == "skweight":
        cmd_skweight(a[1])
    else:
        raise SystemExit(__doc__)

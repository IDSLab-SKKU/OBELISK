#!/usr/bin/env python3
"""Drop a saved ciphertext tensor to its lowest RNS limbs before it is sent back to the client.

    python3 fullval/ctdrop.py <in.ctbin> <out.ctbin> <keep>

A layer's output (768 ciphertexts at 15 limbs, 12.1 GB) is what the client decrypts. In RNS form a
CKKS ciphertext modulo q_0...q_l holds one residue polynomial per prime; keeping the first <keep>
residues of both polynomials is the modulus switch to level <keep>-1 that phantom's
mod_switch_to_next performs one prime at a time (the encrypted head's --bert-head does the same
before it runs). The scale is unchanged, and decryption gives the same values as long as the
scaled message fits the remaining modulus: with keep = 2 that is q_0 q_1 (51 + 46 bits) against the
scale 2^46, so values up to about 2^50 decrypt unchanged, while the guard already rejects 100. The
output is 2/15 of the input (1.6 GB), which is what crosses the network.

File format (client/src/ct_io.cu): magic "OBELCT01", u32 version, u32 count, then per ciphertext a
64-byte header (chain_index, size, coeff_modulus_size, poly_modulus_degree, scale, noise_scale_deg,
correction_factor, is_ntt_form, is_asymmetric) and size x coeff_modulus_size x N u64 words, poly-major.
A context's chain index plus its number of primes is constant, so dropping d primes adds d to it.

Standard library only (no numpy), so it runs on any worker. Prints one JSON line.
"""
import json
import os
import struct
import sys
import time

MAGIC = b"OBELCT01"
HDR = struct.Struct("<QQQQdQQBB6x")
assert HDR.size == 64


def drop(src, dst, keep):
    t0 = time.time()
    tmp = dst + ".part"
    n_in = os.path.getsize(src)
    with open(src, "rb") as f, open(tmp, "wb") as g:
        magic = f.read(8)
        if magic != MAGIC:
            raise SystemExit(f"{src}: bad magic {magic!r}")
        version, count = struct.unpack("<II", f.read(8))
        if version != 1:
            raise SystemExit(f"{src}: unsupported version {version}")
        g.write(magic + struct.pack("<II", version, count))
        cms_in = None
        for i in range(count):
            h = list(HDR.unpack(f.read(64)))
            chain, size, cms, n = h[0], h[1], h[2], h[3]
            if cms_in is None:
                cms_in = cms
            if keep > cms:
                raise SystemExit(f"{src}: ciphertext {i} has {cms} limbs, cannot keep {keep}")
            h[0] = chain + (cms - keep)
            h[2] = keep
            g.write(HDR.pack(*h))
            limb = n * 8
            for _ in range(size):
                g.write(f.read(keep * limb))
                f.seek((cms - keep) * limb, os.SEEK_CUR)
        if f.read(1):
            raise SystemExit(f"{src}: trailing bytes after {count} ciphertexts")
        g.flush()
        os.fsync(g.fileno())
    os.replace(tmp, dst)
    print(json.dumps({"count": count, "limbs_in": cms_in, "limbs_out": keep, "bytes_in": n_in,
                      "bytes_out": os.path.getsize(dst), "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    drop(sys.argv[1], sys.argv[2], int(sys.argv[3]))

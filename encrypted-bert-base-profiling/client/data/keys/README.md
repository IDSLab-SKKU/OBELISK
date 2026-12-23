# Key flow

The client alone holds the secret key. It generates the secret key once,
writes every evaluation key the server needs to files, and the server loads
those files; no server process generates, loads or reloads a secret key
(`CkksContext::Role::server`: `secret_key()` aborts there).

```
[client — once per task]  ./build/bin/obelisk --bert-keygen --task t
  - secret key s            -> server/data/<t>/he_chain/keys/secret_key.txt   (client only;
                               Hamming weight 4096 with SSE=1, 192 without)
  - evaluation keys         -> server/data/<t>/he_chain/eval_keys/
      relin.key             relinearization
      galois.key            the Galois elements and their rotation keys (the
                            bootstrap set; it also serves every rotation of the
                            12 layers)
      sse_to_sparse.key     SSE=1 only: s -> s' (a fresh sparse secret of Hamming
                            weight 64, drawn here and discarded), rows q0 and P only
      sse_to_dense.key      SSE=1 only: s' -> s
      manifest.txt          "sse 0|1" and the file sizes
  No public key is written: the server encrypts nothing. Public constants (the
  numerator 1 of the softmax inverse) enter as plaintexts.

[client — once per batch]  --bert-encrypt-input: layer-0 input -> he_chain/ct/input_{n,a}.ctbin

[server — one process per layer]  --bert-step i
  CkksContext ctx(default_preset(), CkksContext::Role::server);   // no secret key
  ctx.load_eval_keys(".../eval_keys", kRelin | kGalois | kSse);
  // inputs come from ct_io::load_tensor(*.ctbin) — no key involved

[client — after every layer]  --bert-decrypt-layer i: decrypt, divergence guard, cosine
```

With the deployed 29 Galois keys at α = 5 the evaluation keys take about 7 GiB;
each server process reads them from disk (the page cache after the first layer)
instead of deriving them.

## Rules for server-side code (enforced by review)

- Never call `secret_key()` or `public_key()` on an encrypted compute path; in a
  server-role process both abort with a message. A constant goes in as a
  plaintext (`add_plain`, `multiply_plain` at the ciphertext's level and scale).
- Request `galois_key(steps)` **once**, with every rotation step the pipeline
  will use. Calling it again with a different step set throws — re-keying is
  not supported. In the server role the loaded key set is returned.
- Single-process tests and harness checks under `server/test/` run in the
  client role and derive their evaluation keys lazily from their own secret key.

The key files and `*.ctbin` are git-ignored: reproducible, and keys must never be
committed.

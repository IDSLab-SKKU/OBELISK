# Block: `moai_gelu` — MOAI gelu_v2 (inherited baseline, MOAI row)

Source: MOAI_GPU `src/include/source/non_linear_func/gelu_other.cuh::gelu_v2`, called by
`src/include/test/test_single_layer.cuh` l.1028 on the FC1 output. Selected in the inherited
schedule by `OBELISK_INHERITED=1 OBELISK_INH_GELU=moai` (`3_models/bert/src/fused_layer.cu`).

## Operation

Element-wise on every ciphertext of a column-packed Tensor:

```
P(x) = Σ_{k=0..24} c_k x^k        c = gelu_other.cuh l.24–29 (high → low), verbatim
t    = 0.1·x                      (s₀ = 0.1)
P(x) = Σ_{k=1..24} (c_k·10^k)·t^k + c_0
```

`P` is MOAI's direct degree-24 fit to GELU. It is not GELU outside MOAI's range: on [−20, 10] it is
off GELU by up to 3.95 (near −20), 0.146 on [−15, 10], 0.034 on [−5, 5].

## Evaluation (same order and count as gelu_v2)

| step | MOAI lines | ct·ct | relin | rescale | pmul | add | L after (L_in = 9) |
|---|---|---:|---:|---:|---:|---:|---:|
| t = x·(s₀/in_scale) | 32–38 | 0 | 0 | 1 | 1 | 0 | 8 |
| t², t⁴, t⁸, t¹⁶ (square = copy + multiply) | 49–64 | 4 | 4 | 4 | 0 | 0 | 7, 6, 5, 4 |
| t³ t⁵ t⁹ t¹⁷ (t·t^i, t switched down in place) | 68–76 | 4 | 4 | 4 | 0 | 0 | ≥ 3 |
| t⁶ t¹⁰ t¹⁸ / t⁷ t¹¹ t¹⁹ | 78–96 | 6 | 6 | 6 | 0 | 0 | ≥ 3 |
| t¹² t²⁰ / t¹³ t²¹ / t¹⁴ t²² / t¹⁵ t²³ | 98–133 | 8 | 8 | 8 | 0 | 0 | ≥ 3 |
| t²⁴ = t⁸·t¹⁶ | 135–139 | 1 | 1 | 1 | 0 | 0 | 3 |
| Σ_{k=1..24} coeff·t^k (switch to t²⁴'s level, pmul, rescale, add) | 159–217 | 0 | 0 | 24 | 24 | 23 | 2 |
| + c₀ | 221–224 | 0 | 0 | 0 | 0 | 1 (plain) | 2 |
| **total** | | **23** | **23** | **48** | **25** | 23 + 1 | **7 levels** |

No rotations. Input L ≥ 8 (checked); output L = L_in − 7 at the canonical scale.

## Inputs / outputs

- `input`: Tensor of ciphertexts at one level holding `in_scale·x`. The inherited path passes the
  folded_12L FC1 output (`W_inter`, `b_inter` carry ×1/64 for THOR's GELU), so `in_scale = 1/64`,
  at L = 9 (FFN plan: BTS 21 → mod-switch 10 → FC1 9 → GELU 2 → FC2 1, MOAI's plan).
- `out_scale`: returns `out_scale·P(x)`; folded into the 25 coefficients. The inherited path passes
  `1/OBELISK_INH_FFN_PRESCALE` (the prescale of the bootstrap after the FFN residual).

## Scale

MOAI encodes each coefficient at `x_n[k].scale()` and then overwrites the rescaled scale with the
canonical one (`x_n[i].scale() = scale`). On this chain the 46-bit primes are off 2^46 by
4.8e-8–6.5e-7, so every term keeps a slightly different factor and the terms (up to ~1e9 at
x = −20) stop cancelling: in float64 emulation with the real primes the overwrite leaves
max |e| = 209 on [−20, 10] (4.8e-3 on |x| ≤ 10). By default the port encodes coefficient k at
`canonical·q/scale(t^k)` (q = the prime the last rescale drops), so every term lands exactly on
the canonical scale; max |e| = 1.8e-6 (float64 rounding). Same encodes and ciphertext ops.
`OBELISK_INH_MOAI_GELU_SNAP=1` restores MOAI's overwrite.

## Gate

`inh_block_check --moai-gelu gelu_in.npy gelu_ref.npy ones.npy` against a plaintext port of
MOAI's GELU (block fixtures not included): finite and cos ≥ 0.9999 (cos 0.99999932 on the H200).

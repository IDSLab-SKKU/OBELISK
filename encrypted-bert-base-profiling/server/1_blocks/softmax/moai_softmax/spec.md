# Block: `moai_softmax` — MOAI softmax_boot (inherited baseline, MOAI row)

Source: MOAI_GPU `src/include/source/non_linear_func/softmax.cuh::softmax_boot` with `exp()` and
`inverse()`, called from `att_block/single_att_block.cuh` l.195 with `iter = 16`. Selected in the
inherited schedule by `OBELISK_INHERITED=1 OBELISK_INH_SOFTMAX=moai` (`fused_layer.cu`).

## Operation (one head)

```
e_j  = m_j · (1 + (Score_j − c)/128)^128          c = MOAI per-layer constant
σ    = Σ_j e_j + 1e-5
r    = Goldschmidt(σ), 16 iterations: y = 1 − σ, r = (1 + y)·Π_{k=1..16}(1 + y^(2^k))
out_j = e_j · r
```

c per layer = `minus_index_vec` = {7.5, 9.9, 13.6, 13.3, 9.5, 8, 10.3, 9, 9, 9, 11, 7}
(MOAI's single-layer test passes layer_id 10; the port uses the layer it runs).
Goldschmidt needs σ ∈ (0, 2) and, for 16 iterations to converge, σ ≳ 1e-3.

## Layout

OBELISK real QK^T (`OBELISK_QKT_COMPLEX=0`) gives per head `seq_len` ciphertexts with
`ct_i.slot[sq·batch + b] = Score[b, sq, (sq + i) mod seq_len]` (`2_pipeline/attention/2_qkt`).
MOAI's `ct_ct_matrix_mul_colpacking` output has the same diagonal packing (MOAI's masks treat
ct i, slot r·num_batch + b as query r against key r + i), so the row sum is the sum over the
ciphertexts in both, with no rotation. With `OBELISK_QKT_COMPLEX=1` the complex QK^T returns
2·Re(…) and the ½ is folded into W_Q, so the layout and values are the same; the MOAI row runs
with HRC off. The output keeps the layout and feeds `sm_v` unchanged.

## Evaluation (same order and count as softmax_boot)

| step | MOAI lines | ct·ct | relin | rescale | pmul | other | L after (L_in = 13) |
|---|---|---:|---:|---:|---:|---|---:|
| x_i − c·in_scale·m_i | 506–560 | | | | | 1 psub (skipped if m_i = 0) | 13 |
| ×1/(128·in_scale), +1 | 24–38 | | | 1 | 1 | 1 padd | 12 |
| 7 squarings (aliased multiply = Phantom square kernel) | 44–50 | 7 | 7 | 7 | | | 5 |
| ×m_i/P (P = 8, see Bootstrap input range), scale ← scale | 604–677 | | | 1 | 1 | | 4 |
| (above per ciphertext, × seq_len = 128) | | 896 | 896 | 1152 | 256 | 128 psub, 128 padd | |
| σ/P = Σ e_i/P + ε/P, scale ← scale/P (reads σ + ε; ε = 1e-5, padded query rows 1/64) | 722–733 | | | | | 127 add, 1 padd | 4 |
| mod-switch σ to L = 1, bootstrap (one ciphertext) | 746–754 | | | | | 1 BTS | 21 |
| cap at L = iter + 5 = 21 | 756–759 | | | | | | 21 |
| inverse: y = 1 − σ, tmp = 2 − σ, 16 × (y², tmp = y + 1, r·tmp) | 57–96 | 32 | 32 | 32 | | 1 psub, 1 negate, 17 padd | 5 |
| r scale ← scale, switch r to e's level, r ← P·r (integer scalar, no level) | 764–770 | | | | | 1 int-scalar mul (not in MOAI) | 4 |
| out_i = e_i · r, scale ← scale (× 128) | 796–806 | 128 | 128 | 128 | | | 3 |
| **total per head** | | **1056** | **1056** | **1312** | **256** | 0 rotations, 1 BTS, 1 int-scalar mul | **10 levels** |

Input L ≥ 11 (checked). The bootstrap output must reach L ≥ 18 (the L = 21 chain:
`OBELISK_SWEEP_REMAINING=20 OBELISK_SWEEP_ALPHA=1`), else the block throws. Output L = L_in − 10,
mod-switched down to `target_output_L` if that is lower.

## Glue (arithmetic unchanged)

- `in_scale`: the score ciphertext holds `in_scale·Score` (folded_12L folds 1/(√HD·denom) into
  W_Q·W_K, denom 32, layer 2 64), so the shift is `c·in_scale` and the multiplier
  `1/(128·in_scale)`; the product is `(Score − c)/128` as in MOAI.
- masks: MOAI derives m_i from `bias_vec` and a single `input_num` (cases 0–3), which assumes
  `input_num ≤ seq_len/2` (for longer inputs case 2 also masks the wrapped part of each diagonal).
  The port uses `m_i[sq·batch + b] = key[b, sq]·key[b, (sq+i) mod seq_len]` from the pipeline's
  key mask (all ones without one). The shift is skipped for an all-zero m_i (MOAI case 1); the mask
  multiplication is always done, as in MOAI.
- MOAI's final products go to a fresh `output[i]` (copy of e_i); the port multiplies e_i in place.
- the bootstrap is the pipeline's `Bts::apply`, never paired (`OBELISK_HEINV_PAIR` etc. do not apply).

## Bootstrap input range

MOAI bootstraps σ at the canonical scale Δ = 2^46. The bootstrap (FHE-MP-CNN `bootstrap_full_3`,
K = 25, two double angles, degree-1 arcsine) acts on the coefficients of the input plaintext,
t_j = Δ·c_j/q0 with q0 ≈ 2^51, and returns sin(2π t_j)/2π; its cosine is fitted on |t − k| ≤ 2^-10.
σ's constant coefficient is its slot mean, 0.46 on the block-check fixture (256 batches, lengths
8–128), so t_0 = 0.0145 and the sine's curvature returns every slot 6.4×10⁻⁴ low (probe: 6.36×10⁻⁴
rms, imaginary part 7×10⁻⁶). Padded query rows (σ = 1e-5) turn negative, 16 Goldschmidt iterations
raise |1 − σ| > 1 to the 2^17-th power there (up to 8×10^32 in the decrypted output), and the real rows
are lost (cos −0.0003, max|e| 1.4×10^17). MOAI's own test has 11 real tokens in
32768 slots (mean 3×10⁻⁴), so it never reached this.

The port therefore scales σ into range (no change to ct·ct, plaintext, rescale or bootstrap counts or levels):

- 1/P (P = 8) is folded into the mask plaintexts and ε; σ is labelled Δ/P before the bootstrap, so the
  bootstrap returns σ at Δ while its input coefficients are 8 times smaller (sine error ∝ 1/P²).
- 1/σ is multiplied by the integer P (`multiply_int_scalar_inplace`, no level, no rescale) before the
  final products, so e_i/P · P/σ = e_i/σ.
- ε is a vector: 1e-5 (MOAI) on real query rows, 1/64 on padded query rows (their outputs are 0 for
  any σ > 0). The bootstrap noise grows with P (≈ 7×10⁻⁶·P rms at main secret h = 4096), and it would
  push 1e-5 below 0.

Block check (RTX PRO 6000, sm_120, SSE): P = 1 (MOAI as written) cos −0.00028; with the padded floor P = 2, 4,
8, 16 give cos 0.999957, 0.999993, 0.999993, 0.999973. P = 8 is the default (smaller sine error than 4
for larger slot means). `OBELISK_INH_MOAI_SM_PRESCALE=1` restores MOAI's unscaled input and scalar ε.

## Scale

MOAI's overwrites are kept where MOAI has them (after the mask product, on σ, on r, on the outputs).
On this chain r's true scale after 16 squarings is 1.009167× the canonical one, so the overwrite
makes every probability 0.917% too large (a single global factor; float64 emulation with the real
primes). MOAI's own runs use the same chain (logp 46, 20 + 14 primes), so they carry the same factor.
Cosine is unaffected.

## Gate

`inh_block_check --moai-softmax sm_in.npy sm_ref.npy mask.npy` (needs bootstrap keys and the
L = 21 chain) against a plaintext port of MOAI's softmax in the anti-diagonal layout, over real
query rows: finite and cos ≥ 0.9999. Passes with the bootstrap input range above (cos 0.99999275).

#pragma once

// moai_softmax — MOAI's softmax (softmax_boot) for the inherited baseline's MOAI
// row (OBELISK_INHERITED=1 OBELISK_INH_SOFTMAX=moai).
//
// Port of MOAI_GPU src/include/source/non_linear_func/softmax.cuh::softmax_boot
// with its helpers exp() and inverse(), called the way single_att_block calls it
// (iter = 16). Per head, on the seq_len score ciphertexts:
//
//   step (per ciphertext i, MOAI line)              levels   L (input L = 13)
//   x − c·mᵢ           (sub_plain, l.506–560)        0        13
//   ·(1/128) + 1       (pmul+rescale, add_plain)     1        12
//   7 squarings → (1 + (x−c)/128)^128  (l.44–50)     7        5
//   ·mᵢ                (pmul+rescale, l.604–678)     1        4
//   σ = Σᵢ expᵢ + 1e-5 (127 adds, add_plain)         0        4
//   mod-switch σ to L = 1, bootstrap σ (one ct)      —        21
//   Goldschmidt 1/σ, 16 iterations (l.57–96)         16       21 → 5
//   align 1/σ to expᵢ, ×P, outᵢ = expᵢ·(1/σ) (l.796–806)  1   3
//
// = 10 levels on the score ciphertexts (13 → 3), MOAI paper Table 3. One
// single-ciphertext bootstrap per head (on σ), as in MOAI; it is never paired.
//
// Per head (seq_len = 128): 1056 ct·ct multiplications (896 exp squarings, 32
// Goldschmidt, 128 final), 1056 relinearizations, 1312 rescales, 256 plaintext
// multiplications, 127 ct additions, 0 rotations outside the bootstrap. See spec.md.
//
// Layout: OBELISK's real (HRC-off) QK^T output, ct i of a head holds
//   slot[sq·batch + b] = Score[b, sq, (sq + i) mod seq_len]
// which is MOAI's diagonal packing (QK[i][r·num_batch + b] pairs query r with
// key r+i), so the row sum is the sum over the seq_len ciphertexts, as in MOAI.
//
// Glue (no change to the arithmetic):
//   in_scale — the score ciphertext holds in_scale·Score (folded_12L folds
//              1/(√HD·denom) into W_Q·W_K, so in_scale = 1/denom: 1/32, layer 2
//              1/64). The shift becomes c·in_scale and the 1/128 multiplier
//              becomes 1/(128·in_scale); the product is still (Score − c)/128.
//   masks    — MOAI builds mᵢ from bias_vec (real query rows) and one common
//              length input_num (cases 0–3 of softmax_boot), which is exact only
//              for input_num ≤ seq_len/2. Here mᵢ[sq·batch + b] =
//              key_mask[b, sq]·key_mask[b, (sq+i) mod seq_len] (per-batch
//              lengths, all ones when key_mask is null). Same plaintext ops: the
//              shift is skipped for an all-zero mᵢ (MOAI case 1), the mask
//              multiplication is always done.
//   c        — MOAI's per-layer constant minus_index_vec[layer_id]
//              {7.5, 9.9, 13.6, 13.3, 9.5, 8, 10.3, 9, 9, 9, 11, 7}.
//              OBELISK_INH_MOAI_SM_C overrides it (block test only).
//   scale    — MOAI's scale overwrites are kept where MOAI does them (after the
//              mask multiplication, on σ, on 1/σ, on the outputs).
//   range    — the bootstrap input range (kBtsPrescale, kPadSigma; spec.md,
//              README.md). MOAI bootstraps σ at the canonical scale. The
//              bootstrap's EvalMod (degree-1 arcsine) returns sin(2πt)/2π of each
//              plaintext coefficient t = Δ·c/q0 (q0 ≈ 2^51, Δ = 2^46), and σ's
//              constant coefficient is its slot mean (0.46 on the block-check
//              fixture; MOAI's own test has 11 real tokens in 32768 slots), so
//              every slot comes back 6.4e-4 low. Padded query rows (σ = 1e-5)
//              turn negative and 16 Goldschmidt iterations blow them up to
//              ~1e33, which wipes out the real rows. The port folds 1/P into the
//              mask plaintexts and ε, labels σ with Δ/P so the bootstrap still
//              returns σ, multiplies 1/σ by the integer P before the final
//              products, and gives padded query rows σ = kPadSigma. Same ct·ct,
//              plaintext, rescale and bootstrap counts and levels; one
//              integer-scalar multiplication per head is added, and ε is a
//              vector plaintext when a key mask is given.

#include "bts.cuh"
#include "ckks_context.cuh"
#include "codec.cuh"   // obelisk::Tensor

#include <cstddef>
#include <cstdint>
#include <vector>

namespace obelisk::blocks::moai_softmax {

inline constexpr std::size_t kMoaiSoftmaxLevelCost = 10;
inline constexpr int         kExpSquarings         = 7;      // (1 + x/128)^128
inline constexpr int         kGoldschmidtIters     = 16;     // single_att_block(..., iter = 16, ...)
inline constexpr double      kSumEps               = 1e-5;
// Bootstrap input range of σ (spec.md). 1/P is folded into σ before its
// bootstrap: the sine error on σ's mean coefficient falls as 1/P², the
// bootstrap noise grows as P (≈ 8e-6·P rms at h = 4096); P = 8 balances them.
// OBELISK_INH_MOAI_SM_PRESCALE overrides it (power of two; 1 = MOAI as written,
// which also drops the padded-row floor below).
inline constexpr std::uint64_t kBtsPrescale        = 8;
// σ of padded query rows instead of 1e-5 (their outputs are 0 either way): far
// above the bootstrap noise, and 16 Goldschmidt iterations converge from it.
inline constexpr double      kPadSigma             = 1.0 / 64;
inline constexpr double      kMinusIndex[12] = {7.5, 9.9, 13.6, 13.3, 9.5, 8.0,
                                                10.3, 9.0, 9.0, 9.0, 11.0, 7.0};

// MOAI's c for this layer (OBELISK_INH_MOAI_SM_C overrides).
double minus_index(std::size_t layer_id);

// P of the bootstrap prescale (kBtsPrescale; OBELISK_INH_MOAI_SM_PRESCALE overrides).
std::uint64_t bts_prescale();

// input: one Tensor of seq_len score ciphertexts per head (all at one level,
// L ≥ 11). Returns the probabilities in the same layout at L = input L − 10,
// mod-switched down to target_output_L if that is lower. Needs a bootstrap
// output level ≥ 18 (the L = 21 chain: OBELISK_SWEEP_REMAINING=20).
std::vector<Tensor> softmax(CkksContext&               ctx,
                            Bts&                       bts,
                            std::vector<Tensor>        input,
                            std::size_t                batch,
                            std::size_t                seq_len,
                            std::size_t                layer_id,
                            double                     in_scale        = 1.0,
                            std::size_t                target_output_L = 3,
                            const std::vector<double>* key_mask        = nullptr);

}  // namespace obelisk::blocks::moai_softmax

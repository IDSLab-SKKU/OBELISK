#pragma once

// Pipeline: causal_attention — GQA decoder self-attention (Phase-3, LLaMA).
//
// Scope: normed hidden tensor in  →  attn_out (pre-residual W_O output) out.
// Assembles the validated Phase-3 leaves into one per-(kv-group)/per-head loop:
//
//   qkv_proj (matmul_ptct, folded DevWeights, K/V width = NKV·HD)
//     → rope (primitive, on Q all heads + K all kv heads)
//     → qkt_gqa (cumulative single stride-batch key rotation; anti-diagonal)
//     → causal_softmax (v1 default, L_in=13 → L_out=3, 1 σ-BTS/head)
//     → sm_v_gqa (anti-diag × col-pack, V_g shared across the group)
//     → out_proj (W_o slice) accumulate at low level
//
// Per-head loop with GQA (kv_head = h/group_size) on folded weights.
// Everything is parameterized
// by DecoderShapeConfig + batch/seq — no hardcoded 4096/32/128, no globals.
//
// WEIGHTS — arrive as PRE-FOLDED VRAM-resident DevWeights (same rule as
// single_layer/fused_layer; folded by dump_folded_layer0_llama.py):
//   * Wq[h]  : per-query-head  [H × HD]  — √S·γ folded, 1/√HD folded, AND the
//              causal_softmax SCALE prescale (1/32) folded IN so qkt emits
//              Score_c = QK^T/(√HD·SCALE) directly (qk_folded_in_weights=true).
//   * Wk[g], Wv[g] : per-kv-head [H × HD] — √S·γ folded (no 1/√HD, no 1/SCALE).
//   * Wo[h]  : per-query-head [HD × H] — unfolded (no preceding norm).
// LLaMA has no attention biases.
//
// LEVEL — the pipeline consumes 3 levels before softmax (qkv −1, rope −1,
// qkt −1). The caller must therefore deliver `input` at L = softmax_L_in + 3.
// With the v1 causal_softmax anchor (L_in = 13) that is L = 16. The 1-level
// decoder deficit (input can only reach the L=16 post-BTS ceiling) is the
// SEPARATE decoder_layer R1/R2 experiment — for this gate the caller encrypts
// the fixture fresh and delivers it at exactly L=16 (fresh cts have levels to
// spare; no gate-entry BTS needed).

#include "bts.cuh"                    // obelisk::Bts (causal_softmax σ-BTS)
#include "ckks_context.cuh"
#include "codec.cuh"                  // obelisk::Tensor
#include "decoder_shape_config.cuh"
#include "matmul_ptct.cuh"            // blocks::DevWeight

#include <cstddef>
#include <utility>
#include <vector>

namespace obelisk::pipeline {

// Bootstrap a real-valued Tensor to the boot ceiling. FLB-paired when
// OBELISK_BTS_PAIRED is set and the tensor is even-sized (probs/normed/residual
// are real): L≥2 input pre-×0.5s to absorb the unpack ×2 → output at the ceiling
// (L16); L1 input packs/boots/unpacks then post-boot ×0.5s → output at L15
// (canonical scale, still funds sm_v/rmsnorm which need L_in≥15). Odd size or
// pairing off → plain per-ct boot. Exposed so decoder_layer can place the two
// hidden-wide layer boots (normed_x delivery + post_res1 refresh — both L1 in the
// 2-boot schedule) with the same pairing machinery the post-softmax boot uses.
// Overwrites X in place.
void boot_tensor_to_ceiling(CkksContext& ctx, Bts& bts, Tensor& X);

// channel-DC correction for the full-width boots. With OBELISK_LLAMA_BTS_DC_DIR set (boot1.npy,
// boot3.npy, boundary.npy, each [32, 4096] float64 from training prompts), the next
// boot_tensor_to_ceiling subtracts the row of the named site before the boot and adds it back after,
// so the bootstrap no longer shrinks large channel means. site 0 = BOOT#1 of layer l, 1 = BOOT#3 of
// layer l, 2 = the boundary boot after layer l. The site applies to one call only.
void set_boot_dc_site(int layer, int site);

// Folded, VRAM-resident weights for one decoder self-attention block.
struct CausalAttnWeights {
    std::vector<blocks::DevWeight> Wq;   // NH  slices, each [H × HD] (1/√HD·1/SCALE folded)
    std::vector<blocks::DevWeight> Wk;   // NKV slices, each [H × HD]
    std::vector<blocks::DevWeight> Wv;   // NKV slices, each [H × HD]
    std::vector<blocks::DevWeight> Wo;   // NH  slices, each [HD × H]
};

// Assemble GQA causal self-attention. Returns attn_out (= per-head context ·
// W_O slices, summed) as `cfg.hidden()` column-packed ciphertexts at low level
// (~L1), canonical scale.
//
//   ctx           — CKKS context.
//   bts           — preconstructed Bts (causal_softmax's internal σ-BTS). The
//                   pipeline reuses bts.galois_keys() for the qkt/sm_v stride-
//                   batch rotations (set_galois_key_ref; never ctx.galois_key).
//   input         — cfg.hidden() column-packed ct at L = softmax_L_in + 3
//                   (= 16 for v1). Consumed by move (freed after the qkv loop).
//   w             — folded DevWeights (see struct above).
//   cos_rows/sin_rows — RoPE tables [HD/2][seq] (rope_cos.npy / rope_sin.npy).
//   cfg           — DecoderShapeConfig (GQA shape).
//   batch, seq_len — LLaMA prefill filled packing (256, 128; batch·seq==slots).
//   layer_id      — decoder layer index (selects the causal_softmax exp_c row).
//   softmax_C     — length-fold constant C (causal_softmax_C.npy[0]).
//   heads_per_iter — query heads processed together per qkt/sm_v sub-iteration
//                   (divisor of group_size). Pure memory↔latency dial — the
//                   per-logit rotation depth (and hence numerics) is identical
//                   for every value. 0 ⇒ group_size (max share, fewest
//                   rotations). Smaller ⇒ lower peak (smaller live Q/logit set).
//   softmax_target_L — causal_softmax output level (V park level). Default 3.
//   capture_mask     — OPTIONAL debug hook (gate cross-check). When non-null it
//                   is indexed by GLOBAL query head (size ≥ NH); for every head
//                   h with capture_mask[h] != 0 the head's in-context softmax
//                   probs (the pipeline's own HE output at L_out) are MOVED into
//                   *captured_probs as {h, probs}. Keep the mask a SMALL subset —
//                   captured probs stay resident until pipeline exit (input is
//                   still resident too). nullptr ⇒ no capture (production path).
//   captured_probs   — OPTIONAL sink for the above (parallel to capture_mask).
//
// Throws on weight-count / shape / packing mismatches.
Tensor causal_attention(CkksContext&                            ctx,
                        Bts&                                    bts,
                        Tensor                                  input,
                        const CausalAttnWeights&                w,
                        const std::vector<std::vector<double>>& cos_rows,
                        const std::vector<std::vector<double>>& sin_rows,
                        const DecoderShapeConfig&               cfg,
                        std::size_t                             batch,
                        std::size_t                             seq_len,
                        std::size_t                             layer_id        = 0,
                        double                                  softmax_C       = 268435456.0,
                        std::size_t                             heads_per_iter  = 0,
                        std::size_t                             softmax_target_L = 3,
                        const std::vector<char>*                capture_mask    = nullptr,
                        std::vector<std::pair<std::size_t, Tensor>>* captured_probs = nullptr);

// BOS-key shift (LLaMA prescription). When installed, causal_attention
// subtracts k0[layer][g*head_dim + d] from every post-RoPE K ciphertext of kv
// group g (0 levels), so each score becomes q.(k_j - k0) = t_j - t_BOS. k0 is the
// BOS key of the layer (export_llama_rx_he.py). nullptr clears.
void set_causal_attn_k0_table(const double* k0, std::size_t n_layers, std::size_t kv_dim);

}  // namespace obelisk::pipeline

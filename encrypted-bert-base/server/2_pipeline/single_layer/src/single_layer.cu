// single_layer — full BERT encoder layer composition.
//
// PURE ORCHESTRATION — no algorithm code, no run-time weight folding. Every
// stage is a call into a validated 2_pipeline composer/stage. Matmul weights
// arrive as VRAM-resident `blocks::DevWeight`s (SingleLayerWeights),
// pre-folded offline (Q/K ×qk_fold, W_inter ×1/64); single_layer just points
// the stage weight structs at them and runs. Level alignment between halves
// uses primitives::modswitch_inplace.
//
// I/O: input X col-packed at L=15 → output col-packed at L=14, canonical
// scale. 4-BTS design: BTS#1 after the attention residual, LN1 partial-BTS,
// LN2 u-BTS + 2 partial BTS.
//
// single_layer runs LN2 with fuse_affine=true (γ,β applied, L=14 output);
// the multi-layer cascade uses the γ-folded dual variant instead
// (single_layer_chain), where γ folds into the next layer's QKV.

#include "single_layer.cuh"

#include "attention_full.cuh"        // pipeline::attention_full (attention → LN1)
#include "bert_ln2_l2.cuh"          // blocks::bert_ln2_l2::bert_ln_l2_dual (narrow LN2)
#include "bert_ln2_wide.cuh"        // blocks::bert_ln2_wide::bert_ln_wide_dual (wide LN2)
#include "bias_add.cuh"              // blocks::bias_add_inplace (FC2 bias)
#include "ffn_final.cuh"             // pipeline::ffn_final  (FC2)
#include "ffn_gelu.cuh"              // pipeline::ffn_gelu   (b_inter fold + THOR GELU)
#include "ffn_intermediate.cuh"     // pipeline::ffn_intermediate (FC1)
#include "ffn_layernorm2.cuh"       // pipeline::ffn_layernorm2 (LN2, L=2 entry)
#include "ffn_residual_addition.cuh"// pipeline::ffn_residual_addition (ResFFN)
#include "phantom.h"
#include "modswitch.cuh"            // primitives::modswitch_inplace (level alignment)

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::pipeline {

namespace {

// Level targets along the pipeline.
constexpr std::size_t kLevelEntry  = 15;   // input X
constexpr std::size_t kLevelPreLN2 = 2;    // ResFFN + LN2 input level

// Thin Tensor-loop wrapper over primitives::modswitch_inplace. The per-ct level
// logic (auto-detect input, no-op on equal level, throw on upward request) lives
// in 0_primitives/modswitch; the pipeline just maps it over the column-packed
// Tensor.
void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    for (auto& ct : cts) {
        obelisk::primitives::modswitch_inplace(ctx, ct, target_L);
    }
}

void check_weight_shapes(const SingleLayerWeights&  w,
                         const AttentionConfig&      cfg) {
    const std::size_t H = cfg.hidden();
    auto check_vec = [](const std::vector<double>& v, std::size_t expected,
                        const char* name) {
        if (v.size() != expected) {
            throw std::runtime_error(
                std::string("single_layer: ") + name + " size " +
                std::to_string(v.size()) + " != expected " +
                std::to_string(expected));
        }
    };
    auto check_dev = [](const blocks::DevWeight& d, std::size_t hin,
                        std::size_t hout, const char* name) {
        if (d.empty() || d.H_in != hin || d.H_out != hout) {
            throw std::runtime_error(
                std::string("single_layer: ") + name + " DevWeight shape [" +
                std::to_string(d.H_in) + "x" + std::to_string(d.H_out) +
                "] != [" + std::to_string(hin) + "x" + std::to_string(hout) + "]");
        }
    };
    check_dev(w.W_Q, H, H, "W_Q");
    check_dev(w.W_K, H, H, "W_K");
    check_dev(w.W_V, H, H, "W_V");
    check_vec(w.b_Q, H, "b_Q");
    check_vec(w.b_K, H, "b_K");
    check_vec(w.b_V, H, "b_V");
    check_dev(w.W_O, H, H, "W_O");
    check_vec(w.b_O, H, "b_O");
    check_vec(w.LN1_gamma, H, "LN1_gamma");
    check_vec(w.LN1_beta,  H, "LN1_beta");
    const std::size_t H_inter = w.W_inter.H_out;
    check_dev(w.W_inter, H, H_inter, "W_inter");
    check_vec(w.b_inter, H_inter, "b_inter");
    check_dev(w.W_outer, H_inter, H, "W_outer");
    check_vec(w.b_outer, H, "b_outer");
    check_vec(w.LN2_gamma, H, "LN2_gamma");
    check_vec(w.LN2_beta,  H, "LN2_beta");
}

}  // namespace

Tensor single_layer(CkksContext&                ctx,
                     Bts&                        bts,
                     Tensor                      input,
                     const SingleLayerWeights&  w,
                     const AttentionConfig&      cfg,
                     std::size_t                 batch,
                     std::size_t                 seq_len,
                     std::size_t                 layer_id) {
    if (input.size() != cfg.hidden()) {
        throw std::runtime_error(
            "single_layer: input.size()=" + std::to_string(input.size()) +
            " != cfg.hidden()=" + std::to_string(cfg.hidden()));
    }
    if (batch * seq_len != ctx.params().sparse_slots) {
        throw std::runtime_error(
            "single_layer: batch·seq_len mismatch with sparse_slots");
    }
    check_weight_shapes(w, cfg);

    const std::size_t H = cfg.hidden();

    // ─── 0. align input X to L=kLevelEntry ────────────────────────────────
    modswitch_tensor_to_L(ctx, input, kLevelEntry);

    // ─── 1. ATTENTION (validated composer) → LN1 @ L=14 ───────────────────
    //   Weights are VRAM-resident DevWeights, pre-folded offline
    //   (W_Q/W_K ×qk_matrix_fold_scale + b_Q/b_K folded → Q'·K'^T = Q·K^T/256,
    //   the qkt input contract). No folding at run time — single_layer just
    //   points AttentionWeights at the resident weights and runs.
    AttentionWeights aw{};
    aw.W_Q = &w.W_Q;  aw.W_K = &w.W_K;  aw.W_V = &w.W_V;
    aw.b_Q = &w.b_Q;  aw.b_K = &w.b_K;  aw.b_V = &w.b_V;
    aw.W_O = &w.W_O;  aw.b_O = &w.b_O;
    aw.LN1_gamma = &w.LN1_gamma;  aw.LN1_beta = &w.LN1_beta;

    Tensor ln1 = attention_full(ctx, bts, std::move(input), aw, cfg,
                                batch, seq_len, layer_id, w.eps);
    input.clear(); input.shrink_to_fit();

    // Keep a copy of LN1 for the post-FFN residual, modswitched NOW to the
    // LN2 entry level (=2) so the FFN doesn't carry an L=14 copy through.
    Tensor ln1_skip = ln1;
    modswitch_tensor_to_L(ctx, ln1_skip, kLevelPreLN2);

    // ─── 2. ffn_intermediate (FC1) → L=14 → 13 (W_inter pre-folded ×1/64) ──
    const std::size_t H_inter = w.W_inter.H_out;
    Tensor y_inter = ffn_intermediate(ctx, ln1, w.W_inter, H_inter);
    ln1.clear(); ln1.shrink_to_fit();

    // ─── 3. ffn_gelu (b_inter ×1/64 fold + THOR composite) → L=13 → 3 ─────
    Tensor gelu_out = ffn_gelu(ctx, std::move(y_inter), w.b_inter);
    y_inter.clear(); y_inter.shrink_to_fit();

    // ─── 4. ffn_final (FC2) → L=3 → 2, then + b_outer ─────────────────────
    Tensor y_outer = ffn_final(ctx, gelu_out, w.W_outer, H);  // dev (W_outer resident)
    gelu_out.clear(); gelu_out.shrink_to_fit();
    blocks::bias_add_inplace(ctx, y_outer, w.b_outer);

    // ─── 5. residual ResFFN = (FC2 + b_outer) + LN1_skip @ L=2 ────────────
    //   ffn_residual_addition snaps both operands to canonical scale, so no
    //   manual scale pinning is needed before LN2.
    Tensor res_ffn = ffn_residual_addition(ctx, std::move(ln1_skip), y_outer);
    y_outer.clear(); y_outer.shrink_to_fit();
    ln1_skip.clear(); ln1_skip.shrink_to_fit();

    // ─── 6. LN2 (u-BTS + 2 partial BTS, fuse_affine) → L=2 → 14 ───────────
    Tensor ln2_out = ffn_layernorm2(ctx, bts, std::move(res_ffn),
                                    w.LN2_gamma, w.LN2_beta, w.eps,
                                    /*fuse_affine=*/true);
    res_ffn.clear(); res_ffn.shrink_to_fit();   // moved-from

    return ln2_out;
}

namespace {

// Hard LN2 layers (wide Chebyshev invsqrt): layers whose per-token LN2
// variance can exceed the narrow deg-1 basin. Easy = {0, 1, 11}.
//
// LEVEL-NEUTRAL: bert_ln2_wide and bert_ln2_l2 have IDENTICAL level budgets
// (same u-BTS + 2 partial BTS, n_h@L=15 / a_h@L=14). The ONLY difference is the
// invsqrt init (narrow = affine basin var≲12, wide = deg-6 Chebyshev/Clenshaw
// over [0.5,3500] when HI3500). Switching a layer narrow→wide adds NO BTS /
// NO level.
//
// OBELISK_LN2WIDE_L11=1 routes layer 11 through the wide block. Layer 11's
// LN2-input variance sits inside the narrow basin, so wide and narrow are
// equivalent there; default OFF keeps behaviour bit-identical. Left as a
// per-task probe lever.
inline bool ln2_wide_l11_enabled() {
    const char* v = std::getenv("OBELISK_LN2WIDE_L11");
    return v && *v && std::string(v) != "0";
}
inline bool is_hard_ln2(std::size_t layer_id) {
    (void)ln2_wide_l11_enabled;   // superseded: layer 11 follows the same rule
    (void)layer_id; return layer_id >= 2;   // wide LN2 on layers 2-11 (narrow only on 0 and 1, where every training-split token stays inside the narrow basin)
}

}  // namespace

blocks::LnDual single_layer_chain(CkksContext&               ctx,
                                  Bts&                       bts,
                                  blocks::LnDual             in,
                                  const SingleLayerWeights&  w,
                                  const AttentionConfig&     cfg,
                                  std::size_t                batch,
                                  std::size_t                seq_len,
                                  std::size_t                layer_id,
                                  const std::vector<double>* key_mask) {
    if (in.n.size() != cfg.hidden() || in.a.size() != cfg.hidden()) {
        throw std::runtime_error(
            "single_layer_chain: input n/a size != cfg.hidden()");
    }
    if (batch * seq_len != ctx.params().sparse_slots) {
        throw std::runtime_error(
            "single_layer_chain: batch·seq_len mismatch with sparse_slots");
    }
    check_weight_shapes(w, cfg);

    const std::size_t H = cfg.hidden();

    // ─── 0. align both input states to L=kLevelEntry (=15) ────────────────
    modswitch_tensor_to_L(ctx, in.n, kLevelEntry);
    // a is the residual operand; residual_addition modswitches it down to L=1
    // internally, so it only needs level ≥ 1. Keep it at ≤ kLevelEntry — never
    // RAISE it. In the TRUE ciphertext cascade the previous layer's a-output
    // arrives at L=14 (< kLevelEntry); force-switching to 15 would throw
    // (modswitch can't add moduli). When a is already ≤ kLevelEntry, leave it.
    if (in.a[0].coeff_modulus_size() > kLevelEntry) {
        modswitch_tensor_to_L(ctx, in.a, kLevelEntry);
    }

    // ─── 1. ATTENTION CHAIN → LN1 dual (n1 @ L=15, a1 @ L=14) ─────────────
    //   QKV consume in.n; residual uses in.a; softmax variant via layer_id.
    AttentionWeights aw{};
    aw.W_Q = &w.W_Q;  aw.W_K = &w.W_K;  aw.W_V = &w.W_V;
    aw.b_Q = &w.b_Q;  aw.b_K = &w.b_K;  aw.b_V = &w.b_V;
    aw.W_O = &w.W_O;  aw.b_O = &w.b_O;
    aw.LN1_gamma = &w.LN1_gamma;  aw.LN1_beta = &w.LN1_beta;

    // Padding mask threads through: single_layer_chain → attention_full_chain →
    // softmax. nullptr (default) = unmasked (isolation runs). When set it MUST be
    // sized batch·seq_len; the softmax block re-validates and throws otherwise.
    blocks::LnDual ln1 = attention_full_chain(ctx, bts,
                                              std::move(in.n), std::move(in.a),
                                              aw, cfg, batch, seq_len,
                                              layer_id, w.eps, key_mask);
    in.n.clear(); in.n.shrink_to_fit();
    in.a.clear(); in.a.shrink_to_fit();

    // FFN consumes the normalized n1 (folded W_inter path). single_layer's
    // (non-chain) FFN runs from the L=14 LN1 output; n1 is one level higher
    // (L=15), so drop it to L=14 to keep the FFN level schedule identical
    // (intermediate 14→13, gelu 13→3, final 3→2). a1 (L=14) is the ResFFN
    // residual operand, modswitched to L=2 now.
    Tensor n1 = std::move(ln1.n);
    modswitch_tensor_to_L(ctx, n1, /*L=*/14);
    Tensor a1_skip = std::move(ln1.a);
    modswitch_tensor_to_L(ctx, a1_skip, kLevelPreLN2);

    // ─── 2. ffn_intermediate (FC1) → L=14 → 13 ────────────────────────────
    const std::size_t H_inter = w.W_inter.H_out;
    Tensor y_inter = ffn_intermediate(ctx, n1, w.W_inter, H_inter);
    n1.clear(); n1.shrink_to_fit();

    // ─── 3. ffn_gelu → L=13 → 3 ──────────────────────────────────────────
    Tensor gelu_out = ffn_gelu(ctx, std::move(y_inter), w.b_inter);
    y_inter.clear(); y_inter.shrink_to_fit();

    // ─── 4. ffn_final (FC2) → L=3 → 2, + b_outer ──────────────────────────
    Tensor y_outer = ffn_final(ctx, gelu_out, w.W_outer, H);
    gelu_out.clear(); gelu_out.shrink_to_fit();
    blocks::bias_add_inplace(ctx, y_outer, w.b_outer);

    // ─── 5. ResFFN = (FC2 + b_outer) + a1_skip @ L=2 ──────────────────────
    Tensor res_ffn = ffn_residual_addition(ctx, std::move(a1_skip), y_outer);
    y_outer.clear(); y_outer.shrink_to_fit();
    a1_skip.clear(); a1_skip.shrink_to_fit();

    // ─── 6. LN2 DUAL — narrow / wide by layer_id → (n2 @ L=15, a2 @ L=14) ──
    blocks::LnDual ln2;
    if (is_hard_ln2(layer_id)) {
        ln2 = blocks::bert_ln2_wide::bert_ln_wide_dual(
            ctx, bts, res_ffn, w.LN2_gamma, w.LN2_beta, w.eps);
    } else {
        ln2 = blocks::bert_ln2_l2::bert_ln_l2_dual(
            ctx, bts, res_ffn, w.LN2_gamma, w.LN2_beta, w.eps);
    }
    res_ffn.clear(); res_ffn.shrink_to_fit();

    return ln2;
}

}  // namespace obelisk::pipeline

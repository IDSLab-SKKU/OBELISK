// single_layer — full BERT encoder layer composition.
//
// This file is PURE ORCHESTRATION — no algorithm code, and NO run-time weight
// folding. Every stage is a call into an already-validated 2_pipeline
// composer/stage. Matmul weights arrive as VRAM-resident `blocks::DevWeight`s
// (SingleLayerWeights), PRE-FOLDED once by reference/.../dump_folded_weights.py
// (Q/K ×qk_fold, W_inter ×1/64); single_layer just points the stage weight
// structs at them and runs. Level alignment between halves uses
// primitives::modswitch_inplace.
//
// Level diagram:
//
//   input X (col-pack, L=15)
//   ── attention_full ────────────────────────────────────────────────────
//     → qkv_projection      (Pt·Ct)   15 → 14
//     → qkt                 (Ct·Ct)   14 → 13
//     → softmax                       13 →  3
//     → sm_v                (Ct·Ct)    3 →  2
//     → self_output_proj    (Pt·Ct)    2 →  1   (folds b_O)
//     → residual ResAttn=O+X           1 →  1
//     → BTS #1                         1 → 16
//     → layernorm1 (BTS-fused)        16 → 14   →  LN1
//   ── FFN ────────────────────────────────────────────────────────────────
//     → ffn_intermediate    (Pt·Ct)   14 → 13   (W_inter ×1/64 folded)
//     → ffn_gelu (THOR composite)     13 →  3   (b_inter ×1/64 folded inside)
//     → ffn_final           (Pt·Ct)    3 →  2   → + b_outer
//     → residual ResFFN=FFN+LN1        2 →  2
//     → ffn_layernorm2 (u-BTS + 2 partial BTS)
//                              u_i      2 →  1
//                              BTS      1 → 16
//                         Partial-BTS  16 → 14   →  LN2_out (affine)
//   → out (col-pack, L=14)
//
// LN2 here uses fuse_affine=true → L=14 (γ,β applied, matches LN2_out.npy).
// The diagram's "16 → 15" Partial-BTS LN is the γ-folded variant
// (fuse_affine=false) used in the multi-layer cascade, where γ folds into the
// next layer's QKV — single_layer validates the in-isolation affine form.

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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk::pipeline {

namespace {

// Level targets along the pipeline.
constexpr std::size_t kLevelEntry  = 15;   // input X
constexpr std::size_t kLevelPreLN2 = 2;    // ResFFN + LN2 input level

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_SINGLE_LAYER_TRACE");
    return v && *v && std::string(v) != "0";
}

void log_stage(const char* tag, std::size_t L, double dt_s) {
    if (!trace_enabled()) return;
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double used_g  = (total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [stage] " << std::setw(28) << std::left << tag
              << " L=" << std::setw(2) << L
              << "  elapsed=" << std::fixed << std::setprecision(2) << dt_s
              << " s  used=" << used_g << " GiB\n"
              << std::defaultfloat;
}

// Full-tensor dump: decrypt every column-packed ct and write the resulting
// [batch, seq, hidden] row-major f64 buffer as a numpy v1.0 .npy file. Gated
// by OBELISK_SINGLE_LAYER_DUMP=1 (+ a tag suffix) so a Python driver can diff
// the in-memory cascade's pinch points (LN1, ResFFN, LN2_out) against the
// same-shape reference fixtures. Each call decrypts every ct so it is only
// invoked at a handful of points, not every stage.
void dump_tensor_npy(const char* tag, const std::vector<PhantomCiphertext>& cts,
                     CkksContext& ctx,
                     std::size_t batch, std::size_t seq_len) {
    const char* env = std::getenv("OBELISK_SINGLE_LAYER_DUMP");
    if (!env || !*env || std::string(env) == "0") return;
    if (cts.empty()) return;

    const std::size_t hidden = cts.size();
    std::cout << "  [dump] " << tag << ": decrypting " << hidden
              << " ct (batch=" << batch << ", seq=" << seq_len << ")...\n";

    auto flat = decrypt_tensor(ctx, cts, batch, seq_len);
    if (flat.size() != batch * seq_len * hidden) {
        std::cerr << "  [dump] " << tag << " size mismatch: " << flat.size()
                  << " != " << (batch * seq_len * hidden) << "\n";
        return;
    }

    const std::string path = std::string("/tmp/obelisk_") + tag + ".npy";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        std::cerr << "  [dump] cannot open " << path << "\n";
        return;
    }
    std::ostringstream hdr;
    hdr << "{'descr': '<f8', 'fortran_order': False, 'shape': ("
        << batch << ", " << seq_len << ", " << hidden << "), }";
    std::string header = hdr.str();
    while ((10 + header.size() + 1) % 64 != 0) header += ' ';
    header += '\n';
    const std::uint8_t magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    out.write(reinterpret_cast<const char*>(magic), 6);
    const std::uint8_t ver[2]  = {1, 0};
    out.write(reinterpret_cast<const char*>(ver), 2);
    const std::uint16_t hlen   = static_cast<std::uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(flat.data()),
              static_cast<std::streamsize>(flat.size() * sizeof(double)));
    out.close();
    std::cout << "  [dump] wrote " << path << "  ("
              << flat.size() * sizeof(double) << " bytes)\n";
}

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
    auto t = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, input, kLevelEntry);
    log_stage("modswitch X → L_entry", input[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // ─── 1. ATTENTION (validated composer) → LN1 @ L=14 ───────────────────
    //   Weights are VRAM-resident DevWeights, PRE-FOLDED by dump_folded_weights.py
    //   (W_Q/W_K ×qk_matrix_fold_scale + b_Q/b_K folded → Q'·K'^T = Q·K^T/256,
    //   the qkt input contract). No folding at run time — single_layer just
    //   points AttentionWeights at the resident weights and runs.
    AttentionWeights aw{};
    aw.W_Q = &w.W_Q;  aw.W_K = &w.W_K;  aw.W_V = &w.W_V;
    aw.b_Q = &w.b_Q;  aw.b_K = &w.b_K;  aw.b_V = &w.b_V;
    aw.W_O = &w.W_O;  aw.b_O = &w.b_O;
    aw.LN1_gamma = &w.LN1_gamma;  aw.LN1_beta = &w.LN1_beta;

    t = std::chrono::system_clock::now();
    Tensor ln1 = attention_full(ctx, bts, std::move(input), aw, cfg,
                                batch, seq_len, layer_id, w.eps);
    input.clear(); input.shrink_to_fit();
    log_stage("attention_full → LN1", ln1[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("LN1_out", ln1, ctx, batch, seq_len);

    // Keep a copy of LN1 for the post-FFN residual, modswitched NOW to the
    // LN2 entry level (=2) so the FFN doesn't carry an L=14 copy through.
    t = std::chrono::system_clock::now();
    Tensor ln1_skip = ln1;
    modswitch_tensor_to_L(ctx, ln1_skip, kLevelPreLN2);
    log_stage("LN1 skip → L=2", ln1_skip[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // ─── 2. ffn_intermediate (FC1) → L=14 → 13 (W_inter pre-folded ×1/64) ──
    const std::size_t H_inter = w.W_inter.H_out;
    t = std::chrono::system_clock::now();
    Tensor y_inter = ffn_intermediate(ctx, ln1, w.W_inter, H_inter);
    ln1.clear(); ln1.shrink_to_fit();
    log_stage("ffn_intermediate (FC1)", y_inter[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // ─── 3. ffn_gelu (b_inter ×1/64 fold + THOR composite) → L=13 → 3 ─────
    t = std::chrono::system_clock::now();
    Tensor gelu_out = ffn_gelu(ctx, std::move(y_inter), w.b_inter);
    y_inter.clear(); y_inter.shrink_to_fit();
    log_stage("ffn_gelu", gelu_out[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // ─── 4. ffn_final (FC2) → L=3 → 2, then + b_outer ─────────────────────
    t = std::chrono::system_clock::now();
    Tensor y_outer = ffn_final(ctx, gelu_out, w.W_outer, H);  // dev (W_outer resident)
    gelu_out.clear(); gelu_out.shrink_to_fit();
    blocks::bias_add_inplace(ctx, y_outer, w.b_outer);
    log_stage("ffn_final (+b_outer)", y_outer[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // ─── 5. residual ResFFN = (FC2 + b_outer) + LN1_skip @ L=2 ────────────
    //   ffn_residual_addition snaps both operands to canonical scale, so no
    //   manual scale pinning is needed before LN2.
    t = std::chrono::system_clock::now();
    Tensor res_ffn = ffn_residual_addition(ctx, std::move(ln1_skip), y_outer);
    y_outer.clear(); y_outer.shrink_to_fit();
    ln1_skip.clear(); ln1_skip.shrink_to_fit();
    log_stage("residual ResFFN", res_ffn[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("ResFFN", res_ffn, ctx, batch, seq_len);

    // ─── 6. LN2 (u-BTS + 2 partial BTS, fuse_affine) → L=2 → 14 ───────────
    t = std::chrono::system_clock::now();
    Tensor ln2_out = ffn_layernorm2(ctx, bts, std::move(res_ffn),
                                    w.LN2_gamma, w.LN2_beta, w.eps,
                                    /*fuse_affine=*/true);
    res_ffn.clear(); res_ffn.shrink_to_fit();   // moved-from
    log_stage("ffn_layernorm2 (LN2)", ln2_out[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("LN2_out", ln2_out, ctx, batch, seq_len);

    return ln2_out;
}

namespace {

// Hard LN2 layers (wide Chebyshev invsqrt). The UNION of layers whose per-token
// LN2 variance exceeds the narrow deg-1 basin on ANY GLUE task. Easy = {0,1,11}.
//
// LEVEL-NEUTRAL note: bert_ln2_wide and bert_ln2_l2 have IDENTICAL level budgets
// (same u-BTS + 2 partial BTS, n_h@L=15 / a_h@L=14). The ONLY difference is the
// invsqrt init (narrow = affine basin var≲12, wide = deg-6 Chebyshev/Clenshaw over
// [0.5,3500] when HI3500). Switching a layer narrow→wide adds NO BTS / NO level.
//
// Env OBELISK_LN2WIDE_L11=1 routes layer 11 through the wide block (A/B lever).
// MEASURED (RTE): L11 LN2-input (res_ffn) per-token var maxes at 11.4
// (mean 1.23, p999 4.8) — ENTIRELY inside the narrow basin (affine init r0<0 only
// for var>12.03), so wide and narrow are equivalent at L11. HE run confirmed:
// wide L11 cos_a=0.6168 vs narrow 0.6167 (no change). The L10→L11 cos drop is NOT
// the LN2 invsqrt; it is accumulated upstream he_inv/softmax error. Default OFF
// keeps existing behaviour bit-identical; left as a per-task probe lever.
inline bool ln2_wide_l11_enabled() {
    const char* v = std::getenv("OBELISK_LN2WIDE_L11");
    return v && *v && std::string(v) != "0";
}
inline bool is_hard_ln2(std::size_t layer_id) {
    if (layer_id == 11) return ln2_wide_l11_enabled();
    return layer_id >= 2 && layer_id <= 10;   // {2,3,4,5,6,7,8,9,10}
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
    auto t = std::chrono::system_clock::now();
    modswitch_tensor_to_L(ctx, in.n, kLevelEntry);
    // a is the residual operand; residual_addition modswitches it down to L=1
    // internally, so it only needs level ≥ 1. Keep it at ≤ kLevelEntry — never
    // RAISE it. In the TRUE ciphertext cascade the previous layer's a-output
    // arrives at L=14 (< kLevelEntry); force-switching to 15 would throw
    // (modswitch can't add moduli). When a is already ≤ kLevelEntry, leave it.
    if (in.a[0].coeff_modulus_size() > kLevelEntry) {
        modswitch_tensor_to_L(ctx, in.a, kLevelEntry);
    }
    log_stage("chain: modswitch in → L_entry", in.n[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("L1_in_n", in.n, ctx, batch, seq_len);
    dump_tensor_npy("L1_in_a", in.a, ctx, batch, seq_len);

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
    if (trace_enabled()) {
        std::cout << "  [chain] layer " << layer_id << " key_mask="
                  << (key_mask ? "SET (size " + std::to_string(key_mask->size()) + ")"
                               : "nullptr (unmasked)")
                  << " → attention_full_chain → softmax\n";
    }
    t = std::chrono::system_clock::now();
    blocks::LnDual ln1 = attention_full_chain(ctx, bts,
                                              std::move(in.n), std::move(in.a),
                                              aw, cfg, batch, seq_len,
                                              layer_id, w.eps, key_mask);
    in.n.clear(); in.n.shrink_to_fit();
    in.a.clear(); in.a.shrink_to_fit();
    log_stage("chain: attention → LN1 (dual)", ln1.a[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // FFN consumes the normalized n1 (folded W_inter path). single_layer's
    // (non-chain) FFN runs from the L=14 LN1 output; n1 is one level higher
    // (L=15), so drop it to L=14 to keep the FFN level schedule identical
    // (intermediate 14→13, gelu 13→3, final 3→2). a1 (L=14) is the ResFFN
    // residual operand, modswitched to L=2 now.
    t = std::chrono::system_clock::now();
    Tensor n1 = std::move(ln1.n);
    modswitch_tensor_to_L(ctx, n1, /*L=*/14);
    Tensor a1_skip = std::move(ln1.a);
    modswitch_tensor_to_L(ctx, a1_skip, kLevelPreLN2);
    log_stage("chain: n1→L14, a1 skip→L2", n1[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());

    // ─── 2. ffn_intermediate (FC1) → L=14 → 13 ────────────────────────────
    const std::size_t H_inter = w.W_inter.H_out;
    t = std::chrono::system_clock::now();
    Tensor y_inter = ffn_intermediate(ctx, n1, w.W_inter, H_inter);
    n1.clear(); n1.shrink_to_fit();
    log_stage("chain: ffn_intermediate", y_inter[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    // NOTE: y_inter is the FOLDED FC1 output = Inter/64 (W_inter ×1/64). The
    // plaintext reference's `s` (pre-GELU) is exactly this. Multiply by 64 in
    // Python to recover the true Inter for the [-64,150] fit-window check.
    dump_tensor_npy("L1_inter_folded", y_inter, ctx, batch, seq_len);

    // ─── 3. ffn_gelu → L=13 → 3 ──────────────────────────────────────────
    t = std::chrono::system_clock::now();
    Tensor gelu_out = ffn_gelu(ctx, std::move(y_inter), w.b_inter);
    y_inter.clear(); y_inter.shrink_to_fit();
    log_stage("chain: ffn_gelu", gelu_out[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("L1_gelu", gelu_out, ctx, batch, seq_len);

    // ─── 4. ffn_final (FC2) → L=3 → 2, + b_outer ──────────────────────────
    t = std::chrono::system_clock::now();
    Tensor y_outer = ffn_final(ctx, gelu_out, w.W_outer, H);
    gelu_out.clear(); gelu_out.shrink_to_fit();
    blocks::bias_add_inplace(ctx, y_outer, w.b_outer);
    log_stage("chain: ffn_final (+b_outer)", y_outer[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("L1_ffn_final", y_outer, ctx, batch, seq_len);

    // ─── 5. ResFFN = (FC2 + b_outer) + a1_skip @ L=2 ──────────────────────
    t = std::chrono::system_clock::now();
    Tensor res_ffn = ffn_residual_addition(ctx, std::move(a1_skip), y_outer);
    y_outer.clear(); y_outer.shrink_to_fit();
    a1_skip.clear(); a1_skip.shrink_to_fit();
    log_stage("chain: residual ResFFN", res_ffn[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("L1_res_ffn", res_ffn, ctx, batch, seq_len);

    // ─── 6. LN2 DUAL — narrow / wide by layer_id → (n2 @ L=15, a2 @ L=14) ──
    t = std::chrono::system_clock::now();
    blocks::LnDual ln2;
    if (is_hard_ln2(layer_id)) {
        ln2 = blocks::bert_ln2_wide::bert_ln_wide_dual(
            ctx, bts, res_ffn, w.LN2_gamma, w.LN2_beta, w.eps);
    } else {
        ln2 = blocks::bert_ln2_l2::bert_ln_l2_dual(
            ctx, bts, res_ffn, w.LN2_gamma, w.LN2_beta, w.eps);
    }
    res_ffn.clear(); res_ffn.shrink_to_fit();
    log_stage(is_hard_ln2(layer_id) ? "chain: LN2 (wide, dual)"
                                    : "chain: LN2 (narrow, dual)",
              ln2.a[0].coeff_modulus_size(),
              std::chrono::duration<double>(std::chrono::system_clock::now() - t).count());
    dump_tensor_npy("L1_n2", ln2.n, ctx, batch, seq_len);
    dump_tensor_npy("L1_a2", ln2.a, ctx, batch, seq_len);

    return ln2;
}

}  // namespace obelisk::pipeline

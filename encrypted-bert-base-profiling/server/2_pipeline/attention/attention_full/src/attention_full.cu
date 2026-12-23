// pipeline::attention_full — full attention composite:
// QKV → QK^T → softmax → SM·V → W_O → +residual → BTS#1 → LayerNorm1.
// See attention_full.cuh for the I/O contract.
#include "attention_full.cuh"

#include "bert_ln_l16.cuh"   // blocks::bert_ln_l16::bert_ln_dual (chain LN1)
#include "bias_add.cuh"
#include "bts_attn.cuh"
#include "encode_scalar.cuh" // primitives::encode_scalar (PMUL scalar fold)
#include "layernorm1.cuh"
#include "phantom.h"   // mod_switch_to_next_inplace, multiply_plain_inplace, rescale_to_next_inplace
#include "qkt.cuh"
#include "qkv_projection.cuh"
#include "residual_addition.cuh"
#include "self_output_projection.cuh"
#include "sm_v.cuh"
#include "softmax.cuh"      // pipeline::softmax (per-head dispatch wrapper)

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace obelisk::pipeline {
namespace { std::size_t smv_target_L() {
    if (const char* e = std::getenv("OBELISK_SOFTMAX_TARGET_L")) { long v=std::atol(e); if (v>=1) return (std::size_t)v; }
    return 3; } }

namespace {

// Read OBELISK_BTS1_PRESCALE once (matching bts_attn.cu and bert_model.cu).
double attn_read_prescale() {
    static const double val = [] {
        const char* e = std::getenv("OBELISK_BTS1_PRESCALE");
        if (!e) return 1.0;
        const double v = std::atof(e);
        return (v > 0.0) ? v : 1.0;
    }();
    return val;
}

}  // namespace

Tensor attention_full(CkksContext&             ctx,
                      Bts&                     bts,
                      Tensor                   X,
                      const AttentionWeights&  w,
                      const AttentionConfig&   cfg,
                      std::size_t              batch,
                      std::size_t              seq_len,
                      std::size_t              layer_id,
                      double                   ln1_eps,
                      const std::vector<double>* key_mask) {
    if (X.empty()) {
        throw std::runtime_error("attention_full: empty X");
    }
    // Reuse BTS's full-elt galois keys for qkt + sm_v rotations. Calling
    // ctx.galois_key(steps) here would generate a fresh key for only those
    // steps, silently invalidating the index→key mapping inside Bts's
    // already-built key_galois_tool_.
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();   // pre-materialize

    // ── 1. QKV projection ────────────────────────────────────────────
    // V is born high (full input level) like Q/K — the low-level-projection
    // micro-opt (v_target_L>0) is NOT bit-identical and is left OFF. The
    // memory win comes from the bit-identical V-park below instead.
    QKV qkv = qkv_projection(ctx, X, *w.W_Q, *w.W_K, *w.W_V, cfg,
                             /*v_target_L=*/0);

    // ── 2. bias_add(Q, K, V) — level-preserving plain adds ──────────
    blocks::bias_add_inplace(ctx, qkv.q, *w.b_Q);
    blocks::bias_add_inplace(ctx, qkv.k, *w.b_K);
    blocks::bias_add_inplace(ctx, qkv.v, *w.b_V);

    // ── 2b. V memory-park — modswitch V down to the softmax output level NOW.
    // V's only consumer is sm_v (after softmax); parking here keeps V small
    // (L=smv_target_L) through the softmax window — the peak-memory span where
    // QK^T heads + probs co-live. BIT-IDENTICAL to a pre-sm_v descent:
    // softmax/qkt never touch V, and modswitch is exact. smv_target_L() is the
    // single source of truth shared with softmax's target_output_L ⇒
    // V.L == probs.L at sm_v (the pre-sm_v alignment loop is a no-op safety net).
    {
        const std::size_t v_park_L = smv_target_L();
        for (auto& ct : qkv.v) {
            while (ct.coeff_modulus_size() > v_park_L) {
                mod_switch_to_next_inplace(ctx.context(), ct);
            }
        }
    }

    // ── 3. QKT — col → anti-diag per head ────────────────────────────
    std::vector<Tensor> logits = qkt(ctx, std::move(qkv.q), std::move(qkv.k),
                                     cfg, batch, seq_len, /*n_streams=*/1);
    qkv.q.clear(); qkv.q.shrink_to_fit();   // Q done

    // ── 4. Softmax per head — diag → diag (pipeline wrapper handles per-head dispatch)
    std::vector<Tensor> probs = softmax(ctx, bts, std::move(logits),
                                        cfg, batch, seq_len, layer_id,
                                        /*qk_folded_in_weights=*/true,
                                        /*target_output_L=*/smv_target_L(),
                                        key_mask);

    // ── 5. sm_v — diag + col → col ───────────────────────────────────
    // Snap scales (sm_v::check_inputs requires strict eq) and modswitch V
    // down to Probs's level.
    const double canonical = ctx.params().scale;
    for (auto& head_row : probs) for (auto& ct : head_row) ct.set_scale(canonical);
    for (auto& ct : qkv.v) ct.set_scale(canonical);
    {
        const std::size_t L_target = probs[0][0].coeff_modulus_size();
        while (qkv.v[0].coeff_modulus_size() > L_target) {
            for (auto& ct : qkv.v) {
                mod_switch_to_next_inplace(ctx.context(), ct);
            }
        }
    }
    Tensor attn_out = sm_v(ctx, std::move(probs), std::move(qkv.v),
                           cfg, batch, seq_len);

    // ── 6. self_output_projection — matmul(W_O) + bias_add(b_O) ──────
    Tensor y_o = self_output_projection(ctx, attn_out, *w.W_O, *w.b_O,
                                        cfg.hidden());
    attn_out.clear(); attn_out.shrink_to_fit();

    // ── 7. residual_addition — X + Y_O (X modswitched internally) ────
    // PRESCALE: same 1/P PMUL on the residual operand as in attention_full_chain.
    {
        const double prescale = attn_read_prescale();
        if (prescale != 1.0) {
            const double inv_P = 1.0 / prescale;
            const auto& pctx = ctx.context();
            const double canonical_scale = ctx.params().scale;
            for (auto& ct : X) {
                PhantomPlaintext pt = primitives::encode_scalar(
                    ctx, inv_P, ct.chain_index(), canonical_scale);
                multiply_plain_inplace(pctx, ct, pt);
                rescale_to_next_inplace(pctx, ct);
                ct.set_scale(canonical_scale);
            }
        }
    }
    Tensor res_attn = residual_addition(ctx, std::move(X), y_o);
    y_o.clear(); y_o.shrink_to_fit();

    // ── 8. bts_attn — L=1 → L=L_post_bts (~16) ──────────────────────
    res_attn = bts_attn(ctx, bts, std::move(res_attn));

    // ── 9. layernorm1 — col → col ────────────────────────────────────
    Tensor ln1 = layernorm1(ctx, bts, std::move(res_attn), *w.LN1_gamma, *w.LN1_beta,
                            ln1_eps);
    return ln1;
}

blocks::LnDual attention_full_chain(CkksContext&             ctx,
                                    Bts&                     bts,
                                    Tensor                   X_n,
                                    Tensor                   X_a,
                                    const AttentionWeights&  w,
                                    const AttentionConfig&   cfg,
                                    std::size_t              batch,
                                    std::size_t              seq_len,
                                    std::size_t              layer_id,
                                    double                   ln1_eps,
                                    const std::vector<double>* key_mask) {
    if (X_n.empty() || X_a.empty()) {
        throw std::runtime_error("attention_full_chain: empty X_n/X_a");
    }
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    // ── 1. QKV projection — consumes X_n (normalized, folded path) ───────
    // V born high like Q/K; low-level-projection micro-opt (v_target_L>0) left
    // OFF (not bit-identical). See the non-chain path above for the rationale.
    QKV qkv = qkv_projection(ctx, X_n, *w.W_Q, *w.W_K, *w.W_V, cfg,
                             /*v_target_L=*/0);
    X_n.clear(); X_n.shrink_to_fit();

    // ── 2. bias_add(Q, K, V) ──────────────────────────────────────────
    blocks::bias_add_inplace(ctx, qkv.q, *w.b_Q);
    blocks::bias_add_inplace(ctx, qkv.k, *w.b_K);
    blocks::bias_add_inplace(ctx, qkv.v, *w.b_V);

    // ── 2b. V memory-park — modswitch V to the softmax output level NOW.
    // Bit-identical to the pre-sm_v descent (softmax/qkt never touch V; modswitch
    // is exact), but keeps V small (L=smv_target_L) through the softmax window.
    // smv_target_L() is shared with softmax's target_output_L ⇒ V.L == probs.L
    // at sm_v. See the non-chain path above for the full rationale.
    {
        const std::size_t v_park_L = smv_target_L();
        for (auto& ct : qkv.v) {
            while (ct.coeff_modulus_size() > v_park_L) {
                mod_switch_to_next_inplace(ctx.context(), ct);
            }
        }
    }

    // ── 3. QKT ─────────────────────────────────────────────────────────
    std::vector<Tensor> logits = qkt(ctx, std::move(qkv.q), std::move(qkv.k),
                                     cfg, batch, seq_len, /*n_streams=*/1);
    qkv.q.clear(); qkv.q.shrink_to_fit();

    // ── 4. Softmax per head ────────────────────────────────────────────
    std::vector<Tensor> probs = softmax(ctx, bts, std::move(logits),
                                        cfg, batch, seq_len, layer_id,
                                        /*qk_folded_in_weights=*/true,
                                        /*target_output_L=*/smv_target_L(),
                                        key_mask);

    // ── 5. sm_v ────────────────────────────────────────────────────────
    const double canonical = ctx.params().scale;
    for (auto& head_row : probs) for (auto& ct : head_row) ct.set_scale(canonical);
    for (auto& ct : qkv.v) ct.set_scale(canonical);
    {
        const std::size_t L_target = probs[0][0].coeff_modulus_size();
        while (qkv.v[0].coeff_modulus_size() > L_target) {
            for (auto& ct : qkv.v) {
                mod_switch_to_next_inplace(ctx.context(), ct);
            }
        }
    }
    Tensor attn_out = sm_v(ctx, std::move(probs), std::move(qkv.v),
                           cfg, batch, seq_len);

    // ── 6. self_output_projection ──────────────────────────────────────
    Tensor y_o = self_output_projection(ctx, attn_out, *w.W_O, *w.b_O,
                                        cfg.hidden());
    attn_out.clear(); attn_out.shrink_to_fit();

    // ── 7. residual_addition — X_a + Y_O (X_a modswitched internally) ───
    //
    // PRESCALE: when OBELISK_BTS1_PRESCALE=P>1, divide X_a by P here via
    // PMUL(1/P) + rescale (consuming one level).  This ensures both addends of
    // res_attn are scaled by 1/P (Y_O is already 1/P via W_O/b_O load fold),
    // so every res_attn slot value is (original)/P entering the BTS.  After the
    // BTS, bts_attn multiplies back by P to restore magnitude.
    // X_a is at L ≥ 2 at this point (arrives at ~L=14; residual_addition then
    // modswitches it down to Y_O.L=1), so PMUL+rescale is safe.
    // Default path (prescale==1.0): fully unchanged.
    {
        const double prescale = attn_read_prescale();
        if (prescale != 1.0) {
            const double inv_P = 1.0 / prescale;
            const auto& pctx = ctx.context();
            const double canonical_scale = ctx.params().scale;
            for (auto& ct : X_a) {
                // encode_scalar at X_a's current chain index, scale = canonical.
                // multiply_plain_inplace: output scale = ct.scale × canonical.
                // rescale_to_next_inplace: drops one modulus, output scale ≈ canonical.
                PhantomPlaintext pt = primitives::encode_scalar(
                    ctx, inv_P, ct.chain_index(), canonical_scale);
                multiply_plain_inplace(pctx, ct, pt);
                rescale_to_next_inplace(pctx, ct);
                ct.set_scale(canonical_scale);  // snap post-rescale ULP drift
            }
        }
    }
    Tensor res_attn = residual_addition(ctx, std::move(X_a), y_o);
    y_o.clear(); y_o.shrink_to_fit();

    // ── 8. bts_attn ────────────────────────────────────────────────────
    res_attn = bts_attn(ctx, bts, std::move(res_attn));

    // ── 9. layernorm1 DUAL — (n1, a1) ──────────────────────────────────
    blocks::LnDual ln1 = blocks::bert_ln_l16::bert_ln_dual(
        ctx, bts, std::move(res_attn), *w.LN1_gamma, *w.LN1_beta, ln1_eps);
    return ln1;
}

}  // namespace obelisk::pipeline

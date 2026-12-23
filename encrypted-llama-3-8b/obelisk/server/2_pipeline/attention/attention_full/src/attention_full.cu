#include "attention_full.cuh"

#include "bert_ln_l16.cuh"   // blocks::bert_ln_l16::bert_ln_dual (chain LN1)
#include "bias_add.cuh"
#include "bts_attn.cuh"
#include "ct_io.cuh"   // obelisk::io::save_tensor (OBELISK_DUMP_QKT capture)
#include "encode_scalar.cuh" // primitives::encode_scalar (PMUL scalar fold)
#include "layernorm1.cuh"
#include "phantom.h"   // mod_switch_to_next_inplace, multiply_plain_inplace, rescale_to_next_inplace
#include "qkt.cuh"
#include "qkv_projection.cuh"
#include "residual_addition.cuh"
#include "self_output_projection.cuh"
#include "sm_v.cuh"
#include "softmax.cuh"      // pipeline::softmax (per-head dispatch wrapper)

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

#include <cuda_runtime.h>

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

// TEMP debug dump (env-gated by OBELISK_SINGLE_LAYER_DUMP), mirrors the writer
// in single_layer.cu so the attention-internal col-packed stages can be diffed
// against the plaintext layer-1 reference.
void dump_attn_npy(const char* tag, const std::vector<PhantomCiphertext>& cts,
                   CkksContext& ctx, std::size_t batch, std::size_t seq_len) {
    const char* env = std::getenv("OBELISK_SINGLE_LAYER_DUMP");
    if (!env || !*env || std::string(env) == "0") return;
    if (cts.empty()) return;
    const std::size_t hidden = cts.size();
    std::cout << "  [dump] " << tag << ": decrypting " << hidden << " ct\n";
    auto flat = decrypt_tensor(ctx, cts, batch, seq_len);
    if (flat.size() != batch * seq_len * hidden) {
        std::cerr << "  [dump] " << tag << " size mismatch\n";
        return;
    }
    const std::string path = std::string("/tmp/obelisk_") + tag + ".npy";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) { std::cerr << "  [dump] cannot open " << path << "\n"; return; }
    std::ostringstream hdr;
    hdr << "{'descr': '<f8', 'fortran_order': False, 'shape': ("
        << batch << ", " << seq_len << ", " << hidden << "), }";
    std::string header = hdr.str();
    while ((10 + header.size() + 1) % 64 != 0) header += ' ';
    header += '\n';
    const std::uint8_t magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    out.write(reinterpret_cast<const char*>(magic), 6);
    const std::uint8_t ver[2] = {1, 0};
    out.write(reinterpret_cast<const char*>(ver), 2);
    const std::uint16_t hlen = static_cast<std::uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(flat.data()),
              static_cast<std::streamsize>(flat.size() * sizeof(double)));
    out.close();
    std::cout << "  [dump] wrote " << path << "\n";
}
// Finer per-sub-stage timing, gated by OBELISK_SINGLE_LAYER_TRACE (shared with
// single_layer so one traced run gives the full attention breakdown).
struct SubTimer {
    bool on;
    std::chrono::system_clock::time_point t0;
    SubTimer() {
        const char* v = std::getenv("OBELISK_SINGLE_LAYER_TRACE");
        on = v && *v && std::string(v) != "0";
        t0 = std::chrono::system_clock::now();
    }
    void lap(const char* tag) {
        if (!on) { t0 = std::chrono::system_clock::now(); return; }
        const double dt = std::chrono::duration<double>(
            std::chrono::system_clock::now() - t0).count();
        std::cout << "    [attn] " << std::setw(22) << std::left << tag
                  << " elapsed=" << std::fixed << std::setprecision(2) << dt
                  << " s\n" << std::defaultfloat;
        t0 = std::chrono::system_clock::now();
    }
};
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
    // already-built key_galois_tool_. (Same fix as single_layer.)
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();   // pre-materialize
    SubTimer st;

    // ── 1. QKV projection ────────────────────────────────────────────
    // V is born high (full input level) like Q/K — the low-level-projection
    // micro-opt (v_target_L>0) is NOT bit-identical and is left OFF (it broke
    // cos→0.58 for ~0 latency gain; BTS-dominated). The memory win comes from
    // the bit-identical V-park below instead.
    QKV qkv = qkv_projection(ctx, X, *w.W_Q, *w.W_K, *w.W_V, cfg,
                             /*v_target_L=*/0);

    // ── 2. bias_add(Q, K, V) — level-preserving plain adds ──────────
    blocks::bias_add_inplace(ctx, qkv.q, *w.b_Q);
    blocks::bias_add_inplace(ctx, qkv.k, *w.b_K);
    blocks::bias_add_inplace(ctx, qkv.v, *w.b_V);
    st.lap("qkv+bias");

    // ── 2b. V memory-park — modswitch V down to the softmax output level NOW.
    // V's only consumer is sm_v (after softmax). The pre-sm_v block already
    // modswitches V down to probs's level; doing it HERE instead means V is
    // small (L=smv_target_L) through the softmax window — the peak-memory span
    // where QK^T heads + probs co-live. BIT-IDENTICAL to the pre-sm_v descent:
    // softmax/qkt never touch V, and modswitch is exact (drops only moduli the
    // value never needs). smv_target_L() is the single source of truth shared
    // with softmax's target_output_L below ⇒ V.L == probs.L at sm_v (the
    // pre-sm_v alignment loop becomes a no-op safety net).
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
    st.lap("qkt");

    // ── 4. Softmax per head — diag → diag (pipeline wrapper handles per-head dispatch)
    std::vector<Tensor> probs = softmax(ctx, bts, std::move(logits),
                                        cfg, batch, seq_len, layer_id,
                                        /*qk_folded_in_weights=*/true,
                                        /*target_output_L=*/smv_target_L(),
                                        key_mask);
    st.lap("softmax (12 BTS)");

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
    st.lap("sm_v");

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
    st.lap("W_O+residual");

    // ── 8. bts_attn — L=1 → L=L_post_bts (~16) ──────────────────────
    res_attn = bts_attn(ctx, bts, std::move(res_attn));
    st.lap("BTS#1 (768 boot)");

    // ── 9. layernorm1 — col → col ────────────────────────────────────
    Tensor ln1 = layernorm1(ctx, bts, std::move(res_attn), *w.LN1_gamma, *w.LN1_beta,
                            ln1_eps);
    st.lap("layernorm1");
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
    SubTimer st;

    // ── 1. QKV projection — consumes X_n (normalized, folded path) ───────
    // V born high like Q/K; low-level-projection micro-opt (v_target_L>0) left
    // OFF (not bit-identical, broke cos→0.58). Memory win = bit-identical V-park
    // below. See the non-chain path above for the rationale.
    QKV qkv = qkv_projection(ctx, X_n, *w.W_Q, *w.W_K, *w.W_V, cfg,
                             /*v_target_L=*/0);
    X_n.clear(); X_n.shrink_to_fit();

    // ── 2. bias_add(Q, K, V) ──────────────────────────────────────────
    blocks::bias_add_inplace(ctx, qkv.q, *w.b_Q);
    blocks::bias_add_inplace(ctx, qkv.k, *w.b_K);
    blocks::bias_add_inplace(ctx, qkv.v, *w.b_V);
    st.lap("qkv+bias");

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
    st.lap("qkt");
    // ── QKT CAPTURE (debug harness, env OBELISK_DUMP_QKT=<dir>) ──────────
    // Save the REAL per-head QK^T ciphertext (the exact softmax input the
    // cascade feeds at this layer) to <dir>/qkt_h<NN>.ctbin, then exit. This
    // lets --sm2-realdata-check iterate the layer-2 softmax (~40 s) on the
    // genuine cascade input WITHOUT re-running the ~50 s QKV+QKT each time.
    // Capture happens BEFORE softmax so the doomed sm2 call is skipped.
    if (const char* dump_dir = std::getenv("OBELISK_DUMP_QKT")) {
        if (*dump_dir && std::string(dump_dir) != "0") {
            cudaDeviceSynchronize();   // ct_io race guard
            const std::size_t L_qkt = logits[0][0].coeff_modulus_size();
            std::cout << "[dump-qkt] capturing real layer-" << layer_id
                      << " QK^T: " << logits.size() << " heads × "
                      << logits[0].size() << " ct at L=" << L_qkt
                      << " → " << dump_dir << "/qkt_h<NN>.ctbin\n";
            for (std::size_t h = 0; h < logits.size(); ++h) {
                std::ostringstream name;
                name << dump_dir << "/qkt_h" << std::setw(2)
                     << std::setfill('0') << h << ".ctbin";
                io::save_tensor(name.str(), logits[h]);
            }
            cudaDeviceSynchronize();
            std::cout << "[dump-qkt] DONE — saved " << logits.size()
                      << " head ctbin files; skipping softmax (exit clean)\n";
            throw std::runtime_error(
                "OBELISK_DUMP_QKT: QK^T captured, intentional early exit "
                "(this throw is expected — the ctbin is saved)");
        }
    }
    // ── QKT SCORE TABLE (debug harness, env OBELISK_QKT_SCORE_CSV=<path>) ──
    // Decrypt the REAL per-head QK^T ciphertext, convert the FOLDED value back
    // to the true attention logit (score = QK^T/√HD = folded · denom, denom=64
    // for layer 2 else 32 — the qk_matrix_fold_scale fold), compute the masked
    // per-head score min/max over real key slots, append CSV rows, then exit
    // cleanly. Reuses the saved-ct cascade input so it is ~qkv+qkt (~50 s) only.
    if (const char* csv_path = std::getenv("OBELISK_QKT_SCORE_CSV")) {
        if (*csv_path && std::string(csv_path) != "0") {
            cudaDeviceSynchronize();
            const double denom = (layer_id == 2) ? 64.0 : 32.0;
            const std::size_t NH = logits.size();
            std::cout << "[qkt-score] layer " << layer_id << ": decrypting "
                      << NH << " heads, denom=" << denom
                      << " → " << csv_path << "\n";
            // Append rows (header written once by the driver).
            std::ofstream out(csv_path, std::ios::app);
            out << std::setprecision(10);
            for (std::size_t h = 0; h < NH; ++h) {
                // decrypt head h: flat[(b*seq+sq)*seq + i] = QKT_folded[b,sq,(sq+i)%seq]
                std::vector<double> flat =
                    decrypt_tensor(ctx, logits[h], batch, seq_len);
                double smin =  1e300, smax = -1e300;
                bool any = false;
                for (std::size_t b = 0; b < batch; ++b) {
                    for (std::size_t sq = 0; sq < seq_len; ++sq) {
                        for (std::size_t i = 0; i < seq_len; ++i) {
                            const std::size_t sk = (sq + i) % seq_len;
                            // mask is key-position packed: slot[sk·batch + b]
                            if (key_mask) {
                                const double m = (*key_mask)[sk * batch + b];
                                if (m == 0.0) continue;
                            }
                            const double score =
                                flat[(b * seq_len + sq) * seq_len + i] * denom;
                            if (score < smin) smin = score;
                            if (score > smax) smax = score;
                            any = true;
                        }
                    }
                }
                if (!any) { smin = 0.0; smax = 0.0; }
                out << layer_id << "," << h << "," << smin << "," << smax << "\n";
                std::cout << "  [qkt-score] L" << layer_id << " h" << std::setw(2)
                          << h << "  score_min=" << std::setw(12) << smin
                          << "  score_max=" << std::setw(12) << smax << "\n";
            }
            out.flush();
            out.close();
            cudaDeviceSynchronize();
            std::cout << "[qkt-score] DONE — layer " << layer_id
                      << " rows appended; skipping rest of layer (exit clean)\n";
            throw std::runtime_error(
                "OBELISK_QKT_SCORE_CSV: QK^T scores recorded, intentional early "
                "exit (this throw is expected — the CSV row is saved)");
        }
    }
    // TEMP: dump head-3 QKᵀ logits (anti-diag packed; head 3 is the diverging
    // head — σ_min sits at the he_inv epsilon floor). + head 0 (clean baseline).
    dump_attn_npy("L1_qkt_h3", logits[3], ctx, batch, seq_len);
    dump_attn_npy("L1_qkt_h0", logits[0], ctx, batch, seq_len);
    // TEMP: dump V (col-packed, post-bias) for sm_v input check.
    dump_attn_npy("L1_V", qkv.v, ctx, batch, seq_len);

    // ── 4. Softmax per head ────────────────────────────────────────────
    std::vector<Tensor> probs = softmax(ctx, bts, std::move(logits),
                                        cfg, batch, seq_len, layer_id,
                                        /*qk_folded_in_weights=*/true,
                                        /*target_output_L=*/smv_target_L(),
                                        key_mask);
    st.lap("softmax (12 BTS)");
    // TEMP: dump head-3 (diverging) + head-0 (clean) softmax probs.
    dump_attn_npy("L1_probs_h3", probs[3], ctx, batch, seq_len);
    dump_attn_npy("L1_probs_h0", probs[0], ctx, batch, seq_len);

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
    st.lap("sm_v");
    dump_attn_npy("L1_attn_out", attn_out, ctx, batch, seq_len);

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
    st.lap("W_O+residual");

    // ── 8. bts_attn ────────────────────────────────────────────────────
    res_attn = bts_attn(ctx, bts, std::move(res_attn));
    st.lap("BTS#1 (768 boot)");

    // ── 9. layernorm1 DUAL — (n1, a1) ──────────────────────────────────
    dump_attn_npy("L1_res_attn", res_attn, ctx, batch, seq_len);
    blocks::LnDual ln1 = blocks::bert_ln_l16::bert_ln_dual(
        ctx, bts, std::move(res_attn), *w.LN1_gamma, *w.LN1_beta, ln1_eps);
    st.lap("layernorm1 (dual)");
    dump_attn_npy("L1_n1", ln1.n, ctx, batch, seq_len);
    dump_attn_npy("L1_a1", ln1.a, ctx, batch, seq_len);
    return ln1;
}

}  // namespace obelisk::pipeline

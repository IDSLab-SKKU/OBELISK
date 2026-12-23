// 2_pipeline/causal_attention — GQA decoder self-attention (LLaMA, Phase-3).
//
// Per-(kv-group)/per-head assembly of the validated Phase-3 leaves. The loop IS
// the memory lever (carried over from 3_models/bert/fused_layer.cu): Q/K/V
// slices, per-head scores and probs exist only inside one iteration, so the
// attention working set is per-(kv sub-group), not per-layer. GQA additionally
// shrinks the K/V side (num_kv_heads < num_heads).
//
// qkt_gqa / sm_v_gqa are implemented HERE as pipeline-local stages (NOT edits to
// 2_pipeline/attention/). They reuse blocks::matmul_ctct exactly like the BERT
// qkt/sm_v do — head slicing, the anti-diagonal cumulative stride-batch key
// rotation, and the GQA Q-base(h·HD) vs K-base(0, single kv head) split live
// here; the inner ct·ct dot does not.

#include "ct_io.cuh"   // io::tensor_to_host / ct_from_host (BTS host staging)
#include "causal_attention.cuh"

#include "attention_config.cuh"      // obelisk::AttentionConfig (causal_softmax cfg)
#include "causal_softmax.cuh"        // blocks::causal_softmax::softmax
#include "complex_pairing.cuh"       // primitives pack/unpack/half (FLB post-sm boot)
#include "matmul_ctct.cuh"           // blocks::matmul_ctct
#include "matmul_ptct.cuh"           // blocks::matmul_ptct (DevWeight overload)
#include "rope.cuh"                  // primitives::rope
#include "encode_scalar.cuh"         // primitives::encode_scalar (BOS-key shift)
#include "npy.cuh"                   // io::load_npy_f64 (boot DC tables)
#include <cmath>
#include "phantom.h"                 // multiply, add_inplace, relinearize_inplace,
                                     // rescale_to_next_inplace, rotate_vector_inplace,
                                     // mod_switch_to_next_inplace

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk::pipeline {

namespace {

std::vector<double> g_k0;          // [n_layers][kv_dim], BOS-key shift (empty = off)
std::size_t         g_k0_layers = 0;
std::size_t         g_k0_dim    = 0;

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_CAUSAL_ATTN_TRACE");
    return v && *v && std::string(v) != "0";
}

void stage_mem(const char* tag) {
    std::size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    std::cout << "  [ca-mem] " << tag << " used=" << std::fixed << std::setprecision(2)
              << (t - f) / (1024.0 * 1024.0 * 1024.0) << " GiB\n"
              << std::defaultfloat << std::flush;
}

// Modswitch a Tensor down to `target_L` limbs (no-op if already ≤).
void park_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    for (auto& ct : cts)
        while (ct.coeff_modulus_size() > target_L)
            mod_switch_to_next_inplace(ctx.context(), ct);
}

// C2 #22 (ACC_IN_PLACE): fold each head's ctx·W_O straight into `attn_acc` in
// bounded output blocks (blocks::matmul_ptct_accumulate) instead of materializing
// a fresh full H-ct partial and adding it — eliminates the full-width partial that
// co-resides with the accumulator. Byte-identical (same on-GPU W_rns, same per-d
// head-order sum). Default ON for the memory-tight decoder path; set
// OBELISK_DECODER_ACC_IN_PLACE=0 to revert to the materialize-then-add path.
bool acc_in_place_on() {
    const char* v = std::getenv("OBELISK_DECODER_ACC_IN_PLACE");
    return !v || (*v && std::string(v) != "0");
}

// C2 #27: reclaim reserved-but-free async-pool blocks so the per-sub-group
// attention working set (Q/logits/probs/ctxs) does not ratchet the pool high-water
// across the NKV·(GS/Nq) inner iterations — the same lever fused_layer applies via
// OBELISK_ATTN_HEAD_TRIM and ffn_llama applies per-chunk. Numerically inert. Master
// gate OBELISK_DECODER_POOL_TRIM (default ON, shared with decoder_layer/ffn_llama)
// with a per-attention sub-gate OBELISK_CAUSAL_ATTN_HEAD_TRIM (default ON).
bool pool_trim_on() {
    const char* v = std::getenv("OBELISK_DECODER_POOL_TRIM");
    return !v || (*v && std::string(v) != "0");
}
bool head_trim_on() {
    const char* v = std::getenv("OBELISK_CAUSAL_ATTN_HEAD_TRIM");
    return !v || (*v && std::string(v) != "0");
}
void pool_trim() {
    cudaDeviceSynchronize();
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    cudaMemPoolTrimTo(pool, 0);
}

// OBELISK_CAUSAL_ATTN_POST_SM_BTS=1 → after causal_softmax, bootstrap the (real)
// probs UP to the boot ceiling BEFORE sm_v, so a boot-fed LAYER can run the renorm
// softmax at a low L_in (13→L_out=2) without underflowing sm_v/W_O. Default OFF
// keeps the standalone L17-fresh path (softmax→3→sm_v→2→W_O→1) at 0.9999.
bool post_sm_bts_enabled() {
    const char* v = std::getenv("OBELISK_CAUSAL_ATTN_POST_SM_BTS");
    return v && *v && std::string(v) != "0";
}

// Bootstrap a real-valued Tensor to the boot ceiling. FLB-paired when
// OBELISK_BTS_PAIRED and the tensor is even-sized (probs are real → the P=1
// paired path from bts_attn: pack→boot→unpack, 2× fewer boots). unpack_pair
// yields 2a,2b (a ×2); two level-safe ways to absorb it depending on input level:
//   • L≥2 input: pre-×0.5 each ct (multiply_by_half, L2→L1) so the unpack ×2
//     lands back at canonical — output at the ceiling (L16). [UNCHANGED path]
//   • L1 input: no level to rescale for a pre-×0.5, so pack/boot/unpack at L1
//     (unpack → 2a,2b @ canonical, ceiling), then a POST-boot ×0.5 (multiply_by_
//     half on the just-refreshed ceiling ct: L16→L15) absorbs the unpack ×2 —
//     output at L15, CANONICAL scale. We snap to canonical (not the level-free
//     2×-post-scale trick real_project uses) because every caller (sm_v after
//     POST-SM, rmsnorm1 after BOUNDARY) does set_scale(canonical) downstream,
//     which would silently corrupt a 2×-scale ct by a factor of 2. The 1 level is
//     free (the boot just hit the ceiling) and L15 still funds sm_v (probs park
//     ≤L14) and rmsnorm (level guard L_in≥15). Odd size / pairing off → per-ct boot.
//
// OBELISK_DECODER_BTS_STREAM (default ON): process the FLB pairs ONE at a time
// (pack → boot → unpack → free) so only a single bootstrapped paired ct is
// resident, instead of the batched path that holds all nP boots at the ceiling
// (≈36 GiB for the 4096-ct hidden-wide BOOT#3) co-resident with X through the
// unpack. Pairs are independent ⇒ per-pair ordering is byte-identical. This is the
// memory lever that lets the hidden-wide boot fit a 96-GiB card (ports the BERT
// bts_attn OBELISK_BTS_PAIRED_STREAM path, default OFF there because BERT already
// fits and the batched path pipelines the boots slightly better). Set =0 to revert.
bool bts_stream_on() {
    const char* v = std::getenv("OBELISK_DECODER_BTS_STREAM");
    return !v || (*v && std::string(v) != "0");
}
// Optional per-pair pool trim (default OFF): 2048 sync+trims is heavy, and
// streaming already bounds the resident set — cudaMallocAsync reuses each pair's
// freed boot scratch within the pool so the high-water does not ratchet.
bool bts_pair_trim_on() {
    const char* v = std::getenv("OBELISK_DECODER_BTS_PAIR_TRIM");
    return v && *v && std::string(v) != "0";
}
// Pairs per chunk for the hidden-wide boot (bulk-trim boundary). Default 256; set
// OBELISK_DECODER_BTS_CHUNK. chunk≥nP (or 0) = fully batched; chunk=1 = per-pair.
std::size_t bts_chunk_size(std::size_t nP) {
    std::size_t c = 256;
    if (const char* v = std::getenv("OBELISK_DECODER_BTS_CHUNK")) {
        const long x = std::atol(v);
        if (x >= 1) c = static_cast<std::size_t>(x);
    }
    if (c == 0 || c > nP) c = nP;
    return c;
}
// Diagnostic (OBELISK_BOOT_MEM_PROBE=1): print settled live HBM at a tagged point
// so the hidden-wide boot's memory breakdown (input + boot working set + rebuilt
// output) can be measured, not estimated. Syncs first so cudaMemGetInfo is exact.
void boot_mem_probe(const char* tag) {
    static const bool on = std::getenv("OBELISK_BOOT_MEM_PROBE") != nullptr;
    if (!on) return;
    cudaDeviceSynchronize();
    std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    std::cout << "    [boot-mem] " << tag << " used=" << std::fixed << std::setprecision(2)
              << (t - f) / (1024.0 * 1024.0 * 1024.0) << " GiB\n" << std::defaultfloat << std::flush;
}
// Ablation timer (OBELISK_BOOT_TIMER=1, default off): wall time of each full-width boot_tensor call, synced at both ends.
// Call order per layer: BOOT#1, BOOT#3, then (B=3 only, harness) the boundary boot.
struct BootTimer {
    bool on; std::size_t n; const char* mode = "?"; std::chrono::steady_clock::time_point t0;
    explicit BootTimer(std::size_t n_) : on(std::getenv("OBELISK_BOOT_TIMER") != nullptr), n(n_) {
        if (on) { cudaDeviceSynchronize(); t0 = std::chrono::steady_clock::now(); }
    }
    ~BootTimer() {
        if (!on) return;
        cudaDeviceSynchronize();
        static int idx = 0;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "    [boot-time] call " << idx++ << " n_ct=" << n << " mode=" << mode << " s="
                  << std::fixed << std::setprecision(3) << s << std::defaultfloat << "\n" << std::flush;
    }
};
void boot_tensor(CkksContext& ctx, Bts& bts, Tensor& X) {
    BootTimer timer(X.size());
    boot_mem_probe("boot_tensor entry (input resident)");
    const auto&  pctx  = ctx.context();
    const double canon = ctx.params().scale;
    // all_ge_L2 selects the pre-×0.5 (L≥2) vs post-×0.5 (L1) pairing variant.
    bool all_ge_L2 = true;
    for (const auto& ct : X) if (ct.coeff_modulus_size() < 2) { all_ge_L2 = false; break; }
    const bool pairing = obelisk::primitives::bts_paired_enabled() && (X.size() % 2 == 0);
    if (pairing && all_ge_L2) {
        timer.mode = "paired(L>=2)";
        for (auto& ct : X) {
            while (ct.coeff_modulus_size() > 2) mod_switch_to_next_inplace(pctx, ct);
            if (ct.coeff_modulus_size() == 2)
                obelisk::primitives::multiply_by_half_inplace(ctx, ct);   // L2→L1, ×0.5
            else
                throw std::runtime_error("boot_tensor(paired): input below L2 — "
                                         "cannot absorb the unpack ×2 level-free");
            ct.set_scale(canon);
        }
        // Return the blocks freed by draining the (possibly hidden-wide) input to
        // the BTS floor BEFORE the boot rebuilds it. Otherwise the drained limbs
        // stay pool-reserved and co-reside with the boot's expansion — BOOT#1 of a
        // 73-GiB L15 tensor OOMs without this, while BOOT#3 (input already at L1)
        // does not. Numerically inert. Streamed boot then rebuilds into fresh room.
        if (pool_trim_on()) pool_trim();
        boot_mem_probe("after drain+trim (input@L1 + R1 + keys; boot WS not yet)");
        const std::size_t nP = X.size() / 2;
        // OBELISK_DECODER_BTS_HOST_STAGE=1 (default off): stage the drained L1 input
        // on host and bring each pair back just before pack_pair, so the rebuild to
        // the ceiling lands in a pool that holds no interleaved L1 blocks. Exact
        // byte copies, same operations in the same order.
        static const bool host_stage = [] {
            const char* v = std::getenv("OBELISK_DECODER_BTS_HOST_STAGE");
            return v && *v && std::string(v) != "0";
        }();
        io::HostTensor Xh;
        if (host_stage) {
            const std::size_t n = X.size();
            Xh = io::tensor_to_host(X);
            X.assign(n, PhantomCiphertext());
            if (pool_trim_on()) pool_trim();
            boot_mem_probe("after host staging of the L1 input");
            if (!bts_stream_on())
                for (std::size_t q = 0; q < n; ++q) X[q] = io::ct_from_host(Xh, q, ctx);
        }
        if (bts_stream_on()) {
            // Chunked boot: bulk pack → boot → unpack `chunk` pairs, then bulk-trim at
            // the chunk boundary. Bounds the drained-L1 remnants + per-pair alloc/free
            // churn that fragments the pool during the hidden-wide rebuild (measured
            // ~20 GiB excess over the live 65.6 GiB output) to one chunk's worth instead
            // of letting it accumulate across all nP pairs. chunk=nP is the batched path,
            // chunk=1 is per-pair. Default 256 (OBELISK_DECODER_BTS_CHUNK).
            const std::size_t chunk = bts_chunk_size(nP);
            for (std::size_t c = 0; c < nP; c += chunk) {
                const std::size_t e = (c + chunk < nP) ? (c + chunk) : nP;
                std::vector<PhantomCiphertext> Z(e - c);
                for (std::size_t p = c; p < e; ++p) {
                    if (host_stage) {
                        X[2*p]   = io::ct_from_host(Xh, 2*p,   ctx);
                        X[2*p+1] = io::ct_from_host(Xh, 2*p+1, ctx);
                    }
                    Z[p - c] = obelisk::primitives::pack_pair(ctx, X[2*p], X[2*p+1]);
                }
                for (auto& z : Z) { z.set_scale(canon); z = bts.apply(z); z.set_scale(canon); }
                for (std::size_t p = c; p < e; ++p) {
                    obelisk::primitives::unpack_pair(ctx, Z[p - c], bts.galois_keys(), X[2*p], X[2*p+1]);
                    X[2*p].set_scale(canon); X[2*p+1].set_scale(canon);   // unpack ×2 restores the ×0.5
                }
                Z.clear(); Z.shrink_to_fit();
                if (bts_pair_trim_on()) pool_trim();   // opt-in chunk-boundary trim (conflicts
                                                       // with a HIGH mempool release threshold)
                boot_mem_probe("after chunk (rebuilt so far, chunk Z freed)");
            }
        } else {
            std::vector<PhantomCiphertext> Z(nP);
            for (std::size_t p = 0; p < nP; ++p)
                Z[p] = obelisk::primitives::pack_pair(ctx, X[2*p], X[2*p+1]);
            for (auto& z : Z) { z.set_scale(canon); z = bts.apply(z); z.set_scale(canon); }
            for (std::size_t p = 0; p < nP; ++p)
                obelisk::primitives::unpack_pair(ctx, Z[p], bts.galois_keys(), X[2*p], X[2*p+1]);
            for (auto& ct : X) ct.set_scale(canon);      // unpack ×2 restores the ×0.5
        }
    } else if (pairing) {
        timer.mode = "paired(L1)";
        // L1-input paired path: at least one ct is at L1 (POST-SM probs / BOUNDARY
        // post_res1 in the 2-boot schedule). Drain ALL to the L1 floor, pack/boot/
        // unpack (→ 2a,2b @ canonical, ceiling), then post-boot ×0.5 → a @ L15.
        for (auto& ct : X) {
            while (ct.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, ct);
            ct.set_scale(canon);
        }
        if (pool_trim_on()) pool_trim();   // return the drain's freed blocks (see path above)
        const std::size_t nP = X.size() / 2;
        if (bts_stream_on()) {
            for (std::size_t p = 0; p < nP; ++p) {
                PhantomCiphertext z = obelisk::primitives::pack_pair(ctx, X[2*p], X[2*p+1]);
                z.set_scale(canon); z = bts.apply(z); z.set_scale(canon);
                obelisk::primitives::unpack_pair(ctx, z, bts.galois_keys(), X[2*p], X[2*p+1]);
                for (std::size_t q = 2*p; q < 2*p + 2; ++q) {
                    X[q].set_scale(canon);                                     // unpack → 2a @ ceiling
                    obelisk::primitives::multiply_by_half_inplace(ctx, X[q]);  // ×0.5 → a @ L15
                }
                if (bts_pair_trim_on()) pool_trim();
            }
        } else {
            std::vector<PhantomCiphertext> Z(nP);
            for (std::size_t p = 0; p < nP; ++p)
                Z[p] = obelisk::primitives::pack_pair(ctx, X[2*p], X[2*p+1]);
            for (auto& z : Z) { z.set_scale(canon); z = bts.apply(z); z.set_scale(canon); }
            for (std::size_t p = 0; p < nP; ++p)
                obelisk::primitives::unpack_pair(ctx, Z[p], bts.galois_keys(), X[2*p], X[2*p+1]);
            for (auto& ct : X) {
                ct.set_scale(canon);                                     // unpack → 2a @ canonical (ceiling)
                obelisk::primitives::multiply_by_half_inplace(ctx, ct);  // ×0.5 → a @ canonical, ceiling−1 (L15)
            }
        }
    } else if (obelisk::primitives::bts_real_project_enabled()) {
        // HRC-off ablation (OBELISK_BTS_PAIRED=0 OBELISK_BTS_REAL_PROJECT=1): one real boot per ct with the paired
        // path's drain, trim, host staging and chunking (chunk = 2 x pairs, the same ct count per chunk). A real boot
        // leaves an imaginary residue (~4.3e-4); z + conj(z) = 2 Re(z) removes it, so the input takes the paired
        // path's x0.5: before the boot at L>=2 (output L16), after it at L1 (output L15). Same output levels as paired.
        timer.mode = all_ge_L2 ? "real-proj(L>=2)" : "real-proj(L1)";
        for (auto& ct : X) {
            while (ct.coeff_modulus_size() > (all_ge_L2 ? 2u : 1u)) mod_switch_to_next_inplace(pctx, ct);
            if (all_ge_L2) obelisk::primitives::multiply_by_half_inplace(ctx, ct);   // L2 -> L1, x0.5
            ct.set_scale(canon);
        }
        if (pool_trim_on()) pool_trim();
        const std::size_t n = X.size();
        static const bool host_stage_rp = [] {
            const char* v = std::getenv("OBELISK_DECODER_BTS_HOST_STAGE");
            return v && *v && std::string(v) != "0";
        }();
        const bool stage = host_stage_rp && all_ge_L2;   // the paired path stages only its L>=2 variant
        io::HostTensor Xh;
        if (stage) {
            Xh = io::tensor_to_host(X);
            X.assign(n, PhantomCiphertext());
            if (pool_trim_on()) pool_trim();
        }
        const std::size_t chunk = 2 * bts_chunk_size((n + 1) / 2);
        for (std::size_t c = 0; c < n; c += chunk) {
            const std::size_t e = (c + chunk < n) ? (c + chunk) : n;
            for (std::size_t q = c; q < e; ++q) {
                if (stage) X[q] = io::ct_from_host(Xh, q, ctx);
                X[q].set_scale(canon); X[q] = bts.apply(X[q]); X[q].set_scale(canon);
                obelisk::primitives::real_project_double_inplace(ctx, X[q], bts.galois_keys());
                X[q].set_scale(canon);                                                  // 2 Re(z) restores the x0.5
                if (!all_ge_L2) obelisk::primitives::multiply_by_half_inplace(ctx, X[q]);   // L16 -> L15, x0.5
            }
            if (bts_pair_trim_on()) pool_trim();
        }
    } else {
        timer.mode = "real";
        for (auto& ct : X) {
            while (ct.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, ct);
            ct.set_scale(canon);
            ct = bts.apply(ct);
            ct.set_scale(canon);
        }
    }
}

// HRC (Homomorphic Rotation-free Complex) A/B toggles — port of the BERT
// OBELISK_QKT_COMPLEX / SMV_COMPLEX levers to the LLaMA GQA attention. Pack head-dim
// PAIRS {2p,2p+1} into one complex ct → halves both the per-row K/V rotations and
// the per-head ct·ct multiplies. causal mask (post-qkt) and GQA (K/V shared across a
// query sub-group) are orthogonal to the head-dim pairing, so the BERT trick transfers.
bool qkt_complex_enabled() {
    const char* v = std::getenv("OBELISK_CAUSAL_QKT_COMPLEX");
    return v && *v && std::string(v) != "0";
}
bool smv_complex_enabled() {
    const char* v = std::getenv("OBELISK_CAUSAL_SMV_COMPLEX");
    return v && *v && std::string(v) != "0";
}

// ── qkt_gqa — anti-diagonal Q·K^T with a single cumulative stride-batch key ──
// rotation shared across the sub-group's query heads (the BERT qkt lever, now
// across a GQA group). Q_sub holds `n_q` query heads (head hh at base hh·HD);
// K_g is ONE kv head (HD ct, base 0), copied here so the caller's K_g survives
// for the group's other sub-groups. Output: logits[hh][i] at L_in−1.
// HRC (OBELISK_CAUSAL_QKT_COMPLEX=1): pack head-dim pairs → HD/2 complex, halve
// rotations+mults; real_project_double gives 2·QK^T, cancelled by the caller's
// ½-fold of W_q → true QK^T at the canonical scale+level (drop-in with real path).
// VALIDATED: --llama-cascade 1 cos 0.997223 (= real path), −177 s/layer.
std::vector<Tensor> qkt_gqa(CkksContext&  ctx,
                            const Tensor& Q_sub,
                            const Tensor& K_g,
                            std::size_t   n_q,
                            std::size_t   HD,
                            std::size_t   batch,
                            std::size_t   seq_len) {
    const auto&  pctx         = ctx.context();
    const double output_scale = Q_sub[0].scale();
    auto&        rotk         = ctx.galois_key({static_cast<int>(batch)});
    const int    step         = static_cast<int>(batch);
    std::vector<Tensor> out(n_q);
    for (auto& row : out) row.resize(seq_len);

    // ── HRC complex-paired path ─────────────────────────────────────────────
    if (qkt_complex_enabled()) {
        const std::size_t HP = HD / 2;                          // pairs per head
        // K_g is ONE kv head → HP complex cts (shared across the sub-group, rotated).
        Tensor kp(HP);
        for (std::size_t p = 0; p < HP; ++p)
            kp[p] = obelisk::primitives::pack_pair(ctx, K_g[2*p], K_g[2*p+1]);
        // Q per query head → n_q·HP complex cts: q̃ = Q[a] − i·Q[b] (real, NOT rotated).
        Tensor qt(n_q * HP);
        for (std::size_t hh = 0; hh < n_q; ++hh)
            for (std::size_t p = 0; p < HP; ++p) {
                const std::size_t a = hh*HD + 2*p, b = a + 1;
                PhantomCiphertext ib = Q_sub[b];
                obelisk::primitives::multiply_by_i_inplace(ctx, ib);
                PhantomCiphertext q_tilde = Q_sub[a];
                sub_inplace(pctx, q_tilde, ib);
                qt[hh*HP + p] = std::move(q_tilde);
            }
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (i > 0) for (auto& kc : kp) rotate_vector_inplace(pctx, kc, step, rotk);
            for (std::size_t hh = 0; hh < n_q; ++hh) {
                PhantomCiphertext z = blocks::matmul_ctct(ctx, qt, hh*HP, kp, 0, HP, output_scale);
                obelisk::primitives::real_project_double_inplace(ctx, z, rotk);  // 2·Re
                // real_project_double gives 2·Re; the caller pre-scales W_q by ½ when
                // QKT_COMPLEX so Q (hence qt) is halved → 2·(½·QK^T) = QK^T at the
                // canonical scale + level (drop-in with the real path; NO set_scale,
                // which would break the softmax's canonical-scale plaintext adds).
                out[hh][i] = std::move(z);
            }
        }
        return out;
    }

    // ── real path ───────────────────────────────────────────────────────────
    Tensor K_rot = K_g;   // cumulative-rotation copy; original K_g untouched.
    for (std::size_t i = 0; i < seq_len; ++i) {
        if (i > 0)
            for (auto& kct : K_rot) rotate_vector_inplace(pctx, kct, step, rotk);
        for (std::size_t hh = 0; hh < n_q; ++hh)
            out[hh][i] = blocks::matmul_ctct(ctx, Q_sub, hh * HD, K_rot, 0, HD,
                                             output_scale);
    }
    return out;
}

// ── sm_v_gqa — anti-diag Probs × cumulatively-rotated V, V_g shared across the
// sub-group's query heads. Deferred relin (128 degree-3 products per output ct,
// one final relin) — the BERT sm_v idiom. V_g copied here (original survives for
// the group's other sub-groups). Output: ctx[hh] = HD column-packed ct at L_in−1.
std::vector<Tensor> sm_v_gqa(CkksContext&               ctx,
                             const std::vector<Tensor>& probs,   // n_q heads × seq_len
                             const Tensor&              V_g,     // HD ct (one kv head)
                             std::size_t                n_q,
                             std::size_t                HD,
                             std::size_t                batch,
                             std::size_t                seq_len) {
    const auto&  pctx         = ctx.context();
    const double output_scale = ctx.params().scale;   // canonical
    auto&        relin        = ctx.relin_key();
    auto&        rotk         = ctx.galois_key({static_cast<int>(batch)});
    const int    step         = static_cast<int>(batch);

    // ── HRC complex-paired path ─────────────────────────────────────────────
    // sm·V contracts over SEQ (not head-dim): pack V's head-dim pairs {2p,2p+1}
    // into HP=HD/2 complex cts. probs P is real, so Σ_i P[i]·V_c[p] lands as
    //   z[p] = (Σ_i P[i]·V[2p]) + i·(Σ_i P[i]·V[2p+1]) = out[2p] + i·out[2p+1].
    // Halves ct·ct mults + V rotations. unpack_pair splits z → 2·out[2p],
    // 2·out[2p+1]; the ×2 is cancelled by the caller's ½-fold of W_O.
    if (smv_complex_enabled()) {
        const std::size_t HP = HD / 2;
        Tensor V_c(HP);
        for (std::size_t p = 0; p < HP; ++p)
            V_c[p] = obelisk::primitives::pack_pair(ctx, V_g[2*p], V_g[2*p+1]);
        std::vector<Tensor> z(n_q);
        for (auto& row : z) row.resize(HP);
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (i > 0) for (auto& vc : V_c) rotate_vector_inplace(pctx, vc, step, rotk);
            for (std::size_t hh = 0; hh < n_q; ++hh) {
                const PhantomCiphertext& P = probs[hh][i];
                for (std::size_t p = 0; p < HP; ++p) {
                    PhantomCiphertext tmp = multiply(pctx, P, V_c[p]);
                    if (i == 0) z[hh][p] = std::move(tmp);
                    else        add_inplace(pctx, z[hh][p], tmp);
                }
            }
        }
        std::vector<Tensor> out(n_q);
        for (auto& row : out) row.resize(HD);
        for (std::size_t hh = 0; hh < n_q; ++hh)
            for (std::size_t p = 0; p < HP; ++p) {
                PhantomCiphertext& zc = z[hh][p];
                relinearize_inplace(pctx, zc, relin);
                rescale_to_next_inplace(pctx, zc);
                zc.set_scale(output_scale);
                PhantomCiphertext pr, qi;                      // 2·out[2p], 2·out[2p+1]
                obelisk::primitives::unpack_pair(ctx, zc, rotk, pr, qi);
                pr.set_scale(output_scale);
                qi.set_scale(output_scale);
                out[hh][2*p]   = std::move(pr);
                out[hh][2*p+1] = std::move(qi);
            }
        return out;
    }

    Tensor V_rot = V_g;   // cumulative-rotation copy; original V_g untouched.
    std::vector<Tensor> out(n_q);
    for (auto& row : out) row.resize(HD);

    for (std::size_t i = 0; i < seq_len; ++i) {
        if (i > 0)
            for (auto& vct : V_rot) rotate_vector_inplace(pctx, vct, step, rotk);
        for (std::size_t hh = 0; hh < n_q; ++hh) {
            const PhantomCiphertext& P = probs[hh][i];
            for (std::size_t d = 0; d < HD; ++d) {
                PhantomCiphertext tmp = multiply(pctx, P, V_rot[d]);
                if (i == 0) out[hh][d] = std::move(tmp);
                else        add_inplace(pctx, out[hh][d], tmp);
            }
        }
    }
    for (auto& row : out)
        for (auto& ct : row) {
            relinearize_inplace(pctx, ct, relin);
            rescale_to_next_inplace(pctx, ct);
            ct.set_scale(output_scale);
        }
    return out;
}

}  // namespace

Tensor causal_attention(CkksContext&                            ctx,
                        Bts&                                    bts,
                        Tensor                                  input,
                        const CausalAttnWeights&                w,
                        const std::vector<std::vector<double>>& cos_rows,
                        const std::vector<std::vector<double>>& sin_rows,
                        const DecoderShapeConfig&               cfg,
                        std::size_t                             batch,
                        std::size_t                             seq_len,
                        std::size_t                             layer_id,
                        double                                  softmax_C,
                        std::size_t                             heads_per_iter,
                        std::size_t                             softmax_target_L,
                        const std::vector<char>*                capture_mask,
                        std::vector<std::pair<std::size_t, Tensor>>* captured_probs) {
    const std::size_t H    = cfg.hidden();
    const std::size_t NH   = cfg.num_heads;
    const std::size_t NKV  = cfg.num_kv_heads;
    const std::size_t HD   = cfg.head_dim;
    const std::size_t GS   = cfg.group_size();
    // (boot_tensor_to_ceiling public wrapper defined at end of file.)

    if (input.size() != H)
        throw std::runtime_error("causal_attention: input.size() != cfg.hidden()");
    if (NH == 0 || NKV == 0 || NH % NKV != 0)
        throw std::runtime_error("causal_attention: NH % NKV must be 0");
    if (batch * seq_len != ctx.params().sparse_slots)
        throw std::runtime_error("causal_attention: batch·seq_len != sparse_slots");
    if (w.Wq.size() != NH || w.Wo.size() != NH)
        throw std::runtime_error("causal_attention: Wq/Wo count != num_heads");
    if (w.Wk.size() != NKV || w.Wv.size() != NKV)
        throw std::runtime_error("causal_attention: Wk/Wv count != num_kv_heads");

    std::size_t Nq = (heads_per_iter == 0) ? GS : heads_per_iter;
    if (Nq == 0 || Nq > GS || GS % Nq != 0) Nq = GS;   // must divide group_size

    // Reuse BTS's full-elt galois keys for the qkt/sm_v stride-batch rotations
    // (fused_layer idiom — must NOT call ctx.galois_key() to seed a fresh key,
    // which would reset phantom's key_galois_tool_ and break bts's keys).
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    const AttentionConfig cfg_one{1, HD};      // causal_softmax per-head shape
    const double          canonical = ctx.params().scale;
    const bool            trace     = trace_enabled();

    // Post-softmax boot (boot-fed LAYER path): lift probs to the ceiling after
    // softmax so V's park level — not the low renorm output — binds sm_v, so
    // sm_v(−1)+W_O(−1) never underflow. V parks at softmax_target_L+1.
    // Standalone (OFF): probs stay at softmax_target_L.
    // SMV_BOOT schedule (OBELISK_CAUSAL_ATTN_SMV_BOOT=1): instead of booting probs
    // BEFORE sm_v (POST-SM), run sm_v at the low park level (probs@L_out · V@L_out
    // → L_out−1) and boot the sm_v CONTEXT afterwards, before W_O. That single boot
    // then carries W_O + residual + rmsnorm2 + the whole FFN — merging POST-SM and
    // BOOT#3 into ONE hidden-wide boot (decoder skips BOOT#3). Trade-off: sm_v runs
    // at the lowest level (precision risk) and the residual is held high.
    const bool smv_boot = [] {
        const char* v = std::getenv("OBELISK_CAUSAL_ATTN_SMV_BOOT");
        return v && v[0] == '1';
    }();
    const bool        post_sm  = post_sm_bts_enabled() && !smv_boot;
    // V-HIGH (OBELISK_CAUSAL_ATTN_V_HIGH=1): never park V. v_park_L rises to V's
    // qkv level (14) so probs+V align high → sm_v@13, W_O@12, accumulator@L12. This
    // one knob sets sm_v AND the accumulator level (park sites: this, 269, 314/317).
    // 2-boot (H200) path; OOMs on 96 GiB (normed_x@60 + accum@48 > 96) — by design.
    // Default OFF keeps the 96-GiB 3-boot schedule byte-identical.
    const bool v_high = post_sm && std::getenv("OBELISK_CAUSAL_ATTN_V_HIGH") &&
                        std::getenv("OBELISK_CAUSAL_ATTN_V_HIGH")[0] == '1';
    const std::size_t v_park_L = v_high  ? 14
                               : post_sm ? softmax_target_L + 1
                                         : softmax_target_L;

    if (trace) {
        std::cout << "  [ca] NH=" << NH << " NKV=" << NKV << " HD=" << HD
                  << " group_size=" << GS << " heads_per_iter=" << Nq
                  << "  input L=" << input[0].coeff_modulus_size()
                  << "  softmax L_in=" << (input[0].coeff_modulus_size() >= 3
                                           ? input[0].coeff_modulus_size() - 3 : 0)
                  << " → L_out=" << softmax_target_L
                  << (post_sm ? "  [POST-SM BOOT ON]" : "") << "\n";
        stage_mem("entry (input resident)");
    }

    auto t0 = std::chrono::steady_clock::now();

    // attn_out accumulator: H column-packed ct at low level (~L1). The ONLY
    // head-crossing state — attn_out = Σ_h ctx_h · W_O[rows h] is a sum over
    // head rows, so per-head accumulation is exact re-association.
    Tensor attn_acc;   // empty until first head's out_proj

    for (std::size_t g = 0; g < NKV; ++g) {
        // ── Project this kv head's K/V ONCE (reused by all group_size q heads).
        Tensor K_g = blocks::matmul_ptct(ctx, input, w.Wk[g], HD);   // HD ct @ L−1
        Tensor V_g = blocks::matmul_ptct(ctx, input, w.Wv[g], HD);   // HD ct @ L−1

        // rope K (level −1). V is NOT roped.
        K_g = primitives::rope(ctx, K_g, cos_rows, sin_rows, HD, batch, seq_len);
        if (!g_k0.empty() && layer_id < g_k0_layers) {   // K − k0 (BOS-key shift, 0 levels)
            const auto& pctx_k = ctx.context();
            for (std::size_t d = 0; d < HD; ++d) {
                PhantomPlaintext m = primitives::encode_scalar(
                    ctx, -g_k0[layer_id * g_k0_dim + g * HD + d], K_g[d].chain_index(), K_g[d].scale());
                add_plain_inplace(pctx_k, K_g[d], m);
            }
        }

        // V memory-park: drop to the sm_v entry level NOW (exact — nothing
        // upstream touches V). Keeps V tiny through the QK^T/softmax window.
        park_tensor_to_L(ctx, V_g, v_park_L);
        for (auto& ct : V_g) ct.set_scale(canonical);

        // ── Inner loop over sub-groups of Nq query heads of this kv group.
        for (std::size_t s = 0; s < GS; s += Nq) {
            const std::size_t h0 = g * GS + s;   // first global query head

            // Project the sub-group's Q, per head, concatenated into one Tensor
            // (Nq·HD ct) so rope runs once over all Nq heads. Wq carries the
            // 1/√HD·1/SCALE fold ⇒ qkt emits Score_c directly.
            Tensor Q_sub;
            Q_sub.reserve(Nq * HD);
            for (std::size_t hh = 0; hh < Nq; ++hh) {
                Tensor qh = blocks::matmul_ptct(ctx, input, w.Wq[h0 + hh], HD);
                for (auto& ct : qh) Q_sub.push_back(std::move(ct));
            }
            Q_sub = primitives::rope(ctx, Q_sub, cos_rows, sin_rows, HD, batch, seq_len);

            // QK^T → Nq anti-diagonal logit tensors at L_in=13 (Score_c).
            std::vector<Tensor> logits = qkt_gqa(ctx, Q_sub, K_g, Nq, HD, batch, seq_len);
            Q_sub.clear(); Q_sub.shrink_to_fit();
            if (trace && g == 0 && s == 0) stage_mem("group0 sub0: after qkt (logits live)");

            // causal_softmax PER HEAD (block consumes one head → one σ-BTS/head;
            // global_head_index selects the head's exp_c row). v1 default config.
            std::vector<Tensor> probs(Nq);
            for (std::size_t hh = 0; hh < Nq; ++hh) {
                std::vector<Tensor> one_in(1);
                one_in[0] = std::move(logits[hh]);
                std::vector<Tensor> one_out = blocks::causal_softmax::softmax(
                    ctx, bts, std::move(one_in), cfg_one, batch, seq_len,
                    layer_id, softmax_C, /*qk_folded_in_weights=*/true,
                    softmax_target_L, /*global_head_index=*/h0 + hh);
                probs[hh] = std::move(one_out[0]);
            }
            logits.clear();

            // POST-SM BOOT (layer path): lift each head's probs to the ceiling so
            // the sm_v alignment binds on V_g (@ v_park_L), not the low renorm out.
            if (post_sm)
                for (auto& row : probs) boot_tensor(ctx, bts, row);

            // sm_v_gqa: align probs + V to the common sm_v level (v_park_L), snap
            // scale, then Probs × V (V_g shared across the sub-group's heads).
            for (auto& row : probs) {
                park_tensor_to_L(ctx, row, v_park_L);
                for (auto& ct : row) ct.set_scale(canonical);
            }
            park_tensor_to_L(ctx, V_g, v_park_L);
            for (auto& ct : V_g) ct.set_scale(canonical);
            std::vector<Tensor> ctxs = sm_v_gqa(ctx, probs, V_g, Nq, HD, batch, seq_len);

            // SMV_BOOT: boot the sm_v context (@ v_park_L−1) UP to the ceiling here,
            // BEFORE W_O — the single boot that replaces POST-SM + BOOT#3.
            if (smv_boot)
                for (auto& c : ctxs) boot_tensor(ctx, bts, c);

            // Debug hook: capture in-context softmax probs for masked heads (the
            // gate's softmax cross-check vs softmax.npy). probs are still alive
            // (sm_v took a const ref) — MOVE, don't copy.
            if (capture_mask && captured_probs) {
                for (std::size_t hh = 0; hh < Nq; ++hh) {
                    const std::size_t h = h0 + hh;
                    if (h < capture_mask->size() && (*capture_mask)[h])
                        captured_probs->emplace_back(h, std::move(probs[hh]));
                }
            }
            probs.clear();

            // out_proj per head: ctx_h·W_O[h] → H ct @ L−1, ADD into the
            // persistent accumulator (exact reassociation over head rows).
            for (std::size_t hh = 0; hh < Nq; ++hh) {
                if (acc_in_place_on()) {
                    // Fold straight into `attn_acc` in bounded output blocks —
                    // the full H-ct partial is never resident (byte-identical).
                    blocks::matmul_ptct_accumulate(ctx, ctxs[hh], w.Wo[h0 + hh], H,
                                                   attn_acc, /*init=*/attn_acc.empty());
                } else {
                    Tensor partial = blocks::matmul_ptct(ctx, ctxs[hh], w.Wo[h0 + hh], H);
                    if (attn_acc.empty()) {
                        attn_acc = std::move(partial);
                    } else {
                        for (std::size_t d = 0; d < H; ++d)
                            add_inplace(ctx.context(), attn_acc[d], partial[d]);
                    }
                }
            }
            ctxs.clear();

            // Reclaim this sub-group's Q/logits/probs/ctxs churn so the pool
            // high-water stays flat across the inner iterations (see helpers).
            if (pool_trim_on() && head_trim_on()) pool_trim();
        }
        K_g.clear(); K_g.shrink_to_fit();
        V_g.clear(); V_g.shrink_to_fit();
        if (trace) stage_mem((std::string("after kv-group ") + std::to_string(g)).c_str());
    }

    input.clear(); input.shrink_to_fit();

    if (trace) {
        const double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "  [ca] attn_out L=" << attn_acc[0].coeff_modulus_size()
                  << "  total=" << std::fixed << std::setprecision(1) << sec
                  << " s\n" << std::defaultfloat;
        stage_mem("exit (attn_out only)");
    }
    return attn_acc;
}

void set_causal_attn_k0_table(const double* k0, std::size_t n_layers, std::size_t kv_dim) {
    if (k0 == nullptr || n_layers == 0 || kv_dim == 0) { g_k0.clear(); g_k0_layers = g_k0_dim = 0; return; }
    g_k0.assign(k0, k0 + n_layers * kv_dim); g_k0_layers = n_layers; g_k0_dim = kv_dim;
}

namespace {
int g_dc_layer = -1, g_dc_site = -1;
std::vector<double> g_dc_tab[3];          // [layer * 4096 + channel] per site
std::size_t g_dc_dim = 0, g_dc_layers = 0;
bool dc_tables() {
    static const bool ok = [] {
        const char* d = std::getenv("OBELISK_LLAMA_BTS_DC_DIR");
        if (!d || !*d) return false;
        const char* names[3] = {"boot1", "boot3", "boundary"};
        for (int s = 0; s < 3; ++s) {
            auto a = io::load_npy_f64(std::string(d) + "/" + names[s] + ".npy");
            if (a.shape.size() != 2) throw std::runtime_error("boot DC table must be [layers, channels]");
            g_dc_layers = a.shape[0]; g_dc_dim = a.shape[1];
            g_dc_tab[s] = std::move(a.data);
        }
        std::cout << "[boot-dc] tables from " << d << " (" << g_dc_layers << " x " << g_dc_dim << ")\n";
        return true;
    }();
    return ok;
}
}  // namespace

void set_boot_dc_site(int layer, int site) { g_dc_layer = layer; g_dc_site = site; }

// Public wrapper — see header. Forwards to the anonymous-namespace boot_tensor, with the optional
// channel-DC correction around it.
void boot_tensor_to_ceiling(CkksContext& ctx, Bts& bts, Tensor& X) {
    const double* row = nullptr;
    if (g_dc_site >= 0 && dc_tables() && g_dc_layer >= 0 && (std::size_t)g_dc_layer < g_dc_layers
        && X.size() == g_dc_dim)
        row = g_dc_tab[g_dc_site].data() + (std::size_t)g_dc_layer * g_dc_dim;
    g_dc_site = -1;                         // one call only
    constexpr double kDcMin = 0.02;         // shift K*m^3 below ~5e-8: not worth an add
    const auto& pctx = ctx.context();
    // at L1 the encoder rejects a scalar whose |v|·scale needs as many bits as q0 (|v| >= 8 here; the
    // a DC run stopped at the layer-24 boundary on 8.35). Add large values in equal parts of at most 4.
    auto add_scalar = [&](PhantomCiphertext& ct, double v) {
        const int parts = std::max(1, static_cast<int>(std::ceil(std::abs(v) / 4.0)));
        PhantomPlaintext m = primitives::encode_scalar(ctx, v / parts, ct.chain_index(), ct.scale());
        for (int k = 0; k < parts; ++k) add_plain_inplace(pctx, ct, m);
    };
    if (row)
        for (std::size_t c = 0; c < X.size(); ++c) {
            if (std::abs(row[c]) < kDcMin) continue;
            add_scalar(X[c], -row[c]);
        }
    boot_tensor(ctx, bts, X);
    if (row)
        for (std::size_t c = 0; c < X.size(); ++c) {
            if (std::abs(row[c]) < kDcMin) continue;
            add_scalar(X[c], row[c]);
        }
}

}  // namespace obelisk::pipeline

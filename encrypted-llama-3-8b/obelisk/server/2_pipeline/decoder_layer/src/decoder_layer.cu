// 2_pipeline/decoder_layer — one full pre-norm LLaMA decoder layer (Phase-3).
//
//   h   = x + causal_attention( rmsnorm1(x) )
//   out = h + ffn_llama( rmsnorm2(h) )
//
// See decoder_layer.cuh for the boot schedule. The exact per-op level
// ledger is TRACED at runtime (OBELISK_DECODER_TRACE=1).

#include "decoder_layer.cuh"

#include "ffn_llama.cuh"
#include "residual_add.cuh"
#include "rmsnorm.cuh"
#include "ct_io.cuh"                 // io::tensor_to_host / tensor_from_host (R1/R2 host staging)
#include "phantom.h"                 // mod_switch_to_next_inplace

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk::pipeline {

namespace {

bool trace_on() {
    const char* v = std::getenv("OBELISK_DECODER_TRACE");
    return v && *v && std::string(v) != "0";
}
// C2 #27 (ported from the BERT fused_layer path): release reserved-but-free CUDA
// async-pool blocks back to the driver. The 8B hidden-wide stages leave a large
// pool high-water (e.g. BOOT#3 / attention transients); if that reservation is
// not reclaimed before the next hidden-wide allocation (rmsnorm2, FFN entry) the
// pool grows past the 141 GiB card and cudaMallocAsync OOMs even though the LIVE
// footprint fits. One device sync + a pool trim reclaims it; numerically inert.
void pool_trim() {
    cudaDeviceSynchronize();
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    cudaMemPoolTrimTo(pool, 0);
}
// Default ON — set OBELISK_DECODER_POOL_TRIM=0 to restore the old (untrimmed) path.
bool pool_trim_on() {
    const char* v = std::getenv("OBELISK_DECODER_POOL_TRIM");
    return !v || (*v && std::string(v) != "0");
}
// OBELISK_DECODER_POOL_STATS=1: also print the async pool's live (UsedMemCurrent) and
// reserved (ReservedMemCurrent) bytes after the trim, so pool fragmentation (reserved
// that a trim cannot return) is measured rather than inferred. Default off.
bool pool_stats_on() {
    static const bool on = [] {
        const char* v = std::getenv("OBELISK_DECODER_POOL_STATS");
        return v && *v && std::string(v) != "0";
    }();
    return on;
}
void mem(const char* tag) {
    if (pool_trim_on()) pool_trim();   // report LIVE footprint (and reclaim before next stage)
    std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    const double G = 1024.0 * 1024.0 * 1024.0;
    std::cout << "  [dl-mem] " << tag << " used=" << std::fixed << std::setprecision(2)
              << (t - f) / G << " GiB";
    if (pool_stats_on()) {
        cudaDeviceSynchronize();
        cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long uc = 0, rc = 0;
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &uc);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &rc);
        std::cout << "  pool live=" << uc / G << " reserved=" << rc / G
                  << " (held, not live=" << (rc - uc) / G << ")";
    }
    std::cout << "\n" << std::defaultfloat << std::flush;
}
// Host staging of the long-lived residual copies (exact byte copies; default off):
//   OBELISK_DECODER_R1_HOST=1  R1 (4 GiB at L1) lives on host from its creation to post_res1
//   OBELISK_DECODER_R2_HOST=1  R2 (8 GiB at L2) lives on host from its creation to layer_out
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::string(v) != "0";
}
std::size_t L(const Tensor& T) { return T.empty() ? 0 : T[0].coeff_modulus_size(); }

// DIAG: OBELISK_LLAMA_DUMP_DIR=<dir> decrypts a tensor (real part of every slot) to
// <dir>/<name>.f32, [n_ct][slots] float32, at the block boundaries of the layer.
void diag_dump(CkksContext& ctx, const Tensor& X, const char* name) {
    const char* d = std::getenv("OBELISK_LLAMA_DUMP_DIR");
    if (!d || !*d || X.empty()) return;
    const std::string p = std::string(d) + "/" + name + ".f32";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { std::cerr << "  [dl-dump] cannot open " << p << "\n"; return; }
    std::vector<double> v; std::vector<float> fv;
    for (const auto& ct : X) {
        PhantomPlaintext pt;
        ctx.secret_key().decrypt(ctx.context(), ct, pt);
        ctx.encoder().decode(ctx.context(), pt, v);
        fv.assign(v.begin(), v.end());
        std::fwrite(fv.data(), sizeof(float), fv.size(), f);
    }
    std::fclose(f);
    std::cout << "  [dl-dump] " << name << " (" << X.size() << " ct, L=" << L(X) << ") -> " << p << "\n";
}

// ct bytes = 2 polys · coeff_modulus_size · N · 8; sum over the tensor (per-ct L varies).
double tensor_gib(const Tensor& T, std::size_t N) {
    double bytes = 0.0;
    for (const auto& ct : T) bytes += 2.0 * static_cast<double>(ct.coeff_modulus_size())
                                          * static_cast<double>(N) * 8.0;
    return bytes / (1024.0 * 1024.0 * 1024.0);
}
// Per-op memory COMPOSITION (OBELISK_DECODER_MEM_COMPOSITION=1): itemize the named
// live tensors + their GiB at a stage, and report (device_used − Σnamed) = the BTS
// galois/relin keys + working set + pool high-water. Env-gated, numerically inert.
void mem_comp(CkksContext& ctx, const char* tag,
              std::initializer_list<std::pair<const char*, const Tensor*>> live) {
    static const bool on = std::getenv("OBELISK_DECODER_MEM_COMPOSITION") != nullptr;
    if (!on) return;
    if (pool_trim_on()) pool_trim();
    const std::size_t N = ctx.params().poly_modulus_degree;
    std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    const double dev = (t - f) / (1024.0 * 1024.0 * 1024.0);
    double named = 0.0;
    std::cout << "  [dl-comp] " << tag << ":\n" << std::fixed << std::setprecision(2);
    for (const auto& e : live) {
        const Tensor* T = e.second;
        if (!T || T->empty()) continue;
        const double g = tensor_gib(*T, N);
        named += g;
        std::cout << "      " << std::setw(13) << std::left << e.first << g << " GiB  ("
                  << T->size() << " ct @ L" << (*T)[0].coeff_modulus_size() << ")\n";
    }
    std::cout << "      " << std::setw(13) << std::left << "keys+ws" << (dev - named) << " GiB\n"
              << "      " << std::setw(13) << std::left << "TOTAL(dev)" << dev << " GiB\n"
              << std::defaultfloat << std::flush;
}

void park_to_L(CkksContext& ctx, Tensor& T, std::size_t target_L) {
    for (auto& ct : T)
        while (ct.coeff_modulus_size() > target_L) mod_switch_to_next_inplace(ctx.context(), ct);
}

// Copy `src` into a fresh Tensor, modswitching each ct DOWN to target_L as it is
// copied (only one ct is ever at src's high level transiently — avoids the
// full-tensor deep copy at high level, e.g. the 64 GiB residual x @ L16).
Tensor copy_parked(CkksContext& ctx, const Tensor& src, std::size_t target_L) {
    Tensor out(src.size());
    for (std::size_t c = 0; c < src.size(); ++c) {
        out[c] = src[c];   // one ct copy
        while (out[c].coeff_modulus_size() > target_L)
            mod_switch_to_next_inplace(ctx.context(), out[c]);
    }
    return out;
}

// A += B, aligning both to the common (min) level + canonical scale first.
void add_aligned_inplace(CkksContext& ctx, Tensor& A, Tensor& B) {
    const double canon = ctx.params().scale;
    const std::size_t lt = std::min(L(A), L(B));
    park_to_L(ctx, A, lt);
    park_to_L(ctx, B, lt);
    for (auto& ct : A) ct.set_scale(canon);
    for (auto& ct : B) ct.set_scale(canon);
    for (std::size_t c = 0; c < A.size(); ++c)
        blocks::residual_add_inplace(ctx, A[c], B[c]);
}

}  // namespace

Tensor decoder_layer(CkksContext&               ctx,
                     Bts&                       bts,
                     Tensor                     x,
                     const DecoderLayerWeights& w,
                     const DecoderLayerConfig&  cfg,
                     DecoderLayerCaptures*      cap) {
    const std::size_t H = cfg.shape.hidden();
    if (x.size() != H) throw std::runtime_error("decoder_layer: x.size() != hidden");
    const bool trace = trace_on();

    // OBELISK_MEMPOOL_RELEASE_THRESHOLD=<bytes>: set the async pool's release
    // threshold. Default (0) returns freed blocks to the OS at each sync, so the
    // hidden-wide boot's incremental free(L1)/alloc(L16) churn keeps re-requesting
    // and FRAGMENTS the pool above ~40 GiB (measured — the rebuild is clean 15 MB/ct
    // below that, then explodes/oscillates to OOM). A HIGH threshold makes the pool
    // HOARD freed blocks and reuse them, packing the L16 rebuild contiguously without
    // OS re-request. e.g. 100000000000 (100 GB) = keep everything reserved.
    if (const char* v = std::getenv("OBELISK_MEMPOOL_RELEASE_THRESHOLD")) {
        cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long thr = std::strtoull(v, nullptr, 10);
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr);
    }

    // Attention runs the post-softmax boot; both rmsnorms use their norm-internal
    // partial BTS (single-ct r boot → normed at ceiling−1 = L15). rms1-internal
    // AVOIDS a hidden-wide boot on normed_x (the 64 GiB tensor that OOMed the 8B
    // box) — the post-softmax boot compensates for the resulting low softmax L_in.
    // NO_POSTSM schedule (OBELISK_DECODER_NO_POSTSM=1): drop the POST-SM boot by
    // running softmax at target_L=3 (base recipe, no renorm) → sm_v(V@3)→2 → W_O→1
    // fit WITHOUT a boost. Saves one hidden-wide boot (3→2) + keeps probs low (lower
    // attention peak); residual stays @1 (no OOM). Cost: no renorm → under-normalized
    // (accuracy may drop vs the renorm+POST-SM path). Needs BOOT#1 for softmax L13.
    const bool no_postsm = [] {
        const char* v = std::getenv("OBELISK_DECODER_NO_POSTSM");
        return v && v[0] == '1';
    }();
    setenv("OBELISK_CAUSAL_ATTN_POST_SM_BTS", no_postsm ? "0" : "1", /*overwrite=*/1);
    setenv("OBELISK_RMSNORM_INTERNAL_BTS", "1", /*overwrite=*/1);

    // 2-BOOT (H200) path (OBELISK_DECODER_2BOOT=1, default OFF): keep V + residual
    // HIGH so post_res1 arrives @ L12 → rmsnorm2 low-entry needs no BOOT#3.
    //   POST-SM→16 → sm_v(V@14)13 → W_O 12 → post_res1 12 → rmsnorm2(lowentry)11
    //   → FFN(gate10,silu5,up10,h_k4,drain→3,W_down→2) → out@1 → BOUNDARY→16  (2 boots)
    // OOMs on 96 GiB (V-high attention: normed_x@60 + accum@48 > 96) BY DESIGN —
    // the assembled 8B 2-boot run is an H200 (141 GiB) target. Default OFF keeps the
    // 3-boot schedule below byte-for-byte.
    const bool two_boot = [] {
        const char* v = std::getenv("OBELISK_DECODER_2BOOT");
        return v && v[0] == '1';
    }();
    if (two_boot) {
        setenv("OBELISK_CAUSAL_ATTN_V_HIGH", "1", 1);
        setenv("OBELISK_RMSNORM_LOWENTRY",   "1", 1);
    }

    // SMV_BOOT schedule (OBELISK_CAUSAL_ATTN_SMV_BOOT=1): causal_attention boots the
    // sm_v context after sm_v (merging POST-SM + BOOT#3), so it returns attn HIGH
    // (@ ceiling−1 = L15) instead of @L1. The residual R1 must therefore be held at
    // L15 to match, and BOOT#3 is SKIPPED (attention already refreshed to the top).
    const bool smv_boot = [] {
        const char* v = std::getenv("OBELISK_CAUSAL_ATTN_SMV_BOOT");
        return v && v[0] == '1';
    }();

    // FRONT-BOOT 2-boot schedule (OBELISK_DECODER_FRONT_BOOT_B2=1, default OFF):
    // remove the inter-layer BOUNDARY boot (done in the cascade harness) and feed
    // layer_out straight into the next layer's rmsnorm1, which FRONT-boots its
    // meansq to accept the low entry. Level chain: FFN drains to L5 (W_down → L4)
    // and R2 parks @ L4 ⇒ layer_out @ L4; the harness sink clamp rescales it to L3
    // = the rmsnorm FRONT_BOOT floor. rmsnorm1 uses FRONT_BOOT (not INTERNAL_BTS);
    // the deep-fed rmsnorm2 keeps INTERNAL_BTS. Full boots per layer: BOOT#1 +
    // BOOT#3 (BOUNDARY removed) = 2. Default OFF keeps the 3-boot schedule as-is.
    const bool front_boot_b2 = [] {
        const char* v = std::getenv("OBELISK_DECODER_FRONT_BOOT_B2");
        return v && v[0] == '1';
    }();

    auto t0 = std::chrono::steady_clock::now();
    if (trace) { std::cout << "  [dl] layer " << cfg.layer_id << "  x L=" << L(x) << "\n"; mem("entry (x resident)"); }
    mem_comp(ctx, "entry", {{"x", &x}});

    // ── 1. Residual copy R1 = raw x, pre-lowered to L1 (lean: attn lands @ L1,
    //       post_res1 @ L1 → BOOT#3 unpaired; keeps the attention peak low) ──────
    // residual level: 2-boot @L12, smv_boot @L15 (attn returns high), else @L1.
    Tensor R1 = copy_parked(ctx, x, two_boot ? 12 : (smv_boot ? 15 : 1));
    static const bool r1_host = env_on("OBELISK_DECODER_R1_HOST");
    io::HostTensor R1h;
    if (r1_host) {
        R1h = io::tensor_to_host(R1);   // R1 is empty on the GPU until post_res1
        if (pool_trim_on()) pool_trim();
        if (trace) mem("R1 staged to host");
    }

    // ── 2. rmsnorm1 (INTERNAL BTS; γ folded into W_qkv) → normed_x @ L15 ──────
    //   (r boot only; no hidden-wide boot on the 64 GiB normed tensor.)
    // B=2 (front_boot_b2): rmsnorm1 gets the low layer_out entry (L3, no BOUNDARY
    // boot), so it FRONT-boots meansq. INTERNAL_BTS stays on: with GS_ITERS=2 (rx
    // prescription) the invsqrt from the front-booted ct_m (L16) ends at L2, and the
    // single-ct r boost lifts r back above x (L3) so normed_x lands at L2 and BOOT#1
    // still reaches L16. Scoped per-call and restored immediately.
    if (front_boot_b2) {
        setenv("OBELISK_RMSNORM_FRONT_BOOT",  "1", 1);
    }
    Tensor normed_x = blocks::rmsnorm::rmsnorm(ctx, std::move(x), w.rms1_coeffs, 1, &bts);
    if (front_boot_b2) {
        setenv("OBELISK_RMSNORM_FRONT_BOOT",  "0", 1);
        setenv("OBELISK_RMSNORM_INTERNAL_BTS", "1", 1);
    }
    if (trace) { std::cout << "  [dl] rmsnorm1 (internal BTS) → L=" << L(normed_x) << "\n"; mem("after rmsnorm1"); }
    diag_dump(ctx, normed_x, "n1_pre");
    mem_comp(ctx, "after rmsnorm1", {{"normed_x", &normed_x}, {"R1", &R1}});

    // ── BOOT#1 (hidden-wide, OPT-IN OBELISK_DECODER_BOOT1=1, default OFF) ──────
    // Lift normed_x L15→L16 so causal_attention's renorm softmax runs at its
    // L_in=13 CONTRACT (entry−3) instead of the starved L_in=12. The L12 softmax
    // is below contract and DIVERGES in-cascade (attn → post_res1 explode → the
    // whole layer blows to ~1e17). The 64 GiB hidden-wide boot that this needs is
    // exactly what the original schedule dropped to fit 141 GiB — now reclaimed by
    // the stage pool-trim + lean captures, so it fits with headroom.
    const bool boot1 = [] {
        const char* v = std::getenv("OBELISK_DECODER_BOOT1");
        return v && v[0] == '1';
    }();
    if (boot1) {
        set_boot_dc_site((int)cfg.layer_id, 0);
        boot_tensor_to_ceiling(ctx, bts, normed_x);
        if (trace) { std::cout << "  [dl] BOOT#1 normed_x → L=" << L(normed_x) << "\n"; mem("after BOOT#1"); }
        diag_dump(ctx, normed_x, "n1_post");
        mem_comp(ctx, "after BOOT#1", {{"normed_x", &normed_x}, {"R1", &R1}});
    }

    // ── 3. causal_attention (renorm + post-softmax boot) → attn low ──────────
    //   entry L15 → qkv14 → rope13 → qkt12 → softmax(renorm) L12→1 → POST-SM BOOT
    //   → 16 → sm_v(V@3)→2 → W_O→1.  softmax_target_L=2 ⇒ V parks at L3, attn @ L1.
    Tensor attn = causal_attention(
        ctx, bts, std::move(normed_x), w.attn, w.cos_rows, w.sin_rows, cfg.shape,
        cfg.batch, cfg.seq_len, cfg.layer_id, cfg.softmax_C,
        cfg.attn_heads_per_iter, /*softmax_target_L=*/(no_postsm ? 3u : 2u));
    if (trace) { std::cout << "  [dl] attn → L=" << L(attn) << "\n"; mem("after attention"); }
    diag_dump(ctx, attn, "attn");
    mem_comp(ctx, "after attention", {{"attn", &attn}, {"R1", &R1}});

    // ── 5. post_res1 = R1 + attn ─────────────────────────────────────────────
    if (r1_host) R1 = io::tensor_from_host(R1h, ctx);
    add_aligned_inplace(ctx, R1, attn);          // R1 becomes post_res1
    attn.clear(); attn.shrink_to_fit();
    Tensor post_res1 = std::move(R1);
    if (cap && cap->post_res1) *cap->post_res1 = post_res1;   // cross-check copy
    if (trace) std::cout << "  [dl] post_res1 (=x+attn) L=" << L(post_res1) << "\n";
    diag_dump(ctx, post_res1, "post_pre");

    // ── 6. BOOT #3 (hidden-wide): lift post_res1 → ceiling (rmsnorm2 input) ───
    //   2-boot: SKIPPED — post_res1 is already @ L12 (residual high) and rmsnorm2
    //   runs in low-entry mode, so no hidden-wide boot is needed here.
    if (!two_boot && !smv_boot) {
        set_boot_dc_site((int)cfg.layer_id, 1);
        boot_tensor_to_ceiling(ctx, bts, post_res1);
        if (trace) { std::cout << "  [dl] BOOT#3 post_res1 → L=" << L(post_res1) << "\n"; mem("after BOOT#3"); }
        diag_dump(ctx, post_res1, "post_post");
        mem_comp(ctx, "after BOOT#3", {{"post_res1", &post_res1}});
    } else if (smv_boot && trace) {
        std::cout << "  [dl] (smv_boot) BOOT#3 SKIPPED, post_res1 @ L=" << L(post_res1) << "\n"; mem("after post_res1 (smv_boot, no BOOT#3)");
    } else if (trace) {
        std::cout << "  [dl] (2-boot) BOOT#3 SKIPPED, post_res1 @ L=" << L(post_res1) << "\n"; mem("after post_res1 (no BOOT#3)");
    }

    // ── 7. Residual copy R2 = raw h, pre-lowered to L2 (FFN residual) ─────────
    //   2-boot: L1 (layer_out lands one lower; BOUNDARY boot recovers it).
    Tensor R2 = copy_parked(ctx, post_res1,
                            two_boot ? 1 : (front_boot_b2 ? 4 : 2));   // per-ct copy+park
    static const bool r2_host = env_on("OBELISK_DECODER_R2_HOST");
    io::HostTensor R2h;
    if (r2_host) {
        R2h = io::tensor_to_host(R2);   // R2 is empty on the GPU until layer_out
        if (pool_trim_on()) pool_trim();
        if (trace) mem("R2 staged to host");
    }
    // B=2: park R2 @ L4 so `out = R2 + ffn` (aligned add) stays at L4. The cascade
    // harness's per-layer sink clamp (mask-mul + rescale) then drops it to L3 = the
    // next rmsnorm1 FRONT_BOOT floor (ffn also drains to L4 below). Non-B=2: L2.

    // ── 8. rmsnorm2 (INTERNAL BTS; γ folded into W_gate/up) → normed_h high ──
    setenv("OBELISK_RMSNORM_INTERNAL_BTS", "1", 1);
    Tensor normed_h = blocks::rmsnorm::rmsnorm(ctx, std::move(post_res1), w.rms2_coeffs, 1, &bts);
    // gamma-free cross-check. Park the COPY to L2 (a cosine compare is level-
    // tolerant) so the capture costs ~13 GiB @L2 instead of a full ~64 GiB @L14
    // copy carried through the FFN — the latter is what OOMed the 8B layer.
    if (cap && cap->rmsnorm2_out) *cap->rmsnorm2_out = copy_parked(ctx, normed_h, 2);
    if (trace) { std::cout << "  [dl] rmsnorm2 (internal BTS) → L=" << L(normed_h) << "\n"; mem("after rmsnorm2"); }
    diag_dump(ctx, normed_h, "n2");
    mem_comp(ctx, "after rmsnorm2", {{"normed_h", &normed_h}, {"R2", &R2}});

    // ── 9. FFN entry: modswitch normed_h → L13 ───────────────────────────────
    // B=2: keep the FFN entry at L14 (rmsnorm2's output level) — gate L13, SiLU
    // depth ≤ 7, gate⊙up ≥ L5, drain 5, W_down L4. At L13 a depth-7 SiLU would land
    // layer_out at L3 and the sink clamp below the rmsnorm1 FRONT_BOOT floor.
    park_to_L(ctx, normed_h, front_boot_b2 ? 14 : 13);
    // Reclaim the rmsnorm2 pool high-water before the FFN's first hidden-wide
    // gate matmul (the 141 GiB OOM point on the assembled 8B layer). C2 #27.
    if (pool_trim_on()) pool_trim();

    // ── 10. ffn_llama (SwiGLU, K-chunk) → ffn_out @ L2 ───────────────────────
    // B=2: drain TWO fewer levels (3→5 ⇒ W_down → L4) so layer_out lands at L4. The
    // harness sink clamp then rescales it to L3 = the next rmsnorm1 FRONT_BOOT floor
    // (no BOUNDARY boot to lift it). Non-B=2: drain 3 (⇒ W_down → L2). "nothing
    // downstream needs the dropped levels" — draining less is exact + safe.
    Tensor ffn = ffn_llama(ctx, std::move(normed_h), w.ffn, H, cfg.inter, cfg.chunk_k,
                           /*drain=*/(front_boot_b2 ? 5u : 3u));
    if (cap && cap->ffn_out) *cap->ffn_out = ffn;
    if (trace) { std::cout << "  [dl] ffn → L=" << L(ffn) << "\n"; mem("after ffn"); }
    diag_dump(ctx, ffn, "ffn");
    mem_comp(ctx, "after ffn", {{"ffn", &ffn}, {"R2", &R2}});

    // ── 11. out = R2 + ffn = layer_out ───────────────────────────────────────
    if (r2_host) R2 = io::tensor_from_host(R2h, ctx);
    add_aligned_inplace(ctx, R2, ffn);
    ffn.clear(); ffn.shrink_to_fit();
    Tensor out = std::move(R2);
    if (trace) {
        std::cout << "  [dl] layer_out L=" << L(out) << "  total="
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                  << " s\n" << std::defaultfloat;
        mem("exit (layer_out)");
    }
    mem_comp(ctx, "exit (layer_out)", {{"out", &out}});
    diag_dump(ctx, out, "out");
    return out;
}

}  // namespace obelisk::pipeline

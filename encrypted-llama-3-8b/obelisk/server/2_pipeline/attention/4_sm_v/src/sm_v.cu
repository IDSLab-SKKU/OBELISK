// pipeline::sm_v — per-head Softmax × V with column-packed output.
#include <cstdio>
#include <cstdlib>
//
#include <cmath>
#include <algorithm>
#include <vector>
// Algorithm:
//
//   for i in [0, seq_len):
//       V_rot = cumulative_rotate(V, step = batch)        // i==0: no rotation
//       for h in [0, num_heads):
//           for d in [0, head_dim):
//               c   = h*HD + d
//               tmp = multiply(Probs[h][i], V_rot[c])      // ct-ct, degree 3
//               if i == 0: out[c]  = tmp                   // init (deferred relin)
//               else:      out[c] += tmp                   // degree-3 accumulate
//
//   for c in [0, hidden):
//       relinearize(out[c]); rescale(out[c]); set_scale(out[c], canonical)
//
// Anti-diag (Probs) × cumulatively-rotated V slot-aligns the (sq+i)-th key
// row against query row sq, for every (sq, b) simultaneously. The output
// naturally lands in column packing — same layout the downstream selfoutput
// PtCt matmul expects.
//
// Deferred relinearization: each out[c] accumulates 128 degree-3 products
// (add_inplace preserves the degree) before one final relin. Saves
// 127 × 768 ≈ 97k keyswitch operations vs the per-product relin variant.

#include "sm_v.cuh"

#include "complex_pairing.cuh"  // obelisk::primitives: pack_pair, unpack_pair
#include "phantom.h"   // multiply, add_inplace, relinearize_inplace,
                       // rescale_to_next_inplace, rotate_vector_inplace.

#include <cstdlib>     // std::getenv
#include <cstring>     // std::strcmp
#include <stdexcept>
#include <string>
#include <utility>

namespace obelisk::pipeline {

// A/B toggle for complex-paired SM·V (OBELISK_SMV_COMPLEX=1): pack V head-dim
// pairs into one complex ct so both the per-row V rotations and the ct·ct
// multiplies halve. Probs is real, so the two output head-dims never mix; the
// two channels are split back out by a level-free unpack (conjugation).
bool smv_complex_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("OBELISK_SMV_COMPLEX");
        return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

std::vector<int>
sm_v_rotation_steps(std::size_t batch, std::size_t /*seq_len*/) {
    // Cumulative rotation strategy: rotate V_rot by `batch` once per outer
    // iteration. After i iterations V_rot has been rotated by i*batch slots,
    // exactly what's needed to slot-align V's row (sq+i) against query row
    // sq. Same step set as QKT — pipeline composers can union and call
    // ctx.galois_key once for both blocks.
    if (smv_complex_enabled()) {
        // The complex-paired path also needs the conjugation element (step 0)
        // for its unpack. Harmless in the full pipeline (injected BTS key
        // already covers it); required when a standalone key set is generated
        // from these steps (e.g. sm_v_check).
        return {static_cast<int>(batch), 0};
    }
    return {static_cast<int>(batch)};
}

namespace {

void check_inputs(const std::vector<Tensor>& Probs,
                  const Tensor&              V,
                  const AttentionConfig&     cfg,
                  std::size_t                batch,
                  std::size_t                seq_len,
                  std::size_t                sparse_slots) {
    if (cfg.hidden() != cfg.num_heads * cfg.head_dim) {
        throw std::runtime_error(
            "sm_v: cfg.hidden()=" + std::to_string(cfg.hidden()) +
            " != num_heads*head_dim=" + std::to_string(cfg.num_heads * cfg.head_dim));
    }
    if (V.size() != cfg.hidden()) {
        throw std::runtime_error(
            "sm_v: V.size()=" + std::to_string(V.size()) +
            " != cfg.hidden()=" + std::to_string(cfg.hidden()));
    }
    if (Probs.size() != cfg.num_heads) {
        throw std::runtime_error(
            "sm_v: Probs outer=" + std::to_string(Probs.size()) +
            " != cfg.num_heads=" + std::to_string(cfg.num_heads));
    }
    for (std::size_t h = 0; h < Probs.size(); ++h) {
        if (Probs[h].size() != seq_len) {
            throw std::runtime_error(
                "sm_v: Probs[" + std::to_string(h) + "] inner=" +
                std::to_string(Probs[h].size()) + " != seq_len=" +
                std::to_string(seq_len));
        }
    }
    if (batch == 0 || seq_len == 0) {
        throw std::runtime_error("sm_v: batch and seq_len must be > 0");
    }
    if (batch * seq_len != sparse_slots) {
        throw std::runtime_error(
            "sm_v: batch*seq_len=" + std::to_string(batch * seq_len) +
            " != ctx.sparse_slots=" + std::to_string(sparse_slots));
    }
    if (V.empty() || Probs.empty() || Probs[0].empty()) return;

    const std::size_t L = Probs[0][0].chain_index();
    const double      s = Probs[0][0].scale();
    for (std::size_t h = 0; h < Probs.size(); ++h) {
        for (std::size_t i = 0; i < Probs[h].size(); ++i) {
            if (Probs[h][i].chain_index() != L) {
                throw std::runtime_error(
                    "sm_v: Probs[" + std::to_string(h) + "][" +
                    std::to_string(i) + "].chain_index disagrees with Probs[0][0]");
            }
            if (Probs[h][i].scale() != s) {
                throw std::runtime_error(
                    "sm_v: Probs[" + std::to_string(h) + "][" +
                    std::to_string(i) + "].scale disagrees with Probs[0][0]");
            }
        }
    }
    for (std::size_t c = 0; c < V.size(); ++c) {
        if (V[c].chain_index() != L) {
            throw std::runtime_error(
                "sm_v: V[" + std::to_string(c) +
                "].chain_index disagrees with Probs[0][0] — caller must "
                "mod-switch V down to Probs's level before calling");
        }
        if (V[c].scale() != s) {
            throw std::runtime_error(
                "sm_v: V[" + std::to_string(c) +
                "].scale disagrees with Probs[0][0]");
        }
    }
}

}  // namespace

Tensor
sm_v(CkksContext&            ctx,
                std::vector<Tensor>     Probs,   // by value — consumed
                Tensor                  V,       // by value — consumed
                const AttentionConfig&  cfg,
                std::size_t             batch,
                std::size_t             seq_len,
                std::size_t             n_streams) {
    (void)n_streams;   // reserved; first cut is sequential

    const auto&       pctx          = ctx.context();
    const auto&       params        = ctx.params();
    const std::size_t sparse_slots  = params.sparse_slots;
    check_inputs(Probs, V, cfg, batch, seq_len, sparse_slots);

    const std::size_t NH            = cfg.num_heads;
    const std::size_t HD            = cfg.head_dim;
    const std::size_t H             = cfg.hidden();
    const double      output_scale  = params.scale;   // canonical 2^46

    // DIAG (env OBELISK_SMV_SCALE_DIAG): print the actual scale/level of the
    // probs and V inputs relative to canonical. A non-canonical common scale
    // here means the final set_scale(canonical) will mis-record the output
    // scale → garbage decrypt (the SM·V "explosion" with bounded inputs).
    if (std::getenv("OBELISK_SMV_SCALE_DIAG")) {
        std::printf("[smv-diag] P.scale/canon=%.10g  V.scale/canon=%.10g  "
                    "P.L=%zu  V.L=%zu  canon=%.10g\n",
                    Probs[0][0].scale() / output_scale,
                    V[0].scale() / output_scale,
                    Probs[0][0].coeff_modulus_size(),
                    V[0].coeff_modulus_size(), output_scale);
        std::fflush(stdout);
    }
    // PROBS DIAG (env OBELISK_SMV_PROBS_DIAG): scan EVERY head's probs (all i)
    // for max |value|. The blow-up is at the very first multiply (i=0) with
    // bounded V → the huge factor must be a probs ct of SOME head (the earlier
    // dump only showed head 0/3). softmax is per-head; one head's
    // he_inv/update_inv_D may emit a huge slot for some data (SST-2).
    if (std::getenv("OBELISK_SMV_PROBS_DIAG")) {
        PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        auto dmax = [&](const PhantomCiphertext& ct){ sk.decrypt(ctx.context(), ct, pt);
            std::vector<double> s; ctx.encoder().decode(ctx.context(), pt, s);
            double m=0; for(double v:s) m=std::max(m,std::abs(v)); return m; };
        for (std::size_t h = 0; h < cfg.num_heads; ++h) {
            double hm = 0; std::size_t wi = 0;
            for (std::size_t i = 0; i < Probs[h].size(); ++i) { double m = dmax(Probs[h][i]); if (m > hm) { hm = m; wi = i; } }
            std::printf("[smv-probs] head %zu  max|P|=%.4g @i=%zu\n", h, hm, wi);
        }
        std::fflush(stdout);
    }

    auto& relin = ctx.relin_key();
    const std::size_t relin_every = [] {
        if (const char* e = std::getenv("OBELISK_SMV_RELIN_EVERY")) { long v = std::atol(e); if (v > 0) return (std::size_t)v; }
        return (std::size_t)0;
    }();
    // Galois key: step=batch only. Materialize early so the per-i rotation
    // hot loop doesn't trigger key generation mid-flight.
    const auto steps = sm_v_rotation_steps(batch, seq_len);
    auto&      rotk  = ctx.galois_key(steps);

    // ── Complex-paired path (A/B, OBELISK_SMV_COMPLEX=1) ────────────────────
    // Pack V head-dim pairs {2p, 2p+1} into one complex ct, halving the per-row
    // V rotations (768→384) and ct·ct multiplies (768→384 per row), and the
    // relin count too (384 accumulators vs 768):
    //   V_pair[h][p] = V[2p] + i·V[2p+1]
    //   z[h][p]      = Σ_i Probs[h][i] ⊙ Rot_{i·batch}(V_pair[h][p])
    // Probs is REAL, so real ⊙ (a+ib) = (real·a) + i·(real·b): the two output
    // head-dims never mix (no cross-term). unpack_pair (conj+add, level-free)
    // splits z into Out[2p]=2·Re(z) and Out[2p+1]=2·Im(z); the ×2 is absorbed
    // downstream, the same level-free trick qkt uses. Output level and scale
    // are identical to the real path. The added cost is 384 unpack conjugations.
    if (smv_complex_enabled()) {
        const std::size_t HP   = HD / 2;                  // pairs per head
        const int         step = static_cast<int>(batch);

        // Build the 384 complex V_pair once, then drop the real V.
        Tensor Vp(NH * HP);
        for (std::size_t h = 0; h < NH; ++h) {
            for (std::size_t p = 0; p < HP; ++p) {
                const std::size_t c = h * HD + 2 * p;
                Vp[h * HP + p] = obelisk::primitives::pack_pair(ctx, V[c], V[c + 1]);
            }
        }
        V.clear(); V.shrink_to_fit();

        Tensor zacc(NH * HP);                             // complex accumulators
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (i > 0) {
                for (auto& vp : Vp) rotate_vector_inplace(pctx, vp, step, rotk);
            }
            for (std::size_t h = 0; h < NH; ++h) {
                const PhantomCiphertext& P_hi = Probs[h][i];
                for (std::size_t p = 0; p < HP; ++p) {
                    const std::size_t k = h * HP + p;
                    PhantomCiphertext tmp = multiply(pctx, P_hi, Vp[k]);
                    if (relin_every) relinearize_inplace(pctx, tmp, relin);
                    if (i == 0) zacc[k] = std::move(tmp);
                    else        add_inplace(pctx, zacc[k], tmp);
                }
            }
        }

        // relin + rescale + snap each complex accumulator, then split into the
        // two real head-dim channels via level-free unpack (out = 2×AttnOut).
        Tensor out_c(H);
        for (std::size_t h = 0; h < NH; ++h) {
            for (std::size_t p = 0; p < HP; ++p) {
                const std::size_t k = h * HP + p;
                if (!relin_every) relinearize_inplace(pctx, zacc[k], relin);
                rescale_to_next_inplace(pctx, zacc[k]);
                zacc[k].set_scale(output_scale);
                PhantomCiphertext p_out, q_out;
                obelisk::primitives::unpack_pair(ctx, zacc[k], rotk, p_out, q_out);
                const std::size_t c = h * HD + 2 * p;
                out_c[c]     = std::move(p_out);
                out_c[c + 1] = std::move(q_out);
            }
        }
        return out_c;
    }

    Tensor out(H);   // 768 column-packed output ct's; populated below.

    // Outer loop: anti-diagonal index i = cumulative rotation amount in seq.
    // V (block-owned via by-value param) holds the running V_rot. We rotate
    // it by `batch` once per outer step (cumulative) — only ONE Galois key
    // needed (step=batch).
    //
    // No second buffer: rotation is in-place on the block's V, so peak GPU
    // memory is V + Probs + out (768 + 1536 + 768 ct's at L_in).
    const int step = static_cast<int>(batch);
    for (std::size_t i = 0; i < seq_len; ++i) {
        if (i > 0) {
            for (auto& vct : V) {
                rotate_vector_inplace(pctx, vct, step, rotk);
            }
        }
        const Tensor& V_rot = V;   // alias for clarity below

        // Per-head accumulation. All 768 channels at this i consume the same
        // V_rot. Heads are mutually independent — parallelism opportunity
        // once n_streams wiring lands.
        for (std::size_t h = 0; h < NH; ++h) {
            const PhantomCiphertext& P_hi = Probs[h][i];
            const std::size_t        base = h * HD;
            for (std::size_t d = 0; d < HD; ++d) {
                const std::size_t c = base + d;
                PhantomCiphertext tmp = multiply(pctx, P_hi, V_rot[c]);
                // RELIN-PER-PRODUCT (env OBELISK_SMV_RELIN_EVERY): relin each
                // product to degree 2 before accumulating, so out stays degree 2
                // throughout. Caps the degree-3 c2 (sk²) noise buildup that, over
                // 128 deferred accumulations at the low sm_v level (L=3),
                // catastrophically corrupts a RANDOM channel for some data
                // distributions (SST-2 diverges; the exploding channel changes
                // per keygen → noise-driven). Costs 127×768 extra keyswitches.
                // 0/unset = legacy deferred-relin (degree 3, one final relin).
                if (relin_every) relinearize_inplace(pctx, tmp, relin);
                if (i == 0) {
                    out[c] = std::move(tmp);
                } else {
                    add_inplace(pctx, out[c], tmp);
                }
            }
        }
        // STEP DIAG (env OBELISK_SMV_STEP_DIAG): at a few i, scan out + V_rot for
        // the worst channel — to see WHEN (which rotation step) the blow-up
        // appears. If it grows with i → cumulative-rotation noise is the source.
        if (std::getenv("OBELISK_SMV_STEP_DIAG") &&
            (i == 0 || i == 16 || i == 32 || i == 64 || i == 96 || i + 1 == seq_len)) {
            PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
            auto dmax = [&](const PhantomCiphertext& ct){ sk.decrypt(ctx.context(), ct, pt);
                std::vector<double> s; ctx.encoder().decode(ctx.context(), pt, s);
                double m=0; for(double v:s) m=std::max(m,std::abs(v)); return m; };
            double ow=0, vw=0; std::size_t oc=0;
            for (std::size_t c=0;c<H;++c){ double m=dmax(out[c]); if(m>ow){ow=m;oc=c;} }
            vw = dmax(V[oc]);
            std::printf("[smv-step] i=%zu  out worst=%.4g @c=%zu  V_rot[%zu] max=%.4g\n",
                        i, ow, oc, oc, vw);
            std::fflush(stdout);
        }
    }

    // DIAG: decrypt out[0] at three points (post-accumulate / post-relin /
    // post-rescale) to pinpoint which op blows up (env OBELISK_SMV_SCALE_DIAG).
    const bool smv_diag = std::getenv("OBELISK_SMV_SCALE_DIAG") != nullptr;
    auto dec_max = [&](const PhantomCiphertext& ct) -> double {
        PhantomPlaintext pt;
        auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), ct, pt);
        std::vector<double> s; ctx.encoder().decode(ctx.context(), pt, s);
        double m = 0; for (double v : s) m = std::max(m, std::abs(v));
        return m;
    };
    if (smv_diag) {
        // scan ALL channels post-accumulate to find the exploding one
        double wmax = 0; std::size_t warg = 0;
        for (std::size_t c = 0; c < H; ++c) { double m = dec_max(out[c]); if (m > wmax) { wmax = m; warg = c; } }
        std::printf("[smv-diag] post-accum ALL-chan max=%.4g @c=%zu  (V[%zu] max=%.4g)\n",
                    wmax, warg, warg, dec_max(V[warg]));
        std::fflush(stdout);
    }

    // Final relin (only if NOT relin-per-product — then out is already degree 2)
    // + rescale + set_scale per output ct.
    for (std::size_t c = 0; c < H; ++c) {
        if (!relin_every) relinearize_inplace(pctx, out[c], relin);
        rescale_to_next_inplace(pctx, out[c]);
        out[c].set_scale(output_scale);
    }
    if (smv_diag) {
        double wmax = 0; std::size_t warg = 0;
        for (std::size_t c = 0; c < H; ++c) { double m = dec_max(out[c]); if (m > wmax) { wmax = m; warg = c; } }
        std::printf("[smv-diag] post-rescale ALL-chan max=%.4g @c=%zu\n", wmax, warg);
        std::fflush(stdout);
    }

    return out;
}

}  // namespace obelisk::pipeline

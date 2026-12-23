// pipeline::sm_v — per-head Softmax × V with column-packed output.
//
// I/O: anti-diagonal Probs (num_heads × seq_len cts, from softmax) and
// column-packed V (hidden cts) at a shared chain_index/scale → hidden
// column-packed cts, one level consumed, scale snapped to canonical.
//
// Pairing Probs's anti-diagonal-i ct with V cumulatively rotated by i·batch
// slot-aligns key row (sq+i) against query row sq for every (sq, b) at once,
// so the output lands directly in column packing for the downstream
// selfoutput PtCt matmul.
//
// Deferred relinearization: each out[c] accumulates seq_len degree-3
// products (add_inplace preserves the degree) before one final relin —
// saves (seq_len-1) × hidden keyswitch operations vs per-product relin.
//
#include <vector>

#include "sm_v.cuh"

#include "complex_pairing.cuh"  // obelisk::primitives: pack_pair, unpack_pair
#include "phantom.h"   // multiply, add_inplace, relinearize_inplace,
                       // rescale_to_next_inplace, rotate_vector_inplace.

#include <cstdlib>     // std::getenv, std::abs
#include <cstring>     // std::strcmp
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace obelisk::pipeline {

// Toggle for complex-paired SM·V (OBELISK_SMV_COMPLEX=1): pack V head-dim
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

// Rotation strategy (OBELISK_SMV_ONESHOT; default off = cumulative single stride).
//   unset / anything but "1" → cumulative: V is rotated in place by `batch` once
//                 per row, so only the stride key is used (the shipped path).
//   "1"         → one-shot: every row i copies the original V (or the packed
//                 V_pair) and rotates that copy directly by i·batch, which phantom
//                 NAF-decomposes into power-of-two keys — the baseline's direct
//                 rotation, with no key-switch reuse across rows. Real and
//                 complex-paired paths. Ladder rows R1-R2 (README.md), with
//                 OBELISK_QKT_ONESHOT for QK^T.
bool smv_oneshot_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("OBELISK_SMV_ONESHOT");
        return e != nullptr && std::string(e) == "1";
    }();
    return on;
}

std::vector<int>
sm_v_rotation_steps(std::size_t batch, std::size_t seq_len) {
    if (smv_oneshot_enabled()) {
        // NAF power-of-two components of every i·batch, i ∈ [1, seq_len), minus
        // ±N/2 (phantom skips it); plus the conjugation element for the complex
        // path. Server processes use the loaded key set instead.
        const int half = static_cast<int>(batch * seq_len);
        std::set<int> steps;
        for (std::size_t i = 1; i < seq_len; ++i) {
            int value = static_cast<int>(i * batch);
            const bool sign = value < 0;
            value = sign ? -value : value;
            for (int k = 0; value; ++k) {
                const int zk = (value & 1) ? 2 - (value & 0x3) : 0;
                value = (value - zk) >> 1;
                if (zk) {
                    const int comp = (sign ? -zk : zk) * (1 << k);
                    if (std::abs(comp) != half) steps.insert(comp);
                }
            }
        }
        std::vector<int> out(steps.begin(), steps.end());
        if (smv_complex_enabled()) out.push_back(0);
        return out;
    }
    // Cumulative rotation: rotate V_rot by `batch` once per outer iteration.
    // Same step set as QKT — pipeline composers can union and call
    // ctx.galois_key once for both stages.
    if (smv_complex_enabled()) {
        // Complex-paired path also needs the conjugation element (step 0)
        // for its unpack; required when a standalone key set is generated
        // from these steps.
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

    auto& relin = ctx.relin_key();
    const std::size_t relin_every = [] {
        if (const char* e = std::getenv("OBELISK_SMV_RELIN_EVERY")) { long v = std::atol(e); if (v > 0) return (std::size_t)v; }
        return (std::size_t)0;
    }();
    // Galois key: step=batch only. Materialize early so the per-i rotation
    // hot loop doesn't trigger key generation mid-flight.
    const auto steps = sm_v_rotation_steps(batch, seq_len);
    auto&      rotk  = ctx.galois_key(steps);

    // ── Complex-paired path (OBELISK_SMV_COMPLEX=1) ─────────────────────────
    // Pack V head-dim pairs {2p, 2p+1} into one complex ct, halving the per-row
    // V rotations, ct·ct multiplies, and relin count:
    //   V_pair[h][p] = V[2p] + i·V[2p+1]
    //   z[h][p]      = Σ_i Probs[h][i] ⊙ Rot_{i·batch}(V_pair[h][p])
    // Probs is REAL, so real ⊙ (a+ib) = (real·a) + i·(real·b): the two output
    // head-dims never mix (no cross-term). unpack_pair (conj+add, level-free)
    // splits z into Out[2p]=2·Re(z) and Out[2p+1]=2·Im(z); the ×2 is absorbed
    // downstream, the same level-free trick qkt uses. Output level and scale
    // are identical to the real path. The added cost is the unpack conjugations.
    if (smv_complex_enabled()) {
        const std::size_t HP   = HD / 2;                  // pairs per head
        const int         step = static_cast<int>(batch);

        // Build the complex V_pair once, then drop the real V.
        Tensor Vp(NH * HP);
        for (std::size_t h = 0; h < NH; ++h) {
            for (std::size_t p = 0; p < HP; ++p) {
                const std::size_t c = h * HD + 2 * p;
                Vp[h * HP + p] = obelisk::primitives::pack_pair(ctx, V[c], V[c + 1]);
            }
        }
        V.clear(); V.shrink_to_fit();

        Tensor zacc(NH * HP);                             // complex accumulators
        const bool oneshot = smv_oneshot_enabled();
        for (std::size_t i = 0; i < seq_len; ++i) {
            // One-shot: a fresh copy of the packed V rotated directly by i·batch;
            // cumulative (default): Vp itself, rotated by batch once per row.
            Tensor Vr;
            if (oneshot) {
                Vr = Vp;
                if (i > 0) {
                    const int step_i = static_cast<int>(i * batch);
                    for (auto& vr : Vr) rotate_vector_inplace(pctx, vr, step_i, rotk);
                }
            } else if (i > 0) {
                for (auto& vp : Vp) rotate_vector_inplace(pctx, vp, step, rotk);
            }
            const Tensor& V_row = oneshot ? Vr : Vp;
            for (std::size_t h = 0; h < NH; ++h) {
                const PhantomCiphertext& P_hi = Probs[h][i];
                for (std::size_t p = 0; p < HP; ++p) {
                    const std::size_t k = h * HP + p;
                    PhantomCiphertext tmp = multiply(pctx, P_hi, V_row[k]);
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

    Tensor out(H);   // hidden column-packed output ct's; populated below.

    // Outer loop: anti-diagonal index i = cumulative rotation amount in seq.
    // Rotation is in-place on the block-owned V (by-value param), so peak GPU
    // memory is V + Probs + out at L_in; only one Galois key (step=batch).
    const int step = static_cast<int>(batch);
    const bool oneshot = smv_oneshot_enabled();
    for (std::size_t i = 0; i < seq_len; ++i) {
        // One-shot (OBELISK_SMV_ONESHOT=1): a fresh copy of the original V rotated
        // directly by i·batch. Default: V itself, rotated by batch once per row.
        Tensor V_fresh;
        if (oneshot) {
            V_fresh = V;
            if (i > 0) {
                const int step_i = static_cast<int>(i * batch);
                for (auto& vct : V_fresh) rotate_vector_inplace(pctx, vct, step_i, rotk);
            }
        } else if (i > 0) {
            for (auto& vct : V) {
                rotate_vector_inplace(pctx, vct, step, rotk);
            }
        }
        const Tensor& V_rot = oneshot ? V_fresh : V;   // alias for clarity below

        // Per-head accumulation. All channels at this i consume the same
        // V_rot. Heads are mutually independent.
        for (std::size_t h = 0; h < NH; ++h) {
            const PhantomCiphertext& P_hi = Probs[h][i];
            const std::size_t        base = h * HD;
            for (std::size_t d = 0; d < HD; ++d) {
                const std::size_t c = base + d;
                PhantomCiphertext tmp = multiply(pctx, P_hi, V_rot[c]);
                // OBELISK_SMV_RELIN_EVERY: relin each product to degree 2
                // before accumulating — caps the degree-3 c2 (sk²) noise
                // buildup that, over seq_len deferred accumulations at the low
                // sm_v level, can catastrophically corrupt a channel for some
                // data distributions. Costs (seq_len-1)×hidden extra
                // keyswitches. 0/unset = deferred relin (degree 3, one final
                // relin).
                if (relin_every) relinearize_inplace(pctx, tmp, relin);
                if (i == 0) {
                    out[c] = std::move(tmp);
                } else {
                    add_inplace(pctx, out[c], tmp);
                }
            }
        }
    }

    // Final relin (only if NOT relin-per-product — then out is already degree 2)
    // + rescale + set_scale per output ct.
    for (std::size_t c = 0; c < H; ++c) {
        if (!relin_every) relinearize_inplace(pctx, out[c], relin);
        rescale_to_next_inplace(pctx, out[c]);
        out[c].set_scale(output_scale);
    }

    return out;
}

}  // namespace obelisk::pipeline

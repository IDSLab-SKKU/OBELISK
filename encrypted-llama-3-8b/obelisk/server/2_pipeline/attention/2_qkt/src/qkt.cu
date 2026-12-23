// pipeline::qkt — per-head Q·K^T attention logits, anti-diagonal output packing.
//
// Algorithm (faithful per-head):
//
//   for i in [0, seq_len):
//       K_rot = deep_copy(K); if (i > 0) rotate(K_rot[c], i * batch) for all c
//       for h in [0, num_heads):
//           out[h][i] = matmul_ctct(Q, h*HD,  K_rot, h*HD,  HD,  Q.scale)
//
// Rotation sharing: at row i, all 12 heads consume the same K_rot, so the
// 768-ct rotation is amortized across 12 head-inner-sums.
//
// This stage is pure orchestration over the generic ct·ct dot product
// primitive in 1_blocks/matmul_ctct/ — head slicing, anti-diagonal rotation
// strategy, and output assembly live here; the inner kernel does not.
//
// Each head is computed separately: we sum Σ_{c=0..63} per head (matmul_ctct len=HD), producing
// num_heads × seq_len = 1536 distinct output ciphertexts that downstream
// softmax can process per-head.

#include "qkt.cuh"

#include "matmul_ctct.cuh"   // obelisk::blocks::matmul_ctct (inner ct·ct dot)
#include "complex_pairing.cuh"  // obelisk::primitives: pack_pair, multiply_by_i, real_project_double
#include "phantom.h"         // rotate_vector_inplace, sub_inplace.

#include <cstdint>
#include <cstdlib>           // std::getenv (one-shot A/B gate)
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::pipeline {

namespace {

// A/B toggle for the QK^T rotation strategy (default OFF = cumulative).
//
//   unset / "0" → cumulative single-stride key (default; one Galois key,
//                 97,536 keyswitches).
//   "1"         → MOAI's one-shot: every anti-diagonal row freshly copies the
//                 original K and rotates that copy *directly* by i*batch. The
//                 i*batch step is not a single power-of-two, so phantom NAF-
//                 decomposes it into power-of-two component keys (13 distinct,
//                 ~2.46 keyswitches/rotation = 240,384 over all 768 K cts).
//
// This env gate keeps the one-shot vs cumulative comparison reproducible.
inline bool qkt_oneshot_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("OBELISK_QKT_ONESHOT");
        return e != nullptr && std::string(e) == "1";
    }();
    return en;
}

// A/B toggle for complex-paired QK^T (OBELISK_QKT_COMPLEX=1): pack head-dim
// pairs into one complex ct so both the per-row K rotations and the per-head
// ct·ct multiplies halve. Re() extraction via real_project_double (level-free).
inline bool qkt_complex_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("OBELISK_QKT_COMPLEX");
        return e != nullptr && std::string(e) == "1";
    }();
    return en;
}

// Consume-as-you-pack for the complexed path (DEFAULT ON;
// OBELISK_QKT_CONSUME=0 to disable for A/B). Enables 29-key HRC to fit 24 GiB.
// K arrives BY VALUE (this block owns it) and the complexed path never reads it
// again once k_pair is built — yet without this the packed copy accumulates on
// top of the still-live K, so the stage carries |K| + |kp| instead of a constant
// |K remaining| + |kp built|. Releasing each source pair right after pack_pair
// makes those two cancel (K sheds 2 ct per pair, kp gains 1... but qt gains 1
// too, so the sum is flat). Bit-identical: only the free point moves.
// Mirrors what SM·V already does with `V.clear()` after building V_pair.
inline bool qkt_consume_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("OBELISK_QKT_CONSUME");
        return !(e != nullptr && std::string(e) == "0");   // default ON; =0 disables
    }();
    return en;
}

// NAF (non-adjacent form) decomposition — mirrors phantom's util::naf so we can
// pre-compute the exact set of power-of-two component steps the one-shot path
// will request, and seed precisely those Galois keys (no more, no fewer).
std::vector<int> naf_steps(int value) {
    std::vector<int> res;
    const bool sign = value < 0;
    value = value < 0 ? -value : value;
    for (int i = 0; value; ++i) {
        const int zi = (value & 1) ? 2 - (value & 0x3) : 0;
        value = (value - zi) >> 1;
        if (zi) res.push_back((sign ? -zi : zi) * (1 << i));
    }
    return res;
}

}  // namespace

std::vector<int>
qkt_rotation_steps(std::size_t batch, std::size_t seq_len) {
    if (qkt_oneshot_enabled()) {
        // One-shot path: each row i ∈ [1, seq_len) rotates a fresh K copy by
        // i*batch directly. Collect the union of NAF component steps phantom
        // will decompose those rotations into — that is the exact Galois key
        // set the one-shot path needs (13 power-of-two keys at BERT default).
        //
        // phantom's rotate_internal SKIPS any NAF component whose magnitude
        // equals N/2 (= batch*seq_len = sparse_slots = the polynomial's half
        // degree), so we must NOT request a key for it: create_galois_keys_
        // from_steps rejects ±N/2 as "step count too large". Mirror that skip.
        const int half = static_cast<int>(batch * seq_len);   // = N/2
        std::set<int> steps;
        for (std::size_t i = 1; i < seq_len; ++i) {
            const int step = static_cast<int>(i * batch);
            const auto comps = naf_steps(step);
            if (comps.size() == 1) {
                if (std::abs(comps[0]) != half) steps.insert(comps[0]);
            } else {
                for (int c : comps) {
                    if (std::abs(c) != half) steps.insert(c);
                }
            }
        }
        return {steps.begin(), steps.end()};
    }
    // Cumulative rotation strategy (DEFAULT): rotate K_rot by `batch` once per
    // outer iteration. After i iterations K_rot has been rotated by i*batch
    // (mod sparse_slots), which is what the i-th anti-diagonal needs. This
    // trades (seq_len - 1) extra keyswitches per K ct for the freedom to ship
    // only ONE Galois key (~200 MiB on L40S/H200), instead of seq_len-1 keys
    // (~26 GiB at BERT default — does not fit alongside Q/K working set).
    if (qkt_complex_enabled()) {
        // The complex-paired path also needs the conjugation element (step 0)
        // for its Re() projection (real_project_double). Harmless in the full
        // pipeline (the injected BTS key already covers it), but required when
        // a standalone key set is generated from these steps (e.g. qkt_check).
        return {static_cast<int>(batch), 0};
    }
    return {static_cast<int>(batch)};
}

namespace {

void check_inputs(const Tensor&           Q,
                  const Tensor&           K,
                  const AttentionConfig&  cfg,
                  std::size_t             batch,
                  std::size_t             seq_len,
                  std::size_t             sparse_slots) {
    if (cfg.hidden() != cfg.num_heads * cfg.head_dim) {
        throw std::runtime_error(
            "qkt: cfg.hidden()=" + std::to_string(cfg.hidden()) +
            " != num_heads*head_dim=" + std::to_string(cfg.num_heads * cfg.head_dim));
    }
    if (Q.size() != cfg.hidden() || K.size() != cfg.hidden()) {
        throw std::runtime_error(
            "qkt: Q.size()=" + std::to_string(Q.size()) +
            ", K.size()=" + std::to_string(K.size()) +
            " — both must equal cfg.hidden()=" + std::to_string(cfg.hidden()));
    }
    if (batch == 0 || seq_len == 0) {
        throw std::runtime_error("qkt: batch and seq_len must be > 0");
    }
    if (batch * seq_len != sparse_slots) {
        throw std::runtime_error(
            "qkt: batch*seq_len=" + std::to_string(batch * seq_len) +
            " != ctx.sparse_slots=" + std::to_string(sparse_slots));
    }
    if (Q.empty()) return;
    const std::size_t L = Q[0].chain_index();
    const double      s = Q[0].scale();
    for (std::size_t i = 0; i < Q.size(); ++i) {
        if (Q[i].chain_index() != L) {
            throw std::runtime_error(
                "qkt: Q[" + std::to_string(i) + "].chain_index()=" +
                std::to_string(Q[i].chain_index()) + " disagrees with Q[0]=" +
                std::to_string(L));
        }
        if (K[i].chain_index() != L) {
            throw std::runtime_error(
                "qkt: K[" + std::to_string(i) +
                "].chain_index() disagrees with Q[0]");
        }
        if (Q[i].scale() != s || K[i].scale() != s) {
            throw std::runtime_error(
                "qkt: ct scale mismatch at index " + std::to_string(i));
        }
    }
}

}  // namespace

std::vector<Tensor>
qkt(CkksContext&            ctx,
    Tensor                  Q,    // by value — block consumes it
    Tensor                  K,    // by value — block consumes it
    const AttentionConfig&  cfg,
    std::size_t             batch,
    std::size_t             seq_len,
    std::size_t             n_streams) {
    (void)n_streams;   // reserved; first cut is sequential

    const auto&       pctx          = ctx.context();
    const auto&       params        = ctx.params();
    const std::size_t sparse_slots  = params.sparse_slots;
    check_inputs(Q, K, cfg, batch, seq_len, sparse_slots);

    const std::size_t NH            = cfg.num_heads;
    const std::size_t HD            = cfg.head_dim;
    const double      output_scale  = Q[0].scale();    // for set_scale snap

    // ── Complex-paired path (A/B, OBELISK_QKT_COMPLEX=1) ────────────────────
    // Pack head-dim pairs {2p, 2p+1} into one complex ct, halving both the
    // per-row K rotations (768→384) and the per-head ct·ct multiplies (64→32):
    //   q̃      = Q[2p] − i·Q[2p+1]     (built once, not rotated)
    //   k_pair  = K[2p] + i·K[2p+1]     (built once, cumulatively rotated)
    //   out[h][i] = 2·Re( Σ_p q̃[h][p] ⊙ Rot_{i·batch}(k_pair[h][p]) )
    // Q is real, so Re((q0−iq1)(Rot k0 + i Rot k1)) = q0·Rot k0 + q1·Rot k1 =
    // the identical head-dim sum the real path computes. Re via
    // real_project_double (conj+add, level-free); output is 2×QKT (softmax folds
    // the ½ into its 1/√HD scale). Same output level (L_in−1); pack/Re level-free.
    if (qkt_complex_enabled()) {
        const std::size_t HP   = HD / 2;                        // pairs per head
        // Same step set the standalone key gen used ({batch, 0}); in the full
        // pipeline the injected BTS key is returned regardless and covers both.
        auto& rotk = ctx.galois_key(qkt_rotation_steps(batch, seq_len));

        const bool consume = qkt_consume_enabled();
        Tensor qt(NH * HP), kp(NH * HP);
        for (std::size_t h = 0; h < NH; ++h) {
            for (std::size_t p = 0; p < HP; ++p) {
                const std::size_t a = h * HD + 2 * p, b = a + 1;
                PhantomCiphertext ib = Q[b];
                obelisk::primitives::multiply_by_i_inplace(ctx, ib);
                PhantomCiphertext q_tilde = Q[a];
                sub_inplace(pctx, q_tilde, ib);                 // Q[a] − i·Q[b]
                qt[h * HP + p] = std::move(q_tilde);
                kp[h * HP + p] = obelisk::primitives::pack_pair(ctx, K[a], K[b]);
                if (consume) {
                    // Release the two source ct now (K is ours; nothing below
                    // reads it). Move-assigning an empty ct drops the
                    // cuda_auto_ptr, returning the device buffer to the pool.
                    K[a] = PhantomCiphertext();
                    K[b] = PhantomCiphertext();
                }
            }
        }

        if (consume) {
            // Q is dead too: the row loop below reads only qt/kp. Holding it
            // through the loop costs |Q| while `logits` grows to its full size,
            // and the row loop — not the packing loop — is where the stage peak
            // lands. Same pattern as SM·V's `V.clear()` after building V_pair.
            Q.clear(); Q.shrink_to_fit();
        }

        std::vector<Tensor> out(NH);
        for (auto& r : out) r.resize(seq_len);
        const int step = static_cast<int>(batch);
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (i > 0) {
                for (auto& kc : kp) rotate_vector_inplace(pctx, kc, step, rotk);
            }
            for (std::size_t h = 0; h < NH; ++h) {
                PhantomCiphertext z = blocks::matmul_ctct(ctx, qt, h * HP,
                                                          kp, h * HP, HP, output_scale);
                obelisk::primitives::real_project_double_inplace(ctx, z, rotk);
                out[h][i] = std::move(z);
            }
        }
        return out;
    }

    // Materialize Galois key (relin is materialized lazily by matmul_ctct on
    // its first call). Galois we still want eager here so the per-row rotation
    // hot loop doesn't trigger key generation mid-flight.
    const auto steps = qkt_rotation_steps(batch, seq_len);
    auto&      rotk  = ctx.galois_key(steps);

    // Output container: out[h][i] for h in [0, NH), i in [0, seq_len).
    std::vector<Tensor> out(NH);
    for (auto& head_row : out) head_row.resize(seq_len);

    if (qkt_oneshot_enabled()) {
        // ── One-shot path (A/B, OBELISK_QKT_ONESHOT=1) ──────────────────────
        // MOAI's `ct_ct_matrix_mul_colpacking` strategy: at each row i,
        // start from the ORIGINAL K (held in K_orig) and rotate a fresh copy
        // *directly* by i*batch. The i*batch step is not a single power-of-two,
        // so phantom NAF-decomposes it into ~2.46 power-of-two keyswitches per
        // rotation (13 distinct keys, seeded by qkt_rotation_steps above). No
        // keyswitch reuse across rows. Peak GPU memory is higher (Q + K_orig +
        // K_rot copy + Out) — that is the documented cumulative trade-off.
        const Tensor& K_orig = K;
        for (std::size_t i = 0; i < seq_len; ++i) {
            Tensor K_rot = K_orig;   // fresh deep copy of the original K
            if (i > 0) {
                const int step = static_cast<int>(i * batch);
                for (auto& kct : K_rot) {
                    rotate_vector_inplace(pctx, kct, step, rotk);
                }
            }
            for (std::size_t h = 0; h < NH; ++h) {
                const std::size_t base = h * HD;
                out[h][i] = blocks::matmul_ctct(ctx, Q, base, K_rot, base, HD,
                                                output_scale);
            }
        }
        return out;
    }

    // Outer loop: anti-diagonal index i = cumulative rotation amount in seq.
    // K (now block-owned via by-value param) holds the running K_rot. We
    // rotate it by `batch` once per outer step (cumulative), so only one
    // Galois key (step=batch) is ever needed. Trade-off: each K ct
    // accumulates up to (seq_len-1) keyswitches of noise instead of 1;
    // verified empirically that the final ct-ct mult + rescale absorbs
    // this within the cosine/L∞ gate.
    //
    // No second buffer: rotation is in-place on the block's own K, so peak
    // GPU memory is Q + K + Out (~40 GB on L40S for BERT default) instead
    // of Q + K + K_rot + Out (~55 GB; OOMs on L40S 48 GB).
    const int step = static_cast<int>(batch);
    for (std::size_t i = 0; i < seq_len; ++i) {
        if (i > 0) {
            for (auto& kct : K) {
                rotate_vector_inplace(pctx, kct, step, rotk);
            }
        }
        const Tensor& K_rot = K;   // alias for clarity below

        // Per-head accumulation. All 12 heads consume the same K_rot at this
        // row i. Heads are independent — parallelism opportunity once n_streams
        // wiring lands.
        for (std::size_t h = 0; h < NH; ++h) {
            const std::size_t base = h * HD;
            out[h][i] = blocks::matmul_ctct(ctx, Q, base, K_rot, base, HD,
                                            output_scale);
        }
    }

    return out;
}

}  // namespace obelisk::pipeline

// Encrypted gate: blocks::rmsnorm::rmsnorm — LLaMA-3 RMSNorm, BOTH norm sites.
//
//   (a) rmsnorm1: inputs/llama_embed.npy  → block → vs results/rmsnorm1_out.npy
//   (b) rmsnorm2: results/post_res1.npy    → block → vs results/rmsnorm2_out.npy
//
// The block emits the PRESCALED, GAMMA-FREE part (x_h·r_pre, r_pre ≈ (1/256)·
// 1/sqrt(m+eps)); the fixtures include gamma and √S=256. Reference = divide the
// fixture:  ref_h = fixture[:,h] / (256·gamma_h)  (exact — gamma cancels).
//
// Memory: the meansq reduction is cross-hidden, so the full H=4096 ct tensor
// must be resident (no chunking). Fresh encryption is at the ~30-prime chain
// top; holding all 4096 there would OOM, so we encrypt-and-lower each column to
// L_in immediately (peak ≈ H·L_in ≈ 60-70 GiB, fits the 96 GiB box).

#include "rmsnorm_check.cuh"

#include "bts.cuh"          // obelisk::Bts (norm-internal partial BTS path)
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "rmsnorm.cuh"

#include "phantom.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// Gate: aggregate cosine ≥ 0.999 (LN2-wide precedent; float64 floor ≈ 1.0).
constexpr double kCosineThreshold = 0.999;
// gamma near-zero guard before dividing the fixture (spec).
constexpr double kMinAbsGamma = 1e-9;

// Packing geometry (default_preset: sparse_slots = batch*seq = 32768).
constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 4096;   // LLaMA-3-8B hidden

constexpr double      kSqrtS  = 256.0;  // √S = √(2^16); folds with gamma downstream

constexpr const char* kDir = "reference/data/llama/layer0";

void log_gpu_mem(const char* tag) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::cout << "    [mem] " << tag << "  free=" << (free_b >> 20)
              << " MiB / used=" << ((total_b - free_b) >> 20) << " MiB\n";
}

// Encrypt a single-sequence [seq,H] tensor, broadcast over the batch axis, into
// H ciphertexts already lowered to L_in. Gathers each hidden column directly
// from the fixture (no giant [batch,seq,H] buffer), encodes, encrypts, and
// mod-switches to L_in before moving to the next h — so the fresh ~30-prime
// level is held by at most ONE ct at a time (the rest sit at L_in). Sets
// `fresh_L` to the fresh encryption level (informational).
Tensor encrypt_lowered(CkksContext&               ctx,
                       const std::vector<double>& x_seqH,   // [seq, H] row-major
                       std::size_t                L_in,
                       std::size_t&               fresh_L,
                       std::size_t                H) {
    Tensor cts(H);
    std::vector<double> column(kBatch * kSeq);
    fresh_L = 0;
    for (std::size_t h = 0; h < H; ++h) {
        // column[s*batch + b] = x[s, h]  for all b (broadcast over batch).
        for (std::size_t s = 0; s < kSeq; ++s) {
            const double val = x_seqH[s * H + h];
            double* dst = &column[s * kBatch];
            for (std::size_t b = 0; b < kBatch; ++b) dst[b] = val;
        }
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), column, ctx.params().scale, pt);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, cts[h]);
        if (h == 0) fresh_L = cts[h].coeff_modulus_size();
        // Lower to L_in immediately (mod-switch: value/scale preserved).
        const std::size_t cur_L = cts[h].coeff_modulus_size();
        if (L_in > cur_L) throw std::runtime_error("rmsnorm_check: L_in > fresh level");
        if (L_in < cur_L) {
            const std::size_t target_ci = cts[h].chain_index() + (cur_L - L_in);
            mod_switch_to_inplace(ctx.context(), cts[h], target_ci);
        }
        if (std::getenv("OBELISK_RMSNORM_MEMLOG") && (h + 1) % 512 == 0)
            log_gpu_mem(("after " + std::to_string(h + 1) + " cts @L_in").c_str());
    }
    return cts;
}

// One sub-gate. Returns true on PASS. `bts` (non-null) selects the
// norm-internal partial BTS path; `level_cost` is the expected L_in − L_out
// (14 = default, 1 = internal-BTS). `dt_out` returns the block elapsed seconds.
bool run_one(CkksContext&       ctx,
             const std::string& name,
             const std::string& x_path,
             const std::string& fixture_path,
             const std::string& gamma_path,
             std::size_t        L_in,
             Bts*               bts,
             std::size_t        level_cost,
             double&            dt_out) {
    std::cout << "\n[rmsnorm/" << name << "] ---------------------------------------\n";

    // ── Load fixtures ([seq, H] input + reference, [H] gamma) ───────────────
    std::vector<double> x, fixture, gamma;
    try {
        auto xa = io::load_npy_f64(x_path);
        if (xa.shape.size() != 2 || xa.shape[0] != kSeq || xa.shape[1] != kHidden)
            throw std::runtime_error(x_path + ": expected [128, 4096]");
        x = std::move(xa.data);
        auto fa = io::load_npy_f64(fixture_path);
        if (fa.shape.size() != 2 || fa.shape[0] != kSeq || fa.shape[1] != kHidden)
            throw std::runtime_error(fixture_path + ": expected [128, 4096]");
        fixture = std::move(fa.data);
        gamma = io::load_npy_f64_1d(gamma_path);
        if (gamma.size() != kHidden)
            throw std::runtime_error(gamma_path + ": expected [4096]");
    } catch (const std::exception& e) {
        std::cerr << "[rmsnorm/" << name << "] FAIL — fixtures: " << e.what() << "\n";
        return false;
    }

    // OBELISK_RMSNORM_GATE_H=H' gates the first H' hidden columns so the
    // LOWENTRY + GS2 path fits a 46 GB card. The block averages over input.size(), so
    // the reference is recomputed here for the subset: x·γ/sqrt(mean_{h<H'} x² + 1e-5).
    std::size_t H = kHidden;
    if (const char* e = std::getenv("OBELISK_RMSNORM_GATE_H")) {
        const long v = std::atol(e);
        if (v >= 64 && v < static_cast<long>(kHidden)) H = static_cast<std::size_t>(v);
    }
    if (H < kHidden) {
        std::vector<double> xs(kSeq * H), fs(kSeq * H);
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            double ss = 0.0;
            for (std::size_t h = 0; h < H; ++h) { const double v = x[sq * kHidden + h]; ss += v * v; }
            const double r = 1.0 / std::sqrt(ss / static_cast<double>(H) + 1e-5);
            for (std::size_t h = 0; h < H; ++h) {
                xs[sq * H + h] = x[sq * kHidden + h];
                fs[sq * H + h] = x[sq * kHidden + h] * gamma[h] * r;
            }
        }
        x = std::move(xs); fixture = std::move(fs); gamma.resize(H);
        std::cout << "[rmsnorm/" << name << "] width subset H=" << H << " (reference recomputed)\n";
    }

    // gamma near-zero guard (divide-the-fixture requires |gamma| > 1e-9).
    double min_abs_gamma = std::abs(gamma[0]);
    for (double g : gamma) min_abs_gamma = std::min(min_abs_gamma, std::abs(g));
    if (min_abs_gamma <= kMinAbsGamma) {
        std::cerr << "[rmsnorm/" << name << "] FAIL — min|gamma|=" << min_abs_gamma
                  << " ≤ " << kMinAbsGamma << " (cannot divide the fixture)\n";
        return false;
    }

    // meansq envelope (informational; must land in the coeff basin).
    double m_min = 1e300, m_max = 0.0;
    for (std::size_t s = 0; s < kSeq; ++s) {
        double ss = 0.0;
        for (std::size_t h = 0; h < H; ++h) {
            const double v = x[s * H + h]; ss += v * v;
        }
        const double m = ss / static_cast<double>(H);
        m_min = std::min(m_min, m); m_max = std::max(m_max, m);
    }
    std::cout << "[rmsnorm/" << name << "] meansq∈[" << std::scientific << std::setprecision(3)
              << m_min << ", " << m_max << "]  S·m∈[" << std::fixed << std::setprecision(4)
              << 65536.0 * m_min << ", " << 65536.0 * m_max << "]  min|gamma|="
              << std::scientific << min_abs_gamma << std::defaultfloat
              << "  (encrypt @ L_in=" << L_in << ")\n";

    // ── Encrypt-and-lower to L_in (bounded peak) ────────────────────────────
    std::size_t fresh_L = 0;
    Tensor ct_in;
    try {
        ct_in = encrypt_lowered(ctx, x, L_in, fresh_L, H);
    } catch (const std::exception& e) {
        std::cerr << "[rmsnorm/" << name << "] FAIL — encrypt: " << e.what() << "\n";
        return false;
    }
    const std::size_t l_in_seen = ct_in[0].coeff_modulus_size();
    std::cout << "[rmsnorm/" << name << "] encrypted " << H << " cts  (fresh L="
              << fresh_L << " → L_in=" << l_in_seen << ")\n";
    if (std::getenv("OBELISK_RMSNORM_MEMLOG")) log_gpu_mem("resident @L_in");

    // ── Run the block (consumes ct_in) ──────────────────────────────────────
    std::cout << "[rmsnorm/" << name << "] running blocks::rmsnorm"
              << (bts ? " (norm-internal BTS)" : " (default 14-level)") << " ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor out;
    try {
        out = blocks::rmsnorm::rmsnorm(ctx, std::move(ct_in), /*gs_iters=*/1, bts);
    } catch (const std::exception& e) {
        std::cerr << "[rmsnorm/" << name << "] FAIL — block threw: " << e.what() << "\n";
        return false;
    }
    const double dt = std::chrono::duration<double>(
                          std::chrono::system_clock::now() - t0).count();
    dt_out = dt;
    const std::size_t l_out = out[0].coeff_modulus_size();
    const bool level_ok = (l_out == l_in_seen - level_cost);
    std::cout << "[rmsnorm/" << name << "] elapsed=" << std::fixed << std::setprecision(1)
              << dt << " s   L_out=" << l_out << " (=L_in-"
              << level_cost << "? " << (level_ok ? "yes" : "NO") << ")\n"
              << std::defaultfloat;

    // ── Decrypt + compare vs ref_h = fixture[:,h]/(256·gamma_h) ──────────────
    std::vector<double> dec = decrypt_tensor(ctx, out, kBatch, kSeq);  // [batch,seq,H]
    out.clear(); out.shrink_to_fit();

    double dot = 0.0, na = 0.0, nb = 0.0;
    bool finite = true;
    // worst per-dim cosine (reported, not gated).
    double worst_dim_cos = 2.0;
    for (std::size_t h = 0; h < H; ++h) {
        const double inv = 1.0 / (kSqrtS * gamma[h]);
        double d = 0.0, ga = 0.0, gb = 0.0;
        for (std::size_t s = 0; s < kSeq; ++s) {
            const double got = dec[s * H + h];              // lane b=0
            const double ref = fixture[s * H + h] * inv;
            if (!std::isfinite(got)) finite = false;
            dot += ref * got; na += got * got; nb += ref * ref;
            d += ref * got; ga += got * got; gb += ref * ref;
        }
        if (ga > 0.0 && gb > 0.0) {
            const double c = d / (std::sqrt(ga) * std::sqrt(gb));
            worst_dim_cos = std::min(worst_dim_cos, c);
        }
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
    const bool pass = finite && level_ok && std::isfinite(cos) &&
                      (cos >= kCosineThreshold);

    std::cout << "[rmsnorm/" << name << "] cosine=" << std::setprecision(9) << cos
              << "  worst-per-dim=" << worst_dim_cos
              << "  finite=" << (finite ? "yes" : "NO")
              << "  (gate: cos ≥ " << kCosineThreshold
              << ", L_out==L_in-" << level_cost << ", all finite)\n"
              << "[rmsnorm/" << name << "] " << (pass ? "PASS" : "FAIL") << "\n"
              << std::defaultfloat;
    return pass;
}

// 10/14 (B=2 gate 4a): one real layer input, full batch. OBELISK_RMSNORM_TEST_FULL = [256,128,4096]
// float64 (the plaintext mirror's save-hidden). Slot s*256+b of ciphertext h holds x[b,s,h], lowered to
// L_in; the block runs with the coeffs / sink clamp / front boot the caller sets in the env (as the
// decoder does), and the result is compared with x/sqrt(S·(m+eps)), S from the coeffs: the global
// cosine, and per token the least-squares r of the output against the exact r (relative error).
bool run_full(CkksContext& ctx, const std::string& x_path, std::size_t L_in, Bts* bts,
              std::size_t level_cost) {
    std::cout << "\n[rmsnorm/full] " << x_path << "  L_in=" << L_in << "\n";
    auto xa = io::load_npy_f64(x_path);
    if (xa.shape.size() != 3 || xa.shape[0] != kBatch || xa.shape[1] != kSeq || xa.shape[2] != kHidden)
        throw std::runtime_error(x_path + ": expected [256, 128, 4096]");
    const std::vector<double>& x = xa.data;
    double S = 65536.0, eps = 1e-5;
    if (const char* c = std::getenv("OBELISK_RMSNORM_COEFFS")) {
        const auto cf = io::load_npy_f64_1d(c);
        S = cf.at(0); eps = cf.at(1);
    }
    Tensor cts(kHidden);
    std::vector<double> column(kBatch * kSeq);
    for (std::size_t h = 0; h < kHidden; ++h) {
        for (std::size_t sq = 0; sq < kSeq; ++sq)
            for (std::size_t b = 0; b < kBatch; ++b)
                column[sq * kBatch + b] = x[(b * kSeq + sq) * kHidden + h];
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), column, ctx.params().scale, pt);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, cts[h]);
        const std::size_t cur_L = cts[h].coeff_modulus_size();
        if (L_in < cur_L) mod_switch_to_inplace(ctx.context(), cts[h], cts[h].chain_index() + (cur_L - L_in));
    }
    const std::size_t l_in_seen = cts[0].coeff_modulus_size();
    const auto t0 = std::chrono::system_clock::now();
    Tensor out = blocks::rmsnorm::rmsnorm(ctx, std::move(cts), /*gs_iters=*/1, bts);
    const double dt = std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count();
    const std::size_t l_out = out[0].coeff_modulus_size();
    const bool level_ok = (l_out == l_in_seen - level_cost);
    std::vector<double> dec = decrypt_tensor(ctx, out, kBatch, kSeq);   // [batch, seq, H]
    out.clear(); out.shrink_to_fit();
    double dot = 0, na = 0, nb = 0, emax = 0, erms = 0; bool finite = true;
    std::size_t wb = 0, ws = 0;
    for (std::size_t b = 0; b < kBatch; ++b)
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            const double* xv = &x[(b * kSeq + sq) * kHidden];
            const double* gv = &dec[(b * kSeq + sq) * kHidden];
            double ss = 0, gx = 0;
            for (std::size_t h = 0; h < kHidden; ++h) { ss += xv[h] * xv[h]; gx += gv[h] * xv[h]; }
            const double r = 1.0 / std::sqrt(S * (ss / kHidden + eps));
            for (std::size_t h = 0; h < kHidden; ++h) {
                const double ref = xv[h] * r, got = gv[h];
                if (!std::isfinite(got)) finite = false;
                dot += ref * got; na += got * got; nb += ref * ref;
            }
            const double e = (gx / ss) / r - 1.0;             // fitted r vs exact r
            erms += e * e;
            if (std::abs(e) > emax) { emax = std::abs(e); wb = b; ws = sq; }
        }
    erms = std::sqrt(erms / (double)(kBatch * kSeq));
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
    const bool pass = finite && level_ok && std::isfinite(cos) && cos >= 0.9999;
    std::cout << "[rmsnorm/full] elapsed=" << std::fixed << std::setprecision(1) << dt << " s  L_out=" << l_out
              << (level_ok ? " (ok)" : " (LEVEL MISMATCH)") << "  cosine=" << std::setprecision(9) << cos
              << "  r rel err max=" << std::scientific << std::setprecision(3) << emax << " (b=" << wb << " sq=" << ws
              << ") rms=" << erms << std::defaultfloat << "  finite=" << (finite ? "yes" : "NO")
              << "  (gate: cos >= 0.9999)\n[rmsnorm/full] " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

}  // namespace

bool run_rmsnorm_check() {
    try {
        // Norm-internal partial BTS knob (default OFF). ON → construct a Bts
        // engine and pass it to the block; L_out rises from L_in−14 to L_in−1.
        const char* v_ibts = std::getenv("OBELISK_RMSNORM_INTERNAL_BTS");
        const bool internal_bts = v_ibts && *v_ibts && std::string(v_ibts) != "0";

        // Front-boot mode (default OFF). ON → the block boots ct_m (= S·m) before the
        // Clenshaw invsqrt so the whole norm funds from L_in as low as 3 (enables the
        // B=2 decoder schedule: rmsnorm1 accepts the un-boosted layer_out). Needs a
        // Bts engine; L_out = L_in − 1. Auto-scopes in the block (no-op at L_in≥10),
        // so the low-entry test drives L_in = 4 by default (override OBELISK_RMSNORM_LIN).
        const char* v_fb = std::getenv("OBELISK_RMSNORM_FRONT_BOOT");
        const bool front_boot = v_fb && *v_fb && std::string(v_fb) != "0";

        // Low-entry mode (default OFF). ON → the block inserts a single-ct partial
        // BTS mid-invsqrt so the whole norm funds from L_in as low as 12 (removes a
        // downstream hidden-wide boot in the decoder). The mid-BTS needs a Bts
        // engine, so lowentry also forces Bts construction. Meant to run WITH
        // OBELISK_RMSNORM_INTERNAL_BTS=1 (then L_out = L_in − 1).
        const char* v_le = std::getenv("OBELISK_RMSNORM_LOWENTRY");
        const bool lowentry = v_le && *v_le && std::string(v_le) != "0";

        // Default L_in = 15 (the spec's documented minimum; L_out = 1 = L_in−14).
        // The spec "expects 16", but at L_in=16 the cudaMallocAsync pool sizes
        // each of the 4096 persistent input cts at ~33 MiB (≈2× the 16-prime
        // size — it reuses freed fresh-level 30-prime blocks oversized), pushing
        // the cross-hidden-resident tensor to ~135 GiB → OOM on 96 GiB. At L_in=15
        // the buffers are right-sized (~15.5 MiB/ct → ~60 GiB resident, fits with
        // ~32 GiB headroom). This is a gate-harness residency artifact, NOT a
        // block limit — the block is level-generic and yields L_out = L_in−14 for
        // any L_in ≥ 15. Override with OBELISK_RMSNORM_LIN (e.g. =16 on a >140 GiB
        // box). OBELISK_RMSNORM_MEMLOG=1 prints the residency curve.
        //   Low-entry lowers the default (and the OBELISK_RMSNORM_LIN floor) to 12;
        //   fewer primes/ct → even smaller resident footprint (~48 GiB @ L12).
        const std::size_t l_floor = front_boot ? 3u : (lowentry ? 12u : 15u);
        std::size_t L_in = front_boot ? 4u : (lowentry ? 12u : 15u);
        if (const char* v = std::getenv("OBELISK_RMSNORM_LIN")) {
            long l = std::atol(v);
            if (l >= static_cast<long>(l_floor)) L_in = static_cast<std::size_t>(l);
        }

        // Expected per-call level cost (L_in − L_out):
        //   internal_bts (with or without lowentry) → final ×r lands at L_in−1 = 1
        //   lowentry-only (mid-boot, no r-boot)      → r@L_in−6, ×r → L_in−7 = 7
        //   default                                  → 14
        const std::size_t level_cost =
            front_boot   ? std::size_t{1}                                 // ct_m front-boot → ×r @ L_in−1
          : internal_bts ? blocks::rmsnorm::kRmsnormLevelCostInternalBts   // 1
          : lowentry     ? std::size_t{7}
          :                blocks::rmsnorm::kRmsnormLevelCost;             // 14

        std::cout << "[rmsnorm] constructing CkksContext (default_preset) ...\n";
        CkksContext ctx(std::getenv("OBELISK_RMSNORM_DECODER_PRESET") ? CkksParams::decoder_preset()
                                                                      : CkksParams::default_preset());
        (void)ctx.relin_key();   // pre-generate (block squares/multiplies)

        const bool need_bts = internal_bts || lowentry || front_boot;
        std::unique_ptr<Bts> bts;
        if (need_bts) {
            std::cout << "[rmsnorm] "
                      << (lowentry ? "OBELISK_RMSNORM_LOWENTRY=1 " : "")
                      << (internal_bts ? "OBELISK_RMSNORM_INTERNAL_BTS=1 " : "")
                      << "→ constructing Bts (single-ct boot on r; ~8 s) ...\n";
            bts = std::make_unique<Bts>(ctx, BtsParams::default_preset());
        }
        std::cout << "[rmsnorm] path="
                  << (front_boot ? "front-boot" : (lowentry ? "low-entry" : (internal_bts ? "norm-internal-BTS" : "default")))
                  << "  L_in=" << L_in << "  expected L_out = L_in − " << level_cost << "\n";

        // Diagnostic overrides: point the gate at a DEEP layer to reproduce the
        // cascade front-boot divergence cheaply. OBELISK_RMSNORM_TEST_DIR = layer
        // dir (coeffs via OBELISK_RMSNORM_COEFFS, gamma+ref from here);
        // OBELISK_RMSNORM_TEST_IN1 = rmsnorm1 input npy (deep layers: the previous
        // layer's cascade hidden state, which carries the attention sink).
        if (const char* full = std::getenv("OBELISK_RMSNORM_TEST_FULL"); full && *full)
            return run_full(ctx, full, L_in, bts.get(), level_cost);
        const char* td  = std::getenv("OBELISK_RMSNORM_TEST_DIR");
        const std::string dir = td && *td ? std::string(td) : std::string(kDir);
        const char* in1 = std::getenv("OBELISK_RMSNORM_TEST_IN1");
        const std::string in1_path = in1 && *in1 ? std::string(in1)
                                                 : (dir + "/inputs/llama_embed.npy");
        double dt1 = 0.0, dt2 = 0.0;
        const bool g1 = run_one(ctx, "rmsnorm1",
                                in1_path,
                                dir + "/results/rmsnorm1_out.npy",
                                dir + "/weights/rms_in_gamma.npy", L_in,
                                bts.get(), level_cost, dt1);
        const bool g2 = run_one(ctx, "rmsnorm2",
                                dir + "/results/post_res1.npy",
                                dir + "/results/rmsnorm2_out.npy",
                                dir + "/weights/rms_post_gamma.npy", L_in,
                                bts.get(), level_cost, dt2);

        const bool ok = g1 && g2;
        std::cout << "\n[rmsnorm] path="
                  << (front_boot ? "front-boot" : (lowentry ? "low-entry" : (internal_bts ? "norm-internal-BTS" : "default")))
                  << "  L_out=L_in−" << level_cost
                  << "  block elapsed: rmsnorm1=" << std::fixed << std::setprecision(1)
                  << dt1 << "s rmsnorm2=" << dt2 << "s" << std::defaultfloat << "\n";
        std::cout << "[rmsnorm] rmsnorm1=" << (g1 ? "PASS" : "FAIL")
                  << "  rmsnorm2=" << (g2 ? "PASS" : "FAIL")
                  << "  → " << (ok ? "PASS" : "FAIL") << "\n";
        return ok;
    } catch (const std::exception& e) {
        std::cerr << "[rmsnorm] FAIL — exception: " << e.what() << "\n";
        return false;
    }
}

}  // namespace obelisk

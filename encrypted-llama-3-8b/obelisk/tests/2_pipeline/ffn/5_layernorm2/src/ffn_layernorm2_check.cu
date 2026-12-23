// Standalone gate: pipeline::ffn_layernorm2 — L=2-entry u_i-BTS LayerNorm 2.
//
//   ResFFN.npy (encrypt → modswitch L=2) → ffn_layernorm2 → vs LN2_out.npy.
//
// Validates the LN2 depth table (mean-center → BTS u → var → partial BTS
// → invsqrt → partial BTS → final) — accuracy + survival of the 3-BTS scheme.

#include "ffn_layernorm2_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ffn_layernorm2.cuh"
#include "npy.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;
constexpr std::size_t kEntryL = 2;        // retimed Add&Norm entry level
constexpr const char* kBertDir = "reference/data/bert_base/layer0";

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0, nx = 0, ny = 0;
    for (std::size_t i = 0; i < x.size(); ++i) { dot += x[i]*y[i]; nx += x[i]*x[i]; ny += y[i]*y[i]; }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}
double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0; for (std::size_t i = 0; i < x.size(); ++i) s += std::abs(x[i]-y[i]);
    return s / static_cast<double>(x.size());
}
double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0; for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i]-y[i]));
    return m;
}

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) throw std::runtime_error("modswitch_tensor_to_L: target > current");
    if (target_L == start_L) return;
    const std::size_t target_ci = cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) mod_switch_to_inplace(ctx.context(), ct, target_ci);
}

}  // namespace

bool run_ffn_layernorm2_check() {
    std::cout << "[ffn-layernorm2] standalone gate (bert_base/layer0): ResFFN (encrypt→L="
              << kEntryL << ") → ffn_layernorm2 → vs LN2_out.npy\n";

    std::cout << "[ffn-layernorm2] constructing CkksContext + Bts (~8 s) ...\n";
    CkksContext ctx(CkksParams::default_preset());
    Bts bts(ctx, BtsParams::default_preset());

    // ── load fixtures ──  (OBELISK_LN2_DS=<ds> runs CLEAN ResFFN.npy for a
    //     given dataset — diagnostic: isolates LN2 from chained input noise.
    //     γ,β stay bert_base/layer0 (universal layer-0 weights).)
    const char* dsenv = std::getenv("OBELISK_LN2_DS");
    const std::string ds_dir = dsenv ? (std::string("reference/data/") + dsenv) : kBertDir;
    std::cout << "[ffn-layernorm2] dataset (clean ResFFN.npy): " << ds_dir << "\n";
    std::vector<double> ResFFN, LN2_ref, gamma, beta;
    try {
        std::size_t b, s, h;
        ResFFN  = io::load_npy_f64_3d(ds_dir + "/results/ResFFN.npy",   b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) throw std::runtime_error("ResFFN shape");
        LN2_ref = io::load_npy_f64_3d(ds_dir + "/results/LN2_out.npy",  b, s, h);
        gamma   = io::load_npy_f64_1d(std::string(kBertDir) + "/weights/LN2_gamma.npy");
        beta    = io::load_npy_f64_1d(std::string(kBertDir) + "/weights/LN2_beta.npy");
        if (gamma.size() != kHidden || beta.size() != kHidden) throw std::runtime_error("gamma/beta size");
    } catch (const std::exception& e) {
        std::cerr << "[ffn-layernorm2] FAIL — fixtures: " << e.what() << "\n";
        return false;
    }

    // fuse_affine: TRUE → block applies γ,β (output L=14, ref = LN2_out.npy).
    //              FALSE (default) → block emits normalized n only (output L=15,
    //              γ,β fold into the downstream linear); ref = (LN2_out − β)/γ.
    //              This is the L=15 target for the next attention.
    const char* fenv = std::getenv("OBELISK_LN2_FUSE");
    const bool fuse_affine = (fenv && std::string(fenv) == "1");
    std::cout << "[ffn-layernorm2] mode: " << (fuse_affine
        ? "fuse_affine (γ,β applied in-block → L=14)"
        : "FOLDED (n only → L=15; γ,β re-applied in plaintext to mirror the "
          "downstream fold, then compared vs LN2_out)") << "\n";

    // ── encrypt ResFFN, modswitch to L=2 ──
    std::cout << "[ffn-layernorm2] encrypting ResFFN (768 ct) + modswitch to L=" << kEntryL << " ...\n";
    Tensor ct_in = encrypt_tensor(ctx, ResFFN, kBatch, kSeq, kHidden);
    modswitch_tensor_to_L(ctx, ct_in, kEntryL);
    std::cout << "  input L = " << ct_in[0].coeff_modulus_size() << "\n";

    // ── run stage ──
    std::cout << "[ffn-layernorm2] running pipeline::ffn_layernorm2 ...\n";
    auto t0 = std::chrono::system_clock::now();
    Tensor ct_out;
    try {
        ct_out = pipeline::ffn_layernorm2(ctx, bts, ct_in, gamma, beta, 1e-12, fuse_affine);
    } catch (const std::exception& e) {
        std::cerr << "[ffn-layernorm2] FAIL — stage threw: " << e.what() << "\n";
        return false;
    }
    const double dt = std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count();
    const std::size_t L_out = ct_out[0].coeff_modulus_size();
    std::cout << "  elapsed = " << std::fixed << std::setprecision(1) << dt
              << " s   (out L=" << L_out << ", size=" << ct_out.size() << ")\n";

    // ── decrypt + compare ──
    std::vector<double> LN2_he = decrypt_tensor(ctx, ct_out, kBatch, kSeq);
    if (LN2_he.size() != LN2_ref.size()) {
        std::cerr << "[ffn-layernorm2] FAIL — size mismatch (" << LN2_he.size()
                  << " vs " << LN2_ref.size() << ")\n";
        return false;
    }
    // FOLDED: the block emitted normalized n. Re-apply γ,β in plaintext to
    // mirror what the downstream linear sees once γ→W' / β→bias are folded —
    // this is the design-relevant accuracy (vs the raw-n error, which γ<1
    // would otherwise scale back down downstream).
    if (!fuse_affine) {
        for (std::size_t i = 0; i < LN2_he.size(); ++i) {
            const std::size_t h = i % kHidden;
            LN2_he[i] = gamma[h] * LN2_he[i] + beta[h];
        }
    }
    const double cos = cosine(LN2_ref, LN2_he);
    const double me  = mean_abs_err(LN2_ref, LN2_he);
    const double mx  = max_abs_err(LN2_ref, LN2_he);

    constexpr double kCos = 0.999, kMean = 5e-2, kMax = 0.5;
    const bool pass = (cos >= kCos) && (me <= kMean) && (mx <= kMax) &&
                      std::isfinite(cos) && std::isfinite(mx);

    std::cout << std::scientific << std::setprecision(6)
              << "[ffn-layernorm2] cosine=" << cos << "  mean|e|=" << me
              << "  max|e|=" << mx << "  out L=" << L_out << "\n"
              << "[ffn-layernorm2] gates: cosine ≥ " << kCos << "  mean|e| ≤ " << kMean
              << "  max|e| ≤ " << kMax << "\n"
              << "[ffn-layernorm2] " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

}  // namespace obelisk

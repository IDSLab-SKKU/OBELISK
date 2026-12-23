#include "silu_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "silu.cuh"
#include "poly_eval.cuh"

#include "phantom.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// Spec gate: aggregate cosine >= 0.9999 AND max|err| <= 1e-2 (gelu precedent).
// Plaintext ceiling (silu_coeffs.json): cosine 0.999991 / max|err| 2.50e-3, so
// ~4× headroom for CKKS noise on the 5-level poly.
constexpr double kCosineThreshold = 0.9999;
constexpr double kMaxErrThreshold = 1e-2;

// Packing geometry (default_preset: sparse_slots = batch*seq = 32768).
constexpr std::size_t kBatch = 256;
constexpr std::size_t kSeq   = 128;
constexpr std::size_t kInter = 14336;   // LLaMA-3-8B FFN intermediate width

// Column-chunk width: silu is element-wise, so stream the 14336 gate columns
// in chunks (14336 cts at once would OOM). 512 → 28 chunks of 512 exactly;
// peak stays well under 40 GiB (mirrors the ffn K-chunk idea).
constexpr std::size_t kChunk = 512;

// s = gate/8 (caller pre-folds 1/8 into W_gate; here applied test-side at
// plaintext before encrypting — zero HE cost, keeps the silu(gate) reference,
// computed on un-scaled gate, valid).
constexpr double kPrescale = 0.125;

// Modest input level: enough headroom for the 5-level poly (L_out = L_in - 5),
// keeps per-chunk peak low; the cosine gate is level-independent.
constexpr std::size_t kInputL = 10;

constexpr const char* kDir = "reference/data/llama/layer0";

// float64 reference op (the "correct answer") — mirrors _llama_common.silu.
double silu_ref(double x) { return x / (1.0 + std::exp(-x)); }

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) {
        throw std::runtime_error("silu_check: target_L > current ct level");
    }
    if (target_L == start_L) return;
    const std::size_t target_chain_index =
        cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) {
        mod_switch_to_inplace(ctx.context(), ct, target_chain_index);
    }
}

}  // namespace

// prescription mode: OBELISK_SILU_RX_DIR (export_llama_rx_he.py output)
// + OBELISK_SILU_RX_LAYER=l. Installs layer l's Chebyshev series, folds 1/(8 W_l)
// instead of 1/8, and feeds gate values spread evenly over the whole window
// [-0.98·8W, 0.98·8W] (the wiki gate fixture only covers the core). Input level
// OBELISK_SILU_INPUT_L (default 12, the FFN's s level); chunks OBELISK_SILU_CHUNKS.
bool run_silu_rx_check(const std::string& dir, std::size_t layer) {
    try {
        const double W = io::load_npy_f64(dir + "/silu_W.npy").data.at(layer);
        const std::size_t deg = static_cast<std::size_t>(io::load_npy_f64(dir + "/silu_deg.npy").data.at(layer));
        const auto cheb_all = io::load_npy_f64(dir + "/silu_cheb.npy").data;
        std::vector<double> cheb(cheb_all.begin() + layer * 129, cheb_all.begin() + layer * 129 + deg + 1);
        blocks::set_silu_cheb(cheb.data(), cheb.size());
        std::size_t in_L = 12, n_chunks = 2;
        if (const char* e = std::getenv("OBELISK_SILU_INPUT_L")) in_L = static_cast<std::size_t>(std::atol(e));
        if (const char* e = std::getenv("OBELISK_SILU_CHUNKS")) n_chunks = static_cast<std::size_t>(std::atol(e));
        const bool dec_preset = std::getenv("OBELISK_SILU_DECODER_PRESET") != nullptr;
        std::cout << "[silu-rx] layer " << layer << ": window W=" << W << " (gate in [" << -8 * W << ", "
                  << 8 * W << "]), Chebyshev degree " << deg << ", depth " << blocks::silu_level_cost()
                  << ", L_in=" << in_L << (dec_preset ? ", decoder_preset" : ", default_preset") << "\n";
        CkksContext ctx(dec_preset ? CkksParams::decoder_preset() : CkksParams::default_preset());
        double dot = 0, na = 0, nb = 0, max_err = 0, max_err_core = 0;
        bool finite = true, level_ok = true;
        std::size_t l_out_seen = 0;
        const std::size_t npts = n_chunks * kChunk * kSeq;
        for (std::size_t ch = 0; ch < n_chunks; ++ch) {
            std::vector<double> flat(kBatch * kSeq * kChunk), gate_v(kSeq * kChunk);
            for (std::size_t sq = 0; sq < kSeq; ++sq)
                for (std::size_t j = 0; j < kChunk; ++j) {
                    const std::size_t idx = (ch * kChunk + j) * kSeq + sq;      // 0..npts-1
                    gate_v[sq * kChunk + j] = 0.98 * 8.0 * W * (2.0 * (idx + 0.5) / npts - 1.0);
                }
            for (std::size_t b = 0; b < kBatch; ++b)
                for (std::size_t sq = 0; sq < kSeq; ++sq)
                    for (std::size_t j = 0; j < kChunk; ++j)
                        flat[(b * kSeq + sq) * kChunk + j] = gate_v[sq * kChunk + j] * kPrescale / W;
            Tensor ct = encrypt_tensor(ctx, flat, kBatch, kSeq, kChunk);
            modswitch_tensor_to_L(ctx, ct, in_L);
            const std::size_t l_in = ct[0].coeff_modulus_size();
            Tensor out = blocks::silu(ctx, ct);
            l_out_seen = out[0].coeff_modulus_size();
            if (l_out_seen != l_in - blocks::silu_level_cost()) level_ok = false;
            auto dec = decrypt_tensor(ctx, out, kBatch, kSeq);
            for (std::size_t sq = 0; sq < kSeq; ++sq)
                for (std::size_t j = 0; j < kChunk; ++j) {
                    const double x = gate_v[sq * kChunk + j];
                    const double got = dec[sq * kChunk + j], exp = silu_ref(x);
                    if (!std::isfinite(got)) finite = false;
                    dot += exp * got; na += got * got; nb += exp * exp;
                    max_err = std::max(max_err, std::abs(got - exp));
                    if (std::abs(x) <= 8.0) max_err_core = std::max(max_err_core, std::abs(got - exp));
                }
        }
        blocks::set_silu_cheb(nullptr, 0);
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
        const bool ok = finite && level_ok && cos >= kCosineThreshold && max_err <= kMaxErrThreshold;
        std::cout << "[silu-rx] points " << npts << "  cosine " << std::setprecision(9) << cos
                  << "  max|err| " << std::scientific << max_err << " (|gate|<=8: " << max_err_core << ")"
                  << std::defaultfloat << "  L_out " << l_out_seen << (level_ok ? " (ok)" : " (LEVEL MISMATCH)")
                  << "  finite " << (finite ? "yes" : "NO") << "\n[silu-rx] " << (ok ? "PASS" : "FAIL") << "\n";
        return ok;
    } catch (const std::exception& e) {
        std::cerr << "[silu-rx] FAIL — exception: " << e.what() << "\n";
        return false;
    }
}

// OBELISK_SILU_CHEB_UNIT=1: evaluate single Chebyshev polynomials T_k with
// eval_cheb_bsgs on one ciphertext of u in [-0.98, 0.98] and compare with
// cos(k·acos u) — locates evaluator bugs by degree.
bool run_cheb_unit_check() {
    CkksContext ctx(CkksParams::decoder_preset());
    const std::size_t slots = kBatch * kSeq;
    std::vector<double> u(slots);
    for (std::size_t i = 0; i < slots; ++i) u[i] = 0.98 * (2.0 * (i + 0.5) / slots - 1.0);
    bool ok = true;
    for (std::size_t k : {1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127}) {
        std::vector<double> c(k + 1, 0.0); c[k] = 1.0;
        Tensor ct = encrypt_tensor(ctx, u, kBatch, kSeq, 1);
        modswitch_tensor_to_L(ctx, ct, 12);
        PhantomCiphertext y = obelisk::primitives::eval_cheb_bsgs(ctx, ctx.relin_key(), ct[0], c.data(), c.size(),
                                                                  ctx.params().scale);
        Tensor out{y};
        auto dec = decrypt_tensor(ctx, out, kBatch, kSeq);
        double err = 0;
        for (std::size_t i = 0; i < slots; ++i)                          // same [b, sq] layout both ways
            err = std::max(err, std::abs(dec[i] - std::cos(k * std::acos(u[i]))));
        const std::size_t used = 12 - y.coeff_modulus_size();
        std::cout << "[cheb-unit] T_" << k << ": max|err| " << std::scientific << err << std::defaultfloat
                  << "  levels " << used << " (expected " << obelisk::primitives::cheb_bsgs_depth(k + 1) << ")\n";
        if (err > 1e-3 || used != obelisk::primitives::cheb_bsgs_depth(k + 1)) ok = false;
    }
    if (const char* d = std::getenv("OBELISK_SILU_RX_DIR"); d && d[0]) {   // dense layer series
        const auto W = io::load_npy_f64(std::string(d) + "/silu_W.npy").data;
        const auto D = io::load_npy_f64(std::string(d) + "/silu_deg.npy").data;
        const auto CH = io::load_npy_f64(std::string(d) + "/silu_cheb.npy").data;
        for (std::size_t l : {0, 21, 31}) {
            const std::size_t n = static_cast<std::size_t>(D[l]) + 1;
            std::vector<double> c(CH.begin() + l * 129, CH.begin() + l * 129 + n);
            for (int variant = 0; variant < 2; ++variant) {
                std::vector<double> cv = c;
                if (variant == 1) for (std::size_t k = 3; k < n; k += 2) cv[k] = 0.0;   // drop ~1e-14 odd terms
                Tensor ct = encrypt_tensor(ctx, u, kBatch, kSeq, 1);
                modswitch_tensor_to_L(ctx, ct, 12);
                PhantomCiphertext y = obelisk::primitives::eval_cheb_bsgs(ctx, ctx.relin_key(), ct[0], cv.data(),
                                                                          cv.size(), ctx.params().scale);
                Tensor out{y};
                auto dec = decrypt_tensor(ctx, out, kBatch, kSeq);
                double err = 0, ref_max = 0;
                for (std::size_t i = 0; i < slots; ++i) {
                    double r = 0;
                    for (std::size_t k = 0; k < n; ++k) r += cv[k] * std::cos(k * std::acos(u[i]));
                    err = std::max(err, std::abs(dec[i] - r)); ref_max = std::max(ref_max, std::abs(r));
                }
                std::cout << "[cheb-unit] layer " << l << " series (W " << W[l] << ", n " << n
                          << (variant ? ", odd>1 zeroed" : "") << "): max|err| " << std::scientific << err
                          << " (|p|max " << ref_max << ")" << std::defaultfloat << "  levels "
                          << (12 - y.coeff_modulus_size()) << "\n";
            }
        }
    }
    std::cout << "[cheb-unit] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

bool run_silu_check() {
    if (std::getenv("OBELISK_SILU_CHEB_UNIT")) return run_cheb_unit_check();
    if (const char* d = std::getenv("OBELISK_SILU_RX_DIR"); d && d[0]) {
        std::size_t layer = 31;
        if (const char* e = std::getenv("OBELISK_SILU_RX_LAYER")) layer = static_cast<std::size_t>(std::atol(e));
        return run_silu_rx_check(d, layer);
    }
    try {
        // ── Load gate fixture [S=128, INTER=14336] ──────────────────────
        auto gate = io::load_npy_f64(std::string(kDir) + "/results/gate.npy");
        if (gate.shape.size() != 2 || gate.shape[0] != kSeq ||
            gate.shape[1] != kInter) {
            throw std::runtime_error(
                "gate.npy: expected [128, 14336] (got rank " +
                std::to_string(gate.shape.size()) + ")");
        }
        const double* g = gate.data.data();   // g[sq*kInter + c]

        double gmin = g[0], gmax = g[0];
        for (double v : gate.data) { gmin = std::min(gmin, v); gmax = std::max(gmax, v); }

        std::cout << "[silu] gate fixture [" << kSeq << "," << kInter
                  << "]  range=[" << std::fixed << std::setprecision(3)
                  << gmin << ", " << gmax << "]  s=gate/8 ∈ ["
                  << gmin * kPrescale << ", " << gmax * kPrescale << "]\n";
        std::cout << "[silu] constructing CkksContext (default_preset) ...\n";
        CkksContext ctx(CkksParams::default_preset());

        const std::size_t n_chunks_total = (kInter + kChunk - 1) / kChunk;

        // ── Aggregate stats over ALL columns (honest full-tensor coverage) ─
        double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        bool finite = true, level_ok = true;
        std::size_t l_in_seen = 0, l_out_seen = 0, chunk = 0;

        for (std::size_t c0 = 0; c0 < kInter; c0 += kChunk) {
            const std::size_t cw = std::min(kChunk, kInter - c0);

            // Build [batch, seq, cw] flat, broadcasting the single sequence
            // over batch and applying the 1/8 prescale:
            //   flat[b, sq, j] = gate[sq, c0+j] / 8   for all b.
            std::vector<double> flat(kBatch * kSeq * cw);
            for (std::size_t b = 0; b < kBatch; ++b) {
                for (std::size_t sq = 0; sq < kSeq; ++sq) {
                    double* dst = &flat[(b * kSeq + sq) * cw];
                    const double* src = &g[sq * kInter + c0];
                    for (std::size_t j = 0; j < cw; ++j) dst[j] = src[j] * kPrescale;
                }
            }

            Tensor ct = encrypt_tensor(ctx, flat, kBatch, kSeq, cw);
            modswitch_tensor_to_L(ctx, ct, kInputL);
            const std::size_t l_in = ct[0].coeff_modulus_size();
            l_in_seen = l_in;

            Tensor out = blocks::silu(ctx, ct);
            const std::size_t l_out = out[0].coeff_modulus_size();
            l_out_seen = l_out;
            if (l_out != l_in - blocks::kSiluLevelCost) level_ok = false;

            auto dec = decrypt_tensor(ctx, out, kBatch, kSeq);  // [batch, seq, cw]

            // Compare lane b=0 against silu(gate) for every column in the chunk.
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                for (std::size_t j = 0; j < cw; ++j) {
                    const double got = dec[(sq * cw) + j];             // b=0
                    const double exp = silu_ref(g[sq * kInter + c0 + j]);
                    if (!std::isfinite(got)) finite = false;
                    dot += exp * got; na += got * got; nb += exp * exp;
                    max_err = std::max(max_err, std::abs(got - exp));
                }
            }

            ++chunk;
            std::cout << "[silu] chunk " << chunk << "/" << n_chunks_total
                      << "  cols [" << c0 << "," << (c0 + cw) << ")  L_in="
                      << l_in << " L_out=" << l_out
                      << " (=L_in-" << blocks::kSiluLevelCost << "? "
                      << (l_out == l_in - blocks::kSiluLevelCost ? "yes" : "NO")
                      << ")\n";
        }

        const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
        const bool ok = finite && level_ok &&
                        (cos >= kCosineThreshold) && (max_err <= kMaxErrThreshold);

        std::cout << "\n[silu] summary  (gate: cosine >= " << kCosineThreshold
                  << ", max|err| <= " << kMaxErrThreshold << ", L_out == L_in-"
                  << blocks::kSiluLevelCost << ", all finite)\n"
                  << "  columns    = " << kInter << "  (" << chunk << " chunks of "
                  << kChunk << ", full-tensor coverage)\n"
                  << "  cosine     = " << std::setprecision(9) << cos
                  << "  (gate >= " << kCosineThreshold << ")\n"
                  << "  max|err|   = " << std::scientific << max_err
                  << std::defaultfloat << "  (gate <= " << kMaxErrThreshold << ")\n"
                  << "  L_in       = " << l_in_seen << "  L_out = " << l_out_seen
                  << "  (=L_in-" << blocks::kSiluLevelCost << "? "
                  << (level_ok ? "yes" : "NO") << ")\n"
                  << "  finite     = " << (finite ? "yes" : "NO") << "\n"
                  << "[silu] " << (ok ? "PASS" : "FAIL") << "\n";
        return ok;
    } catch (const std::exception& e) {
        std::cerr << "[silu] FAIL — exception: " << e.what() << "\n";
        return false;
    }
}

}  // namespace obelisk

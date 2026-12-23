// Gate: 2_pipeline/ffn_llama — LLaMA-3-8B layer-0 SwiGLU FFN assembled
// end-to-end and gated on ffn_out.npy. See ffn_llama_check.cuh.

#include "ffn_llama_check.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ffn_llama.cuh"
#include "matmul_ptct.cuh"
#include "npy.cuh"
#include "phantom.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace obelisk {

namespace {

// ── Model / packing shape (LLaMA-3-8B, default_preset sparse_slots=32768) ─────
constexpr std::size_t kBatch = 256;
constexpr std::size_t kSeq   = 128;
constexpr std::size_t kH     = 4096;
constexpr std::size_t kInter = 14336;

// Entry level: gate matmul(−1) → silu(−5) → gate⊙up(−1) → drain→L3 → W_down(−1).
// L=13 (the shared LLaMA decoder anchor) leaves the silu 5-level poly comfortable
// headroom (h drains L6→L3) and lands ffn_out at L2. The FFN chain has ~3 levels
// of slack at L13; picked for a clean drain-to-L3 with the accumulator at L2.
constexpr std::size_t kEntryL     = 13;
constexpr std::size_t kDrainL     = 3;    // h drain level before W_down
constexpr std::size_t kTargetOutL = 2;    // ffn_out level (= kDrainL − 1)

constexpr double kSiluPrescale = 0.125;   // 1/8, folded into W_gate (silu contract)
constexpr double kRmsGammaFold = 256.0;   // √S folded into W_gate/W_up (√65536)

// ── Gate thresholds ──────────────────────────────────────────────────────────
constexpr double kCosThreshold   = 0.999;   // pipeline precedent
constexpr double kMaxAbsGuard    = 100.0;   // divergence guard
constexpr double kSwigluCosThresh = 0.999;  // informational cross-check

constexpr const char* kDir = "reference/data/llama/layer0";

void print_mem(const char* tag) {
    std::size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    std::cout << "  [mem " << tag << "] used=" << std::fixed << std::setprecision(2)
              << (t - f) / (1024.0 * 1024.0 * 1024.0) << " GiB\n" << std::defaultfloat;
}

std::vector<double> decrypt_ct(const CkksContext& ctx, const PhantomCiphertext& ct) {
    PhantomPlaintext pt;
    auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct, pt);
    std::vector<double> slots;
    ctx.encoder().decode(ctx.context(), pt, slots);
    return slots;
}

// Encrypt one column-packed hidden dim directly at chain index `ci` (born at
// kEntryL — no fresh-top encrypt + modswitch churn for all kH cts).
PhantomCiphertext encrypt_col_at_ci(CkksContext& ctx, const std::vector<double>& col,
                                    std::size_t ci) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), col, ctx.params().scale, pt, ci);
    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    return ct;
}

// Folded DevWeight from a COLUMN slice [., c0:c0+cw] of row-major [rows × total],
// optionally scaling every entry by `scale` (W_gate carries the 1/8 prescale).
blocks::DevWeight dev_col_slice(const std::vector<double>& mat, std::size_t rows,
                                std::size_t total_cols, std::size_t c0, std::size_t cw,
                                double scale) {
    std::vector<double> slice(rows * cw);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t j = 0; j < cw; ++j)
            slice[r * cw + j] = mat[r * total_cols + (c0 + j)] * scale;
    return blocks::DevWeight(std::move(slice), rows, cw);
}

// Folded DevWeight from a ROW slice [r0:r0+rw, .] of row-major [total × cols]
// (W_down per-chunk slice: chunk k owns intermediate rows [k·K, (k+1)·K)).
blocks::DevWeight dev_row_slice(const std::vector<double>& mat, std::size_t cols,
                                std::size_t r0, std::size_t rw) {
    std::vector<double> slice(rw * cols);
    for (std::size_t r = 0; r < rw; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            slice[r * cols + c] = mat[(r0 + r) * cols + c];
    return blocks::DevWeight(std::move(slice), rw, cols);
}

struct CosAcc {
    double dot = 0, nx = 0, ny = 0;
    void add(double he, double tr) { dot += he * tr; nx += he * he; ny += tr * tr; }
    double cos() const { double d = std::sqrt(nx) * std::sqrt(ny); return d > 0 ? dot / d : 0.0; }
};

}  // namespace

bool run_ffn_llama_check() {
    std::cout << "[ffn-llama] LLaMA-3-8B layer-0 SwiGLU FFN END-TO-END "
                 "(gate: ffn_out.npy)\n"
              << "[ffn-llama] H=" << kH << " inter=" << kInter
              << "  packing batch=" << kBatch << " seq=" << kSeq
              << "  entry L=" << kEntryL << " (silu 5 levels, drain→L" << kDrainL
              << ", ffn_out L=" << kTargetOutL << ")\n";

    // K-chunk width (env OBELISK_FFN_CHUNK_K, default 128; clamped to a divisor).
    const std::size_t K        = pipeline::ffn_llama_chunk_k(kInter);
    const std::size_t n_chunks = kInter / K;
    std::cout << "[ffn-llama] chunk_k=" << K << "  (" << n_chunks << " chunks of "
              << K << ", inter/" << K << ")\n";

    // ── 1. Load fixtures ─────────────────────────────────────────────────────
    std::vector<double> rms2, gamma_post, ffn_ref, swiglu_ref;
    std::vector<double> Wg_f, Wu_f, Wd_f;
    try {
        auto a_rms2 = io::load_npy_f64(std::string(kDir) + "/results/rmsnorm2_out.npy");
        if (a_rms2.shape.size() != 2 || a_rms2.shape[0] != kSeq || a_rms2.shape[1] != kH)
            throw std::runtime_error("rmsnorm2_out.npy shape != [128,4096]");
        rms2 = std::move(a_rms2.data);

        gamma_post = io::load_npy_f64_1d(std::string(kDir) + "/weights/rms_post_gamma.npy");
        if (gamma_post.size() != kH) throw std::runtime_error("rms_post_gamma.npy size != 4096");

        auto a_ffn = io::load_npy_f64(std::string(kDir) + "/results/ffn_out.npy");
        if (a_ffn.shape.size() != 2 || a_ffn.shape[0] != kSeq || a_ffn.shape[1] != kH)
            throw std::runtime_error("ffn_out.npy shape != [128,4096]");
        ffn_ref = std::move(a_ffn.data);

        auto a_sw = io::load_npy_f64(std::string(kDir) + "/results/swiglu.npy");
        if (a_sw.shape.size() != 2 || a_sw.shape[0] != kSeq || a_sw.shape[1] != kInter)
            throw std::runtime_error("swiglu.npy shape != [128,14336]");
        swiglu_ref = std::move(a_sw.data);

        auto a_wg = io::load_npy_f64(std::string(kDir) + "/folded/W_gate.npy");
        auto a_wu = io::load_npy_f64(std::string(kDir) + "/folded/W_up.npy");
        auto a_wd = io::load_npy_f64(std::string(kDir) + "/folded/W_down.npy");
        if (a_wg.shape.size() != 2 || a_wg.shape[0] != kH || a_wg.shape[1] != kInter)
            throw std::runtime_error("folded/W_gate.npy shape != [4096,14336]");
        if (a_wu.shape[0] != kH || a_wu.shape[1] != kInter)
            throw std::runtime_error("folded/W_up.npy shape != [4096,14336]");
        if (a_wd.shape[0] != kInter || a_wd.shape[1] != kH)
            throw std::runtime_error("folded/W_down.npy shape != [14336,4096]");
        Wg_f = std::move(a_wg.data); Wu_f = std::move(a_wu.data); Wd_f = std::move(a_wd.data);
    } catch (const std::exception& e) {
        std::cerr << "[ffn-llama] FAIL — fixtures: " << e.what() << "\n";
        return false;
    }
    std::cout << "[ffn-llama] loaded rmsnorm2_out[128,4096], ffn_out[128,4096], "
                 "swiglu[128,14336], folded W_{gate,up,down}, rms_post_gamma[4096]\n";

    // ── 2. Gamma-free normed input:  blk[sq,c] = rmsnorm2_out[sq,c]/(256·γ[c]) ─
    // (folded W_gate/W_up carry the 256·γ back → exact rmsnorm(x)·γ @ W.)
    std::vector<double> blk(kSeq * kH);
    for (std::size_t sq = 0; sq < kSeq; ++sq)
        for (std::size_t c = 0; c < kH; ++c)
            blk[sq * kH + c] = rms2[sq * kH + c] / (kRmsGammaFold * gamma_post[c]);

    // ── 3. Context ───────────────────────────────────────────────────────────
    print_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    (void)ctx.relin_key();
    print_mem("after-ctx");

    // ── 4. Folded DevWeights (per chunk) ─────────────────────────────────────
    //   W_gate[k]: col slice [k·K:(k+1)·K] of [4096×14336], ×(1/8) prescale.
    //   W_up[k]  : col slice [k·K:(k+1)·K] of [4096×14336], no prescale.
    //   W_down[k]: row slice [k·K:(k+1)·K] of [14336×4096].
    pipeline::FfnLlamaWeights w;
    w.W_gate.reserve(n_chunks); w.W_up.reserve(n_chunks); w.W_down.reserve(n_chunks);
    for (std::size_t k = 0; k < n_chunks; ++k) {
        w.W_gate.push_back(dev_col_slice(Wg_f, kH, kInter, k * K, K, kSiluPrescale));
        w.W_up.push_back(dev_col_slice(Wu_f, kH, kInter, k * K, K, 1.0));
        w.W_down.push_back(dev_row_slice(Wd_f, kH, k * K, K));
    }
    std::cout << "[ffn-llama] built " << n_chunks << " folded chunk DevWeights each of "
                 "W_{gate,up,down}\n";

    // ── 5. Encrypt input @ kEntryL (per-ct; the L=13 tensor is ~52 GiB) ───────
    std::size_t entry_ci;
    {
        std::vector<double> zero(kBatch * kSeq, 0.0);
        PhantomCiphertext probe = encrypt_col_at_ci(ctx, zero, /*ci=*/1);
        const std::size_t Lmax = probe.coeff_modulus_size();
        if (Lmax < kEntryL) {
            std::cerr << "[ffn-llama] FAIL — fresh encrypt L=" << Lmax
                      << " < entry L=" << kEntryL << "\n";
            return false;
        }
        entry_ci = probe.chain_index() + (Lmax - kEntryL);
        std::cout << "[ffn-llama] fresh encrypt L=" << Lmax << " (chain_index="
                  << probe.chain_index() << ") → encode at chain_index=" << entry_ci
                  << " for L=" << kEntryL << "\n";
    }
    std::cout << "[ffn-llama] encrypting input (" << kH << " ct) at L=" << kEntryL << " ...\n";
    Tensor input(kH);
    {
        std::vector<double> col(kBatch * kSeq);
        for (std::size_t c = 0; c < kH; ++c) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const double v = blk[sq * kH + c];
                double* dst = &col[sq * kBatch];
                for (std::size_t b = 0; b < kBatch; ++b) dst[b] = v;
            }
            input[c] = encrypt_col_at_ci(ctx, col, entry_ci);
            if ((c + 1) % 1024 == 0)
                print_mem((std::string("encrypt ") + std::to_string(c + 1) + "/" +
                           std::to_string(kH)).c_str());
        }
    }
    if (input[0].coeff_modulus_size() != kEntryL) {
        std::cerr << "[ffn-llama] FAIL — input delivered at L="
                  << input[0].coeff_modulus_size() << " != " << kEntryL << "\n";
        return false;
    }
    print_mem("after-encrypt (input @ L13)");

    // ── 6. swiglu cross-check capture mask (small subset of chunks) ──────────
    std::vector<char> cap_mask(n_chunks, 0);
    const std::size_t cap_chunks[] = {0, n_chunks / 4, n_chunks / 2,
                                      (3 * n_chunks) / 4, n_chunks - 1};
    for (std::size_t k : cap_chunks) if (k < n_chunks) cap_mask[k] = 1;
    std::vector<std::pair<std::size_t, Tensor>> captured;

    // ── 7. Run the pipeline ──────────────────────────────────────────────────
    setenv("OBELISK_FFN_LLAMA_TRACE", "1", /*overwrite=*/0);  // stage_mem prints
    Tensor ffn;
    auto t_run = std::chrono::system_clock::now();
    try {
        ffn = pipeline::ffn_llama(ctx, std::move(input), w, kH, kInter, K, kDrainL,
                                  &cap_mask, &captured);
    } catch (const std::exception& e) {
        std::cerr << "[ffn-llama] FAIL — pipeline threw: " << e.what() << "\n";
        return false;
    }
    const double run_s = std::chrono::duration<double>(
        std::chrono::system_clock::now() - t_run).count();
    const double peak_gib = pipeline::ffn_llama_last_peak_gib();
    print_mem("after-pipeline");

    // ── 8. Decrypt ffn_out + compare to ffn_out.npy ──────────────────────────
    // ffn[c].slot[sq·batch+b] = ffn_out[sq,c] (broadcast over b; compare b=0).
    const std::size_t l_out = ffn.empty() ? 0 : ffn[0].coeff_modulus_size();
    CosAcc agg;
    double max_err = 0.0, max_abs = 0.0, ref_abs = 0.0;
    bool finite = true;
    double col_min = 2.0, col_max = -2.0;
    for (std::size_t c = 0; c < kH; ++c) {
        const auto slots = decrypt_ct(ctx, ffn[c]);
        CosAcc col;
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            const double he = slots[sq * kBatch + 0];
            const double tr = ffn_ref[sq * kH + c];
            if (!std::isfinite(he)) finite = false;
            max_abs = std::max(max_abs, std::abs(he));
            max_err = std::max(max_err, std::abs(he - tr));
            agg.add(he, tr);
            col.add(he, tr);
        }
        const double cc = col.cos();
        col_min = std::min(col_min, cc); col_max = std::max(col_max, cc);
    }
    for (double v : ffn_ref) ref_abs = std::max(ref_abs, std::abs(v));
    const double agg_cos = agg.cos();

    // ── 9. swiglu cross-check (captured chunk subset) ────────────────────────
    // captured[i].second[j].slot[sq·B+b] = swiglu[sq, k·K + j] (compare b=0).
    CosAcc sw_agg;
    double sw_min = 2.0, sw_max = -2.0, sw_maxerr = 0.0;
    std::cout << "\n[ffn-llama] swiglu (=silu(gate)⊙up) cross-check (captured chunks):\n";
    for (auto& kv : captured) {
        const std::size_t k = kv.first;
        Tensor& hk = kv.second;
        CosAcc cc;
        for (std::size_t j = 0; j < hk.size(); ++j) {
            const auto slots = decrypt_ct(ctx, hk[j]);
            const std::size_t col = k * K + j;
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const double he = slots[sq * kBatch + 0];
                const double tr = swiglu_ref[sq * kInter + col];
                cc.add(he, tr); sw_agg.add(he, tr);
                sw_maxerr = std::max(sw_maxerr, std::abs(he - tr));
            }
        }
        const double c = cc.cos();
        sw_min = std::min(sw_min, c); sw_max = std::max(sw_max, c);
        std::cout << "    chunk " << std::setw(3) << k << "  cols [" << k * K << ","
                  << (k * K + hk.size()) << ")  swiglu cos=" << std::fixed
                  << std::setprecision(6) << c << std::defaultfloat << "\n";
    }

    // ── 10. Report + gate ────────────────────────────────────────────────────
    std::cout << "\n================= THE NUMBER =================\n"
              << "[ffn-llama] ffn_out AGGREGATE cosine = " << std::fixed << std::setprecision(6)
              << agg_cos << "\n"
              << "[ffn-llama] ffn_out per-column cosine: min=" << col_min
              << " max=" << col_max << "  (" << kH << " hidden columns)\n"
              << "[ffn-llama] ffn_out max|err| = " << std::scientific << std::setprecision(4)
              << max_err << "   max|out| = " << max_abs << "  (ref |max|=" << ref_abs << ")\n"
              << std::defaultfloat
              << "[ffn-llama] all-finite=" << (finite ? "YES" : "NO") << "   L_out=" << l_out
              << " (target " << kTargetOutL << ")\n"
              << "[ffn-llama] swiglu cross-check (" << captured.size() << " chunks): agg cos="
              << std::fixed << std::setprecision(6) << sw_agg.cos()
              << "  per-chunk[min=" << sw_min << " max=" << sw_max << "]  max|err|="
              << std::scientific << std::setprecision(4) << sw_maxerr << std::defaultfloat << "\n"
              << "[ffn-llama] peak mem=" << std::fixed << std::setprecision(2) << peak_gib
              << " GiB  run=" << std::setprecision(1) << run_s << " s  (chunk_k=" << K << ")\n"
              << std::defaultfloat
              << "=============================================\n";

    const bool cos_ok    = std::isfinite(agg_cos) && agg_cos >= kCosThreshold;
    const bool finite_ok = finite;
    const bool max_ok    = std::isfinite(max_abs) && max_abs < kMaxAbsGuard;
    const bool level_ok  = (l_out == kTargetOutL);
    const bool pass = cos_ok && finite_ok && max_ok && level_ok;

    std::cout << "[ffn-llama] GATE: aggcos≥0.999=" << (cos_ok ? "Y" : "N")
              << "  finite=" << (finite_ok ? "Y" : "N")
              << "  |max|<100=" << (max_ok ? "Y" : "N")
              << "  L_out==" << kTargetOutL << "=" << (level_ok ? "Y" : "N")
              << "  swiglu-cos≥0.999=" << (sw_agg.cos() >= kSwigluCosThresh ? "Y" : "N")
              << "  → " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

}  // namespace obelisk

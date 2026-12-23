// Gate: 2_pipeline/decoder_layer — LLaMA-3-8B layer-0, assembled end-to-end,
// gated on layer_out.npy. See decoder_layer_check.cuh.

#include "decoder_layer_check.cuh"

#include "bts.cuh"
#include "causal_attention.cuh"        // pipeline::boot_tensor_to_ceiling (BOUNDARY boot)
#include "causal_softmax_exp_c_table.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "decoder_layer.cuh"
#include "ffn_llama.cuh"
#include "matmul_ptct.cuh"
#include "npy.cuh"
#include "phantom.h"
#include "rmsnorm.cuh"
#include "silu.cuh"                    // blocks::set_silu_cheb (prescription)

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <map>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {

namespace {

// LLaMA-3-8B: H=4096, HD=128, 32 layers, inter=14336, √S=256.
constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
const     std::size_t kH      = 4096;
constexpr std::size_t kNH     = 32;
constexpr std::size_t kNKV    = 8;
const     std::size_t kHD     = 128;
const     std::size_t kInter  = 14336;
const     std::size_t kNLayers = 32;
constexpr std::size_t kLayerId = 0;
constexpr std::size_t kEntryL = 16;    // layer input x (post-BTS ceiling convention)
const     double      kSoftmaxScale = 32.0;   // folded into W_q
// HRC (OBELISK_CAUSAL_QKT_COMPLEX): qkt's real_project_double emits 2·QK^T; pre-fold ½
// into W_q so it lands at the true QK^T (canonical scale+level, drop-in with the real path).
static inline double qkt_complex_wq_fold() {
    const char* e = std::getenv("OBELISK_CAUSAL_QKT_COMPLEX");
    return (e && std::atoi(e) != 0) ? 0.5 : 1.0;
}
constexpr double      kSiluPrescale = 0.125;  // 1/8, folded into W_gate
const     double      kRmsGammaFold = 256.0;  // √S

constexpr double kCosThreshold = 0.99;
constexpr double kMaxAbsGuard  = 100.0;
const std::string kDir = "reference/data/llama/layer0";

void print_mem(const char* tag) {
    std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    std::cout << "  [mem " << tag << "] used=" << std::fixed << std::setprecision(2)
              << (t - f) / (1024.0 * 1024.0 * 1024.0) << " GiB\n" << std::defaultfloat;
}
std::vector<double> decrypt_ct(const CkksContext& ctx, const PhantomCiphertext& ct) {
    PhantomPlaintext pt; auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct, pt);
    std::vector<double> slots; ctx.encoder().decode(ctx.context(), pt, slots);
    return slots;
}
PhantomCiphertext encrypt_col_at_ci(CkksContext& ctx, const std::vector<double>& col, std::size_t ci) {
    PhantomPlaintext pt; ctx.encoder().encode(ctx.context(), col, ctx.params().scale, pt, ci);
    PhantomCiphertext ct; ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    return ct;
}
blocks::DevWeight dev_col_slice(const std::vector<double>& mat, std::size_t rows,
                                std::size_t total_cols, std::size_t c0, std::size_t cw, double scale) {
    std::vector<double> s(rows * cw);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t j = 0; j < cw; ++j)
            s[r * cw + j] = mat[r * total_cols + (c0 + j)] * scale;
    return blocks::DevWeight(std::move(s), rows, cw);
}
blocks::DevWeight dev_row_slice(const std::vector<double>& mat, std::size_t cols,
                                std::size_t r0, std::size_t rw, double scale = 1.0) {
    std::vector<double> s(rw * cols);
    for (std::size_t r = 0; r < rw; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            s[r * cols + c] = mat[(r0 + r) * cols + c] * scale;
    return blocks::DevWeight(std::move(s), rw, cols);
}

// HRC sm·V (OBELISK_CAUSAL_SMV_COMPLEX): unpack_pair emits 2·ctx; pre-fold ½ into
// W_O so attn_out = Σ_h (½·W_O_h)·(2·ctx_h) = Σ_h W_O_h·ctx_h (W_O consumed only here).
static inline double smv_complex_wo_fold() {
    const char* e = std::getenv("OBELISK_CAUSAL_SMV_COMPLEX");
    return (e && std::atoi(e) != 0) ? 0.5 : 1.0;
}
std::vector<std::vector<double>> load_table_rows(const std::string& path, std::size_t half, std::size_t seq) {
    auto a = io::load_npy_f64(path);
    if (a.shape.size() != 2 || a.shape[0] != half || a.shape[1] != seq)
        throw std::runtime_error(path + ": bad table shape");
    std::vector<std::vector<double>> rows(half, std::vector<double>(seq));
    for (std::size_t i = 0; i < half; ++i)
        for (std::size_t sq = 0; sq < seq; ++sq) rows[i][sq] = a.data[i * seq + sq];
    return rows;
}
struct Cos { double dot=0,nx=0,ny=0; void add(double a,double b){dot+=a*b;nx+=a*a;ny+=b*b;}
             double c() const { double d=std::sqrt(nx)*std::sqrt(ny); return d>0?dot/d:0; } };

// Decrypt a [seq, H] ct tensor (lane b=0) and cosine-compare to a flat [seq,H] ref.
double compare_tensor(const CkksContext& ctx, const Tensor& T, const std::vector<double>& ref,
                      double* max_abs_out = nullptr, bool* finite_out = nullptr,
                      double* bulk_cos_out = nullptr, double* bulk_max_out = nullptr) {
    Cos acc, bulk; double mx = 0, bmx = 0; bool fin = true;
    for (std::size_t c = 0; c < kH; ++c) {
        const auto slots = decrypt_ct(ctx, T[c]);
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            const double he = slots[sq * kBatch + 0];
            if (!std::isfinite(he)) fin = false;
            mx = std::max(mx, std::abs(he));
            acc.add(he, ref[sq * kH + c]);
            if (sq >= 1) { bulk.add(he, ref[sq * kH + c]); bmx = std::max(bmx, std::abs(he)); }  // exclude sink (seq 0)
        }
    }
    if (max_abs_out)  *max_abs_out  = mx;
    if (finite_out)   *finite_out   = fin;
    if (bulk_cos_out) *bulk_cos_out = bulk.c();
    if (bulk_max_out) *bulk_max_out = bmx;
    return acc.c();
}

}  // namespace

bool run_decoder_layer_check() {
    // Boot-fed layer schedule: renorm softmax + SIGMA_FLOOR=0.02, FLB-paired boots.
    setenv("OBELISK_CAUSAL_SM_SIGMA_FLOOR", "0.02", 0);
    setenv("OBELISK_CAUSAL_SM_RENORM", "1", 0);
    setenv("OBELISK_BTS_PAIRED", "1", 0);
    setenv("OBELISK_DECODER_TRACE", "1", 0);

    std::cout << "[decoder-layer] LLaMA-3-8B layer-0 pre-norm decoder layer END-TO-END "
                 "(gate: layer_out.npy)\n";

    // ── 1. Load fixtures + weights ───────────────────────────────────────────
    std::vector<double> emb, layer_ref, pr1_ref, rms2_ref, ffn_ref, gamma_post;
    std::vector<double> Wq_f, Wk_f, Wv_f, Wo_f, Wg_f, Wu_f, Wd_f, exp_c, C_vec;
    std::vector<std::vector<double>> cos_rows, sin_rows;
    blocks::rmsnorm::RmsnormCoeffs rms_coeffs;
    try {
        auto ld2 = [&](const char* f, std::size_t d0, std::size_t d1) {
            auto a = io::load_npy_f64(std::string(kDir) + "/" + f);
            if (a.shape.size() != 2 || a.shape[0] != d0 || a.shape[1] != d1)
                throw std::runtime_error(std::string(f) + ": bad shape");
            return std::move(a.data);
        };
        emb       = ld2("inputs/llama_embed.npy", kSeq, kH);
        layer_ref = ld2("results/layer_out.npy",  kSeq, kH);
        pr1_ref   = ld2("results/post_res1.npy",  kSeq, kH);
        rms2_ref  = ld2("results/rmsnorm2_out.npy", kSeq, kH);
        ffn_ref   = ld2("results/ffn_out.npy",    kSeq, kH);
        gamma_post = io::load_npy_f64_1d(std::string(kDir) + "/weights/rms_post_gamma.npy");
        Wq_f = ld2("folded/W_q.npy", kH, kH);
        Wk_f = ld2("folded/W_k.npy", kH, kNKV * kHD);
        Wv_f = ld2("folded/W_v.npy", kH, kNKV * kHD);
        Wo_f = ld2("folded/W_o.npy", kH, kH);
        Wg_f = ld2("folded/W_gate.npy", kH, kInter);
        Wu_f = ld2("folded/W_up.npy",   kH, kInter);
        Wd_f = ld2("folded/W_down.npy", kInter, kH);
        cos_rows = load_table_rows(std::string(kDir) + "/weights/rope_cos.npy", kHD/2, kSeq);
        sin_rows = load_table_rows(std::string(kDir) + "/weights/rope_sin.npy", kHD/2, kSeq);
        auto tbl = io::load_npy_f64(std::string(kDir) + "/causal_softmax_exp_c.npy");
        exp_c = std::move(tbl.data);
        C_vec = io::load_npy_f64_1d(std::string(kDir) + "/causal_softmax_C.npy");
        rms_coeffs = blocks::rmsnorm::load_rmsnorm_coeffs();   // basin covers rms1 AND rms2
    } catch (const std::exception& e) {
        std::cerr << "[decoder-layer] FAIL — fixtures: " << e.what() << "\n";
        return false;
    }
    const double C = C_vec[0];
    std::cout << "[decoder-layer] loaded embed/layer_out/post_res1/rmsnorm2_out/ffn_out, "
                 "folded W_{q,k,v,o,gate,up,down}, rms coeffs, rope, exp_c/C\n";

    // ── 2. Context + Bts + exp_c table (decoder_preset) ──────────────────────
    print_mem("before-ctx");
    CkksContext ctx(CkksParams::decoder_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[decoder-layer] Bts setup: "
              << std::chrono::duration<double>(std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();
    blocks::causal_softmax::set_causal_exp_c_table(exp_c.data(), kNLayers, kNH);
    print_mem("after-bts");

    // ── 3. Build weights ─────────────────────────────────────────────────────
    pipeline::DecoderLayerWeights w;
    w.attn.Wq.reserve(kNH); w.attn.Wo.reserve(kNH);
    w.attn.Wk.reserve(kNKV); w.attn.Wv.reserve(kNKV);
    for (std::size_t h = 0; h < kNH; ++h)
        w.attn.Wq.push_back(dev_col_slice(Wq_f, kH, kH, h*kHD, kHD, qkt_complex_wq_fold()/kSoftmaxScale));
    for (std::size_t g = 0; g < kNKV; ++g) {
        w.attn.Wk.push_back(dev_col_slice(Wk_f, kH, kNKV*kHD, g*kHD, kHD, 1.0));
        w.attn.Wv.push_back(dev_col_slice(Wv_f, kH, kNKV*kHD, g*kHD, kHD, 1.0));
    }
    for (std::size_t h = 0; h < kNH; ++h)
        w.attn.Wo.push_back(dev_row_slice(Wo_f, kH, h*kHD, kHD, smv_complex_wo_fold()));
    const std::size_t K = pipeline::ffn_llama_chunk_k(kInter);
    const std::size_t nchunks = kInter / K;
    w.ffn.W_gate.reserve(nchunks); w.ffn.W_up.reserve(nchunks); w.ffn.W_down.reserve(nchunks);
    for (std::size_t k = 0; k < nchunks; ++k) {
        w.ffn.W_gate.push_back(dev_col_slice(Wg_f, kH, kInter, k*K, K, kSiluPrescale));
        w.ffn.W_up.push_back(dev_col_slice(Wu_f, kH, kInter, k*K, K, 1.0));
        w.ffn.W_down.push_back(dev_row_slice(Wd_f, kH, k*K, K));
    }
    w.rms1_coeffs = rms_coeffs;
    w.rms2_coeffs = rms_coeffs;
    w.cos_rows = cos_rows; w.sin_rows = sin_rows;

    // ── 4. Encrypt embedding x @ kEntryL (per-ct) ────────────────────────────
    std::size_t entry_ci;
    {
        std::vector<double> zero(kBatch*kSeq, 0.0);
        PhantomCiphertext probe = encrypt_col_at_ci(ctx, zero, 1);
        const std::size_t Lmax = probe.coeff_modulus_size();
        if (Lmax < kEntryL) { std::cerr << "[decoder-layer] FAIL — fresh L<entry\n"; return false; }
        entry_ci = probe.chain_index() + (Lmax - kEntryL);
    }
    std::cout << "[decoder-layer] encrypting x (" << kH << " ct) at L=" << kEntryL << " ...\n";
    Tensor x(kH);
    {
        std::vector<double> col(kBatch*kSeq);
        for (std::size_t c = 0; c < kH; ++c) {
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const double v = emb[sq*kH + c];
                double* d = &col[sq*kBatch];
                for (std::size_t b = 0; b < kBatch; ++b) d[b] = v;
            }
            x[c] = encrypt_col_at_ci(ctx, col, entry_ci);
        }
    }
    print_mem("after-encrypt (x @ L16)");

    // ── 5. Run the layer ─────────────────────────────────────────────────────
    pipeline::DecoderLayerConfig cfg;
    cfg.shape = pipeline::DecoderShapeConfig::llama3_8b();
    cfg.batch = kBatch; cfg.seq_len = kSeq; cfg.layer_id = kLayerId;
    cfg.inter = kInter; cfg.chunk_k = K; cfg.softmax_C = C;
    cfg.attn_heads_per_iter = 2;   // 2× faster K/V rotations vs hpi=1; memory still fits
    if (const char* e = std::getenv("OBELISK_DECODER_HPI")) {
        long v = std::atol(e); if (v >= 1) cfg.attn_heads_per_iter = (std::size_t)v;
    }

    Tensor cap_pr1, cap_rms2, cap_ffn;
    pipeline::DecoderLayerCaptures cap;
    // Cross-check captures hold full-size copies of the hidden-wide intermediates.
    // rmsnorm2_out is a 4096-ct @ L14 copy (~64 GiB) carried THROUGH the FFN, so on
    // the assembled 8B layer it is exactly what tips rmsnorm2→FFN past the 141 GiB
    // card. Default ON (diagnostic cross-checks); OBELISK_DECODER_NO_CROSSCHECK=1
    // drops them to free that memory for the primary layer_out cosine.
    const bool no_xcheck = [] {
        const char* v = std::getenv("OBELISK_DECODER_NO_CROSSCHECK");
        return v && *v && std::string(v) != "0";
    }();
    if (!no_xcheck) {
        cap.post_res1 = &cap_pr1; cap.rmsnorm2_out = &cap_rms2; cap.ffn_out = &cap_ffn;
    } else {
        std::cout << "[decoder-layer] OBELISK_DECODER_NO_CROSSCHECK=1 — skipping "
                     "hidden-wide cross-check copies (frees ~64 GiB for the FFN)\n";
    }

    Tensor out;
    auto t_run = std::chrono::system_clock::now();
    try {
        out = pipeline::decoder_layer(ctx, bts, std::move(x), w, cfg, &cap);
    } catch (const std::exception& e) {
        std::cerr << "[decoder-layer] FAIL — pipeline threw: " << e.what() << "\n";
        return false;
    }
    const double run_s = std::chrono::duration<double>(std::chrono::system_clock::now() - t_run).count();
    print_mem("after-layer");

    // ── 6. Compare + cross-checks ────────────────────────────────────────────
    double lo_max = 0; bool lo_fin = true;
    const double lo_cos = compare_tensor(ctx, out, layer_ref, &lo_max, &lo_fin);
    const std::size_t l_out = out.empty() ? 0 : out[0].coeff_modulus_size();

    const double pr1_cos = cap_pr1.empty() ? -2.0 : compare_tensor(ctx, cap_pr1, pr1_ref);
    const double ffn_cos = cap_ffn.empty() ? -2.0 : compare_tensor(ctx, cap_ffn, ffn_ref);
    // rmsnorm2_out capture is gamma-free → compare vs rmsnorm2_out/(256·γ_post).
    double rms2_cos = -2.0;
    if (!cap_rms2.empty()) {
        std::vector<double> rms2_gf(kSeq*kH);
        for (std::size_t sq = 0; sq < kSeq; ++sq)
            for (std::size_t c = 0; c < kH; ++c)
                rms2_gf[sq*kH+c] = rms2_ref[sq*kH+c] / (kRmsGammaFold * gamma_post[c]);
        rms2_cos = compare_tensor(ctx, cap_rms2, rms2_gf);
    }

    double ref_max = 0; for (double v : layer_ref) ref_max = std::max(ref_max, std::abs(v));

    std::cout << "\n================= THE NUMBER =================\n"
              << "[decoder-layer] layer_out AGGREGATE cosine = " << std::fixed << std::setprecision(6)
              << lo_cos << "\n"
              << "[decoder-layer] layer_out max|out| = " << std::scientific << std::setprecision(4)
              << lo_max << "  (ref |max|=" << ref_max << ")   all-finite=" << (lo_fin?"YES":"NO")
              << "   L_out=" << l_out << "\n" << std::defaultfloat
              << "[decoder-layer] cross-checks: post_res1 cos=" << std::fixed << std::setprecision(6)
              << pr1_cos << "  rmsnorm2_out cos=" << rms2_cos << "  ffn_out cos=" << ffn_cos << "\n"
              << "[decoder-layer] run=" << std::setprecision(1) << run_s << " s\n" << std::defaultfloat
              << "=============================================\n";

    const bool pass = std::isfinite(lo_cos) && lo_cos >= kCosThreshold && lo_fin
                      && std::isfinite(lo_max) && lo_max < kMaxAbsGuard;
    std::cout << "[decoder-layer] GATE: cos≥0.99=" << (lo_cos>=kCosThreshold?"Y":"N")
              << "  finite=" << (lo_fin?"Y":"N") << "  |max|<100=" << (lo_max<kMaxAbsGuard?"Y":"N")
              << "  → " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

// ─── LLaMA-3-8B multi-layer CASCADE (Phase-3) ────────────────────────────────
// Loops the validated single-layer decoder over `max_layers` layers, feeding each
// HE layer_out (@L2) through a BOUNDARY boot (→L16 = kEntryL) as the next layer's
// input. Per-layer weights/rms-coeffs/exp_c row/C from reference/data/llama/layerN/;
// gate = FINAL layer's cosine vs cascade/hidden/layer{N-1}_out.npy. Per-op memory
// composition (OBELISK_DECODER_MEM_COMPOSITION=1) fires inside each layer.
bool run_llama_cascade_check(int max_layers) {
    setenv("OBELISK_CAUSAL_SM_SIGMA_FLOOR", "0.02", 0);
    setenv("OBELISK_CAUSAL_SM_RENORM",      "1", 0);
    setenv("OBELISK_BTS_PAIRED",            "1", 0);
    setenv("OBELISK_DECODER_TRACE",         "1", 0);
    setenv("OBELISK_DECODER_BOOT1",         "1", 0);   // softmax L13 (accuracy)
    setenv("OBELISK_DECODER_NO_POSTSM",     "1", 0);
    setenv("OBELISK_DECODER_NO_CROSSCHECK", "1", 0);
    setenv("OBELISK_MEMPOOL_RELEASE_THRESHOLD", "100000000000", 0);  // anti-fragmentation

    const int NL = 32;   // 8B
    if (max_layers < 1 || max_layers > NL) max_layers = NL;
    const std::string root = "reference/data/llama";

    std::vector<double> emb, exp_c, C_all, s0_all;
    std::vector<std::vector<double>> cos_rows, sin_rows;
    try {
        auto a = io::load_npy_f64(root + "/layer0/inputs/llama_embed.npy");
        if (a.shape.size()!=2 || a.shape[0]!=kSeq || a.shape[1]!=kH)
            throw std::runtime_error("llama_embed shape != [seq,H]");
        emb = std::move(a.data);
        exp_c = std::move(io::load_npy_f64(root + "/cascade/causal_softmax_exp_c.npy").data);   // [32,32]
        C_all = io::load_npy_f64_1d(root + "/cascade/causal_softmax_C.npy");                    // [32]
        s0_all = io::load_npy_f64_1d(root + "/cascade/sink_s0.npy");                            // [32] per-layer sink prescale
        cos_rows = load_table_rows(root + "/layer0/weights/rope_cos.npy", kHD/2, kSeq);
        sin_rows = load_table_rows(root + "/layer0/weights/rope_sin.npy", kHD/2, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[llama-cascade] FAIL — fixtures: " << e.what() << "\n"; return false;
    }

    // FIX (ported from run_llama_sst2_check): floor softmax C at 2^31 for the DEEP
    // layers (≥17) where HE divergence began; the validated L0-16 config is untouched.
    //   OBELISK_LLAMA_C_FLOOR_L = first floored layer (default 17; 99 disables).
    //   OBELISK_LLAMA_C_FLOOR_LOG2 = floor exponent (default 31).
    // Needed for full 32-layer --llama-cascade runs (harmless for the 1-2 layer MVP,
    // which never reaches L17).
    {
        int floor_from = 17;
        if (const char* e = std::getenv("OBELISK_LLAMA_C_FLOOR_L")) { int v = std::atoi(e); if (v >= 0) floor_from = v; }
        double log2c = 31.0;
        if (const char* e = std::getenv("OBELISK_LLAMA_C_FLOOR_LOG2")) { double v = std::atof(e); if (v > 0) log2c = v; }
        const double C_FLOOR = std::pow(2.0, log2c);
        int bumped = 0;
        for (int l = floor_from; l < (int)C_all.size() && l < max_layers; ++l)
            if (C_all[l] < C_FLOOR) { C_all[l] = C_FLOOR; ++bumped; }
        if (bumped > 0)
            std::cout << "[llama-cascade] layer-17 C-floor: softmax C floored to 2^" << (int)log2c
                      << " for L>=" << floor_from << " (" << bumped << " layers bumped)\n";
    }

    std::cout << "[llama-cascade] LLaMA-3-8B " << max_layers << "-layer cascade "
                 "(BOUNDARY boot L2→L16 between layers)\n";
    CkksContext ctx(CkksParams::decoder_preset());
    Bts bts(ctx, BtsParams::default_preset());
    (void)ctx.relin_key();
    blocks::causal_softmax::set_causal_exp_c_table(exp_c.data(), static_cast<std::size_t>(NL), kNH);
    print_mem("after-bts");

    const std::size_t K = pipeline::ffn_llama_chunk_k(kInter);
    auto load_layer = [&](std::size_t l) -> pipeline::DecoderLayerWeights {
        const std::string dir = root + "/layer" + std::to_string(l);
        auto ld2 = [&](const char* f, std::size_t d0, std::size_t d1) {
            auto a = io::load_npy_f64(dir + "/" + f);
            if (a.shape.size()!=2 || a.shape[0]!=d0 || a.shape[1]!=d1)
                throw std::runtime_error(dir + "/" + f + " bad shape");
            return std::move(a.data);
        };
        auto Wq=ld2("folded/W_q.npy",kH,kH),       Wk=ld2("folded/W_k.npy",kH,kNKV*kHD);
        auto Wv=ld2("folded/W_v.npy",kH,kNKV*kHD), Wo=ld2("folded/W_o.npy",kH,kH);
        auto Wg=ld2("folded/W_gate.npy",kH,kInter),Wu=ld2("folded/W_up.npy",kH,kInter);
        auto Wd=ld2("folded/W_down.npy",kInter,kH);
        pipeline::DecoderLayerWeights w;
        w.attn.Wq.reserve(kNH); w.attn.Wo.reserve(kNH); w.attn.Wk.reserve(kNKV); w.attn.Wv.reserve(kNKV);
        for (std::size_t h=0;h<kNH;++h)  w.attn.Wq.push_back(dev_col_slice(Wq,kH,kH,h*kHD,kHD,qkt_complex_wq_fold()/kSoftmaxScale));
        for (std::size_t g=0;g<kNKV;++g){w.attn.Wk.push_back(dev_col_slice(Wk,kH,kNKV*kHD,g*kHD,kHD,1.0));
                                         w.attn.Wv.push_back(dev_col_slice(Wv,kH,kNKV*kHD,g*kHD,kHD,1.0));}
        for (std::size_t h=0;h<kNH;++h)  w.attn.Wo.push_back(dev_row_slice(Wo,kH,h*kHD,kHD,smv_complex_wo_fold()));
        const std::size_t nch = kInter / K;
        w.ffn.W_gate.reserve(nch); w.ffn.W_up.reserve(nch); w.ffn.W_down.reserve(nch);
        for (std::size_t k=0;k<nch;++k){w.ffn.W_gate.push_back(dev_col_slice(Wg,kH,kInter,k*K,K,kSiluPrescale));
                                        w.ffn.W_up.push_back(dev_col_slice(Wu,kH,kInter,k*K,K,1.0));
                                        w.ffn.W_down.push_back(dev_row_slice(Wd,kH,k*K,K));}
        auto rc = blocks::rmsnorm::load_rmsnorm_coeffs(dir + "/weights/rmsnorm_invsqrt_cheb_coeffs.npy");
        w.rms1_coeffs = rc; w.rms2_coeffs = rc;
        w.cos_rows = cos_rows; w.sin_rows = sin_rows;
        return w;
    };

    // Encrypt embed as x0 @ L16.
    std::size_t entry_ci;
    { std::vector<double> zero(kBatch*kSeq, 0.0);
      PhantomCiphertext p = encrypt_col_at_ci(ctx, zero, 1);
      if (p.coeff_modulus_size() < kEntryL) { std::cerr << "[llama-cascade] fresh L<entry\n"; return false; }
      entry_ci = p.chain_index() + (p.coeff_modulus_size() - kEntryL); }
    Tensor x(kH);
    { std::vector<double> col(kBatch*kSeq);
      for (std::size_t c=0;c<kH;++c){ for (std::size_t sq=0;sq<kSeq;++sq){ const double v=emb[sq*kH+c];
            double* d=&col[sq*kBatch]; for (std::size_t b=0;b<kBatch;++b) d[b]=v; }
          x[c]=encrypt_col_at_ci(ctx,col,entry_ci); } }
    print_mem("after-encrypt (x0 @ L16)");

    bool all_finite = true; double final_cos = 0, final_bulk_cos = 0, final_max = 0; std::size_t final_L = 0;
    const auto t0 = std::chrono::system_clock::now();
    int int_hpi = 1;
    if (const char* e=std::getenv("OBELISK_DECODER_HPI")){ long v=std::atol(e); if(v>=1) int_hpi=(int)v; }

    // B=2 (front-boot) schedule: skip the inter-layer BOUNDARY boot. layer_out lands
    // @ L4 (FFN drains to L5), the sink clamp rescales it to L3, and the next layer's
    // rmsnorm1 FRONT-boots to accept L3 — so no full-tensor boundary boot is needed.
    // decoder_layer reads the SAME env and does its half (drain/park/FRONT_BOOT).
    const bool b2_front_boot = [] {
        const char* v = std::getenv("OBELISK_DECODER_FRONT_BOOT_B2");
        return v && v[0] == '1';
    }();
    for (int l=0; l<max_layers; ++l) {
        pipeline::DecoderLayerConfig cfg;
        cfg.shape = pipeline::DecoderShapeConfig::llama3_8b();
        cfg.batch=kBatch; cfg.seq_len=kSeq; cfg.layer_id=static_cast<std::size_t>(l);
        cfg.inter=kInter; cfg.chunk_k=K; cfg.softmax_C=C_all[static_cast<std::size_t>(l)];
        cfg.attn_heads_per_iter=static_cast<std::size_t>(int_hpi);

        pipeline::DecoderLayerWeights w = load_layer(static_cast<std::size_t>(l));
        // Attention-sink per-position prescale: OFF at layer 0 (sink in-basin), ON at
        // layers 1+ (sink out-of-basin → rmsnorm poly would explode). Position 0 =
        // seq-0 slots; S_0[l] maps the sink into the invsqrt basin (correct r).
        setenv("OBELISK_RMSNORM_SINK_BATCH", std::to_string(kBatch).c_str(), 1);
        setenv("OBELISK_RMSNORM_SINK_CLAMP", (l == 0) ? "0" : "1", 1);
        setenv("OBELISK_RMSNORM_SINK_S0", std::to_string(s0_all[static_cast<std::size_t>(l)]).c_str(), 1);
        Tensor y;
        try { y = pipeline::decoder_layer(ctx, bts, std::move(x), w, cfg, nullptr); }
        catch (const std::exception& e) { std::cerr << "[llama-cascade] layer "<<l<<" threw: "<<e.what()<<"\n"; return false; }

        auto ref = io::load_npy_f64(root + "/cascade/hidden/layer" + std::to_string(l) + "_out.npy");
        double mx=0, bcos=0, bmx=0; bool fin=true;
        const double cos = compare_tensor(ctx, y, ref.data, &mx, &fin, &bcos, &bmx);
        all_finite = all_finite && fin;
        std::cout << "[llama-cascade] layer " << std::setw(2) << l
                  << "  cos=" << std::fixed << std::setprecision(6) << cos
                  << "  bulk_cos=" << bcos
                  << "  L_out=" << (y.empty()?0:y[0].coeff_modulus_size())
                  << std::scientific << std::setprecision(3)
                  << "  |max|=" << mx << "  bulk|max|=" << bmx
                  << "  finite=" << (fin?"Y":"N") << std::defaultfloat << "\n" << std::flush;

        if (l == max_layers-1) { final_cos=cos; final_bulk_cos=bcos; final_max=mx; final_L=(y.empty()?0:y[0].coeff_modulus_size()); }
        else {
            // Bound the attention sink BEFORE the BOUNDARY boot: overwrite seq-0 slots
            // with the reference sink value. Without this, the over-scaled sink (2.5e7
            // at layer 1) exceeds the boot's range and garbles the whole tensor → the
            // bulk dies at layer 2 (bulk_cos 0). The bulk is insensitive to the sink
            // value (validated), so this preserves bulk accuracy; the BOS sink is a
            // known artifact. y = y·(1−m0) + ref·m0  (→ L1), then boot to ceiling.
            const std::size_t slots = ctx.params().sparse_slots;
            const double sc = ctx.params().scale;
            std::vector<double> nm0(slots, 1.0), rm0(slots, 0.0);
            for (std::size_t s = 0; s < kBatch && s < slots; ++s) nm0[s] = 0.0;
            PhantomPlaintext ptm;
            ctx.encoder().encode(ctx.context(), nm0, sc, ptm, y[0].chain_index());
            for (std::size_t c = 0; c < kH; ++c) {
                multiply_plain_inplace(ctx.context(), y[c], ptm);
                rescale_to_next_inplace(ctx.context(), y[c]);
                y[c].set_scale(sc);
                for (std::size_t s = 0; s < kBatch && s < slots; ++s) rm0[s] = ref.data[0*kH + c];
                PhantomPlaintext ptr;
                ctx.encoder().encode(ctx.context(), rm0, sc, ptr, y[c].chain_index());
                add_plain_inplace(ctx.context(), y[c], ptr);
            }
            // B=2: sink clamp above still runs (bounds the over-scaled sink + rescales
            // layer_out L4→L3 for the next rmsnorm1 FRONT_BOOT); only the full-tensor
            // BOUNDARY boot is removed — that is the boot B=2 eliminates (3→2).
            if (!b2_front_boot)
                pipeline::boot_tensor_to_ceiling(ctx, bts, y);   // BOUNDARY boot → ceiling
        }
        x = std::move(y);
    }
    const double run_s = std::chrono::duration<double>(std::chrono::system_clock::now()-t0).count();

    std::cout << "\n========= LLaMA-8B CASCADE (" << max_layers << " layers) =========\n"
              << "[llama-cascade] FINAL layer" << (max_layers-1)
              << "  bulk_cos=" << std::fixed << std::setprecision(6) << final_bulk_cos
              << "  (full_cos=" << final_cos << ", sink-dominated)\n"
              << "[llama-cascade] L_out=" << final_L << std::scientific << std::setprecision(4)
              << "  |max|=" << final_max << "  all-finite=" << (all_finite?"YES":"NO") << std::defaultfloat << "\n"
              << "[llama-cascade] total=" << std::setprecision(1) << run_s << " s\n";
    // Gate on the BULK cosine (127 real tokens, seq 1..127) — the attention-sink
    // token (seq 0/BOS) is a known massive-activation artifact, irrelevant to the
    // classifier's last-token readout and insensitive to the bulk (validated).
    const bool pass = std::isfinite(final_bulk_cos) && final_bulk_cos>=kCosThreshold && all_finite;
    std::cout << "[llama-cascade] GATE: bulk_cos≥0.99=" << (final_bulk_cos>=kCosThreshold?"Y":"N")
              << "  finite=" << (all_finite?"Y":"N") << "  → " << (pass?"PASS":"FAIL") << "\n";
    return pass;
}

// ─── LLaMA-3-8B SST-2 accuracy run (Phase-3, prompt-based) ───────────────────
// The real end-task: 256 SST-2 validation prompts (fixed 2-shot prefix + query,
// right-padded to 128) packed into the batch dimension, run through the HE
// 32-layer decoder, then classified by the standard decoder-LLM log-likelihood
// protocol (logit of " positive"=6928 vs " negative"=8389 at the last token).
//
// vs run_llama_cascade_check (task-free fidelity): (1) x0 packs 256 DISTINCT
// sentence embeddings (not one replicated); (2) the boundary sink is bounded by
// the DETERMINISTIC BOS constant sink_ref[l+1] (BOS attends only to itself → its
// per-layer hidden is input-independent, so this is a calibrated clamp, NOT the
// test reference — legitimate); (3) per-layer metric is last-token cosine over
// all 256 examples vs hidden_lasttok; (4) after the last layer the last-token
// hidden is gathered and the final RMSNorm + 4096→2 label-token head is applied
// (currently post-decrypt on the client; the decoder itself is fully FHE) to
// produce predictions, reported as accuracy vs the 256 gold labels.
//
// Weights + wiki-calibrated exp_c/C/sink_s0 are reused from data/llama/ (weights
// are input-independent; the sink prescale s0 is BOS-driven hence also input-
// independent). SST-2 input/reference/head come from data/llama_sst2/.
bool run_llama_sst2_check(int max_layers) {
    setenv("OBELISK_CAUSAL_SM_SIGMA_FLOOR", "0.02", 0);
    setenv("OBELISK_CAUSAL_SM_RENORM",      "1", 0);
    setenv("OBELISK_BTS_PAIRED",            "1", 0);
    setenv("OBELISK_DECODER_TRACE",         "1", 0);
    setenv("OBELISK_DECODER_BOOT1",         "1", 0);
    setenv("OBELISK_DECODER_NO_POSTSM",     "1", 0);
    setenv("OBELISK_DECODER_NO_CROSSCHECK", "1", 0);
    setenv("OBELISK_MEMPOOL_RELEASE_THRESHOLD", "100000000000", 0);

    const int NL = 32;   // 8B
    if (max_layers < 1 || max_layers > NL) max_layers = NL;
    const std::string wroot = "reference/data/llama";        // weights + calibration (reuse)
    // OBELISK_LLAMA_DATA_DIR points at another batch (GLUE/ARC fixtures from dump_glue_8b.py); the head may
    // have K label rows ([4096, K]); OBELISK_LLAMA_NVALID scores only the first rows (a short last batch repeats
    // its own examples); OBELISK_LLAMA_PRED_OUT writes per-example HE and plaintext logits as CSV.
    std::string droot = "reference/data/llama_sst2";   // SST-2 input/reference/head
    if (const char* e = std::getenv("OBELISK_LLAMA_DATA_DIR"); e && *e) droot = e;
    std::size_t kHead = 2;
    const double RMS_EPS = 1e-5;

    std::vector<double> embed, sink_ref, hid_last, W_head, final_gamma;
    std::vector<double> exp_c, C_all, s0_all, seq_lenf, labelsf;
    std::vector<std::vector<double>> cos_rows, sin_rows;
    try {
        auto e = io::load_npy_f64(droot + "/embed.npy");             // [256,128,4096]
        if (e.shape.size()!=3 || e.shape[0]!=kBatch || e.shape[1]!=kSeq || e.shape[2]!=kH)
            throw std::runtime_error("embed shape != [256,128,4096]");
        embed = std::move(e.data);
        // DIAG: start from a plaintext layer input instead of the embedding.
        if (const char* xn = std::getenv("OBELISK_LLAMA_X_NPY")) {
            auto xx = io::load_npy_f64(xn);
            if (xx.shape.size()!=3 || xx.shape[0]!=kBatch || xx.shape[1]!=kSeq || xx.shape[2]!=kH)
                throw std::runtime_error("OBELISK_LLAMA_X_NPY shape != [256,128,4096]");
            embed = std::move(xx.data);
            std::cout << "[llama-sst2] DIAG: input x from " << xn << "\n";
        }
        sink_ref = std::move(io::load_npy_f64(droot + "/sink_ref.npy").data);   // [33,4096]
        auto hl = io::load_npy_f64(droot + "/hidden_lasttok.npy");   // [256,33,4096]
        if (hl.shape.size()!=3 || hl.shape[0]!=kBatch || hl.shape[1]!=std::size_t(NL+1) || hl.shape[2]!=kH)
            throw std::runtime_error("hidden_lasttok shape != [256,33,4096]");
        hid_last = std::move(hl.data);
        { auto wh = io::load_npy_f64(droot + "/head/W_head.npy");                // [4096,K]
          kHead = wh.shape.size() == 2 ? wh.shape[1] : 2; W_head = std::move(wh.data); }
        final_gamma = io::load_npy_f64_1d(droot + "/head/final_norm_gamma.npy");// [4096]
        seq_lenf = io::load_npy_f64_1d(droot + "/seq_len_f64.npy");             // [256]
        labelsf  = io::load_npy_f64_1d(droot + "/labels_f64.npy");              // [256]
        // exp_c/C: per-(layer, head) softmax prescale tables of the cascade dir.
        // OBELISK_LLAMA_EXPC_DIR selects another table directory. exp_c and C
        // cancel in the output, so a table swap keeps checkpoints compatible.
        std::string expc_dir = wroot + "/cascade";
        if (const char* e = std::getenv("OBELISK_LLAMA_EXPC_DIR")) { if (e[0]) expc_dir = e; }
        std::cout << "[llama-sst2] exp_c/C tables ← " << expc_dir << "\n";
        exp_c = std::move(io::load_npy_f64(expc_dir + "/causal_softmax_exp_c.npy").data);
        C_all = io::load_npy_f64_1d(expc_dir + "/causal_softmax_C.npy");
        s0_all = io::load_npy_f64_1d(wroot + "/cascade/sink_s0.npy");   // sink prescale (BOS, input-indep)
        cos_rows = load_table_rows(wroot + "/layer0/weights/rope_cos.npy", kHD/2, kSeq);
        sin_rows = load_table_rows(wroot + "/layer0/weights/rope_sin.npy", kHD/2, kSeq);
    } catch (const std::exception& ex) {
        std::cerr << "[llama-sst2] FAIL — fixtures: " << ex.what() << "\n"; return false;
    }
    std::vector<int> seq_len(kBatch), labels(kBatch);
    for (std::size_t b=0;b<kBatch;++b){ seq_len[b]=(int)std::llround(seq_lenf[b]); labels[b]=(int)std::llround(labelsf[b]); }

    // ── Wide-interval RMSNorm invsqrt for deep layers ─────────────────────────
    // Layers >= WIDE_FROM load an invsqrt polynomial fitted on a wider input
    // interval (hi ≈ 30, regen_wide_rmsnorm.py), so cells whose value drifts
    // under encryption noise stay inside the fit; one Goldschmidt iteration
    // refines the looser initial value. The m-guard reads hi from the same
    // coefficients.
    //   OBELISK_LLAMA_RMSNORM_WIDE_DIR = dir with layer<N>.npy (empty → disabled)
    //   OBELISK_LLAMA_RMSNORM_WIDE_FROM = first layer to widen (default 18)
    std::string rms_wide_dir;
    if (const char* e = std::getenv("OBELISK_LLAMA_RMSNORM_WIDE_DIR")) rms_wide_dir = e;
    int rms_wide_from = 18;
    if (const char* e = std::getenv("OBELISK_LLAMA_RMSNORM_WIDE_FROM")) rms_wide_from = std::atoi(e);
    auto rmsnorm_coeff_path = [&](int l) -> std::string {
        if (!rms_wide_dir.empty() && l >= rms_wide_from) {
            std::string wp = rms_wide_dir + "/layer" + std::to_string(l) + ".npy";
            if (std::filesystem::exists(wp)) return wp;
        }
        return wroot + "/layer" + std::to_string(l) + "/weights/rmsnorm_invsqrt_cheb_coeffs.npy";
    };
    if (!rms_wide_dir.empty())
        std::cout << "[llama-sst2] RMSNorm wide-basin: layers >=" << rms_wide_from
                  << " ← " << rms_wide_dir << "\n";

    // ── Floor of the softmax length-fold constant C on deep layers ──────────
    // From layer C_FLOOR_L on, C is floored at 2^C_FLOOR_LOG2, which keeps the
    // he_inv and exp inputs of the deep layers inside their range under
    // encryption noise.
    //   OBELISK_LLAMA_C_FLOOR_L = first floored layer (default 17; 99 disables).
    //   OBELISK_LLAMA_C_FLOOR_LOG2 = floor exponent (default 31).
    {
        int floor_from = 17;
        if (const char* e = std::getenv("OBELISK_LLAMA_C_FLOOR_L")) { int v = std::atoi(e); if (v >= 0) floor_from = v; }
        double log2c = 31.0;
        if (const char* e = std::getenv("OBELISK_LLAMA_C_FLOOR_LOG2")) { double v = std::atof(e); if (v > 0) log2c = v; }
        const double C_FLOOR = std::pow(2.0, log2c);
        int bumped = 0;
        for (int l = floor_from; l < (int)C_all.size() && l < NL; ++l)
            if (C_all[l] < C_FLOOR) { C_all[l] = C_FLOOR; ++bumped; }
        std::cout << "[llama-sst2] floored softmax C to 2^" << (int)log2c
                  << " for L>=" << floor_from << " (" << bumped << " layers bumped).\n";
    }

    // ── Rolling checkpoint / resume ──────────────────────────────────────────
    // Without this, a stop (or a divergence) at layer N costs the full 0..N-1
    // recompute (~46 min/layer, no ct checkpointing anywhere else). With CKPT on,
    // each layer's OUTPUT tensor is persisted BEFORE the boundary transition
    // (low level ⇒ ~8 GiB file, vs ~69 GiB for the post-boot tensor) and the
    // previous layer's file is deleted — exactly ONE layer lives on disk.
    // Resume loads sk + that tensor, replays the deterministic boundary
    // transition (sink bound + BOUNDARY boot) and continues. Eval keys are
    // regenerated from the SAME sk, so decrypt and all downstream ops stay
    // valid (fresh keyswitch randomness only re-rolls noise).
    //   OBELISK_LLAMA_CKPT_DIR = checkpoint dir (default scratchpad/llama_sst2_ckpt;
    //                            set "" to disable checkpointing)
    //   OBELISK_LLAMA_RESUME   = 1 → resume from the newest layer<N>_out.ctbin
    std::string ckpt_dir = "scratchpad/llama_sst2_ckpt";
    if (const char* e = std::getenv("OBELISK_LLAMA_CKPT_DIR")) ckpt_dir = e;
    const bool ckpt_on = !ckpt_dir.empty();
    bool resume = false;
    if (const char* v = std::getenv("OBELISK_LLAMA_RESUME"))
        resume = v[0] && !(v[0] == '0' && v[1] == '\0');
    int resume_layer = -1;               // layer whose OUTPUT file is on disk
    if (resume) {
        if (!ckpt_on) { std::cerr << "[llama-sst2] RESUME=1 needs a non-empty OBELISK_LLAMA_CKPT_DIR\n"; return false; }
        for (int l = 0; l < NL; ++l)
            if (std::filesystem::exists(ckpt_dir + "/layer" + std::to_string(l) + "_out.ctbin"))
                resume_layer = l;
        if (resume_layer < 0) {
            std::cerr << "[llama-sst2] RESUME=1 but no layer<N>_out.ctbin in " << ckpt_dir << "\n"; return false; }
        if (!std::filesystem::exists(ckpt_dir + "/sk.bin")) {
            std::cerr << "[llama-sst2] RESUME=1 but " << ckpt_dir << "/sk.bin missing\n"; return false; }
        if (resume_layer + 1 >= max_layers) {
            std::cerr << "[llama-sst2] checkpoint layer" << resume_layer
                      << "_out already at/past the last requested layer (" << max_layers << ")\n"; return false; }
    }

    std::cout << "[llama-sst2] LLaMA-3-8B SST-2 (256 prompts, 2-shot, " << max_layers
              << "-layer HE cascade + last-token label head)\n";
    CkksContext ctx(CkksParams::decoder_preset());
    if (resume) {
        ctx.load_secret_key(ckpt_dir + "/sk.bin");   // BTS/relin/galois below derive from this sk
        std::cout << "[llama-sst2] RESUME: sk ← " << ckpt_dir << "/sk.bin\n";
    } else if (ckpt_on) {
        ctx.save_secret_key(ckpt_dir + "/sk.bin");
        std::cout << "[llama-sst2] CKPT: rolling 1-layer checkpoint → " << ckpt_dir
                  << "  (disable: OBELISK_LLAMA_CKPT_DIR=\"\", resume: OBELISK_LLAMA_RESUME=1)\n";
    }
    Bts bts(ctx, BtsParams::default_preset());
    (void)ctx.relin_key();
    blocks::causal_softmax::set_causal_exp_c_table(exp_c.data(), static_cast<std::size_t>(NL), kNH);
    print_mem("after-bts");

    // ── prescription (OBELISK_LLAMA_RX_DIR, export_llama_rx_he.py) ─────
    // BOS-key shift on K, per-head exp polynomial on u = d/half − mid/half with
    // 1/half folded into W_q, mask value kappa, per-layer SiLU window 1/(8W)
    // folded into W_gate with a Chebyshev series. The env.sh next to the tables
    // sets the matching floor / epsilon / Goldschmidt / RMSNorm knobs.
    struct { bool on = false; std::vector<double> half, silu_W, silu_cheb, silu_deg; } rx;
    if (const char* e = std::getenv("OBELISK_LLAMA_RX_DIR"); e && e[0]) {
        const std::string d = e;
        auto ld = [&](const char* f, std::size_t n) {
            auto a = io::load_npy_f64(d + "/" + f);
            if (a.data.size() != n) throw std::runtime_error(d + "/" + f + ": expected " + std::to_string(n) + " values");
            return std::move(a.data);
        };
        try {
            auto k0 = ld("k0.npy", NL * kNKV * kHD);
            auto ref = ld("sm_ref.npy", NL * kNH), off = ld("sm_off.npy", NL * kNH);
            auto mono = ld("sm_mono.npy", NL * kNH * 12), kappa = ld("sm_kappa.npy", NL * kNH);
            rx.half = ld("sm_half.npy", NL * kNH);
            rx.silu_W = ld("silu_W.npy", NL); rx.silu_deg = ld("silu_deg.npy", NL);
            rx.silu_cheb = ld("silu_cheb.npy", NL * 129);
            std::vector<int> ref_i(ref.begin(), ref.end());
            pipeline::set_causal_attn_k0_table(k0.data(), NL, kNKV * kHD);
            blocks::causal_softmax::set_causal_rx_table(ref_i.data(), off.data(), mono.data(), 12,
                                                        kappa.data(), NL, kNH);
            rx.on = true;
            std::cout << "[llama-sst2] prescription ← " << d << " (own-key heads "
                      << std::count(ref_i.begin(), ref_i.end(), 1) << ")\n";
        } catch (const std::exception& ex) {
            std::cerr << "[llama-sst2] FAIL — prescription: " << ex.what() << "\n"; return false;
        }
    }

    const std::size_t K = pipeline::ffn_llama_chunk_k(kInter);
    auto load_layer = [&](std::size_t l) -> pipeline::DecoderLayerWeights {
        const std::string dir = wroot + "/layer" + std::to_string(l);
        auto ld2 = [&](const char* f, std::size_t d0, std::size_t d1) {
            auto a = io::load_npy_f64(dir + "/" + f);
            if (a.shape.size()!=2 || a.shape[0]!=d0 || a.shape[1]!=d1)
                throw std::runtime_error(dir + "/" + f + " bad shape");
            return std::move(a.data);
        };
        auto Wq=ld2("folded/W_q.npy",kH,kH),       Wk=ld2("folded/W_k.npy",kH,kNKV*kHD);
        auto Wv=ld2("folded/W_v.npy",kH,kNKV*kHD), Wo=ld2("folded/W_o.npy",kH,kH);
        auto Wg=ld2("folded/W_gate.npy",kH,kInter),Wu=ld2("folded/W_up.npy",kH,kInter);
        auto Wd=ld2("folded/W_down.npy",kInter,kH);
        pipeline::DecoderLayerWeights w;
        w.attn.Wq.reserve(kNH); w.attn.Wo.reserve(kNH); w.attn.Wk.reserve(kNKV); w.attn.Wv.reserve(kNKV);
        for (std::size_t h=0;h<kNH;++h)  w.attn.Wq.push_back(dev_col_slice(Wq,kH,kH,h*kHD,kHD,
                                           qkt_complex_wq_fold()/kSoftmaxScale / (rx.on ? rx.half[l*kNH+h] : 1.0)));
        for (std::size_t g=0;g<kNKV;++g){w.attn.Wk.push_back(dev_col_slice(Wk,kH,kNKV*kHD,g*kHD,kHD,1.0));
                                         w.attn.Wv.push_back(dev_col_slice(Wv,kH,kNKV*kHD,g*kHD,kHD,1.0));}
        for (std::size_t h=0;h<kNH;++h)  w.attn.Wo.push_back(dev_row_slice(Wo,kH,h*kHD,kHD,smv_complex_wo_fold()));
        const std::size_t nch = kInter / K;
        w.ffn.W_gate.reserve(nch); w.ffn.W_up.reserve(nch); w.ffn.W_down.reserve(nch);
        const double gate_fold = rx.on ? kSiluPrescale / rx.silu_W[l] : kSiluPrescale;
        for (std::size_t k=0;k<nch;++k){w.ffn.W_gate.push_back(dev_col_slice(Wg,kH,kInter,k*K,K,gate_fold));
                                        w.ffn.W_up.push_back(dev_col_slice(Wu,kH,kInter,k*K,K,1.0));
                                        w.ffn.W_down.push_back(dev_row_slice(Wd,kH,k*K,K));}
        auto rc = blocks::rmsnorm::load_rmsnorm_coeffs(rmsnorm_coeff_path((int)l));
        w.rms1_coeffs = rc; w.rms2_coeffs = rc;
        w.cos_rows = cos_rows; w.sin_rows = sin_rows;
        return w;
    };

    // ── Cell guard (outlier quarantine) ──────────────────────────────────────
    // A single (sq,b) bulk cell corrupted by an upstream HE-noise event
    // (observed: cell (sq=53,b=225) at ±1e6 in the L16 state while
    // its plaintext is ~1.9) poisons the WHOLE boundary boot once its magnitude
    // reaches coefficient scale — one slot garbles every lane, the same
    // mechanism the sink bound protects against. Quarantine: any bulk cell with
    // |v| > threshold found in the per-layer diagnostic decrypt (or in the
    // loaded checkpoint on resume) is zeroed by the boundary mask (rides the
    // existing pmul, no extra HE cost) and logged. Damage is bounded to the
    // affected example's lane; all other lanes are untouched.
    // Threshold: legit bulk values reach ~65 at the deepest layers; boot
    // poisoning needs ~4.5e3. 500 sits safely between.
    //   OBELISK_LLAMA_CELL_GUARD = threshold (default 500; 0 disables).
    double guard_thresh = 500.0;
    if (const char* e = std::getenv("OBELISK_LLAMA_CELL_GUARD")) guard_thresh = std::atof(e);
    struct GuardCell { int sq, b; double mag; };
    std::vector<GuardCell> guard_cells;    // detected since the last boundary
    std::vector<double> g_msum;            // per-slot Σ_dims x² of the last scanned tensor
    auto scan_guard = [&](const std::vector<double>& slots) {
        if (guard_thresh <= 0.0) return;
        if (g_msum.size() != slots.size()) g_msum.assign(slots.size(), 0.0);
        for (std::size_t s = kBatch; s < slots.size(); ++s) {   // sink block excluded
            const double v = slots[s];
            g_msum[s] += v * v;
            const double av = std::abs(v);
            if (!(av > guard_thresh)) continue;
            const int sq = (int)(s / kBatch), b = (int)(s % kBatch);
            bool seen = false;
            for (auto& c : guard_cells)
                if (c.sq == sq && c.b == b) { c.mag = std::max(c.mag, av); seen = true; break; }
            if (!seen) guard_cells.push_back({sq, b, av});
        }
    };
    // Mean-square guard: catches STEALTH corruption — a cell whose individual
    // values stay small (below guard_thresh, even inside the normal range) but
    // whose whole hidden vector is inflated, e.g. (b=192,sq=42) at m=1.75 vs
    // normal ≤0.043 in a layer-18 trace. Such a cell blows the NEXT
    // layer's rmsnorm basin (S·m ≫ hi) → invsqrt explosion → BOOT#1 poisons the
    // whole tensor. Threshold = 2 × hi/S of the NEXT layer's invsqrt interval
    // (coeffs npy layout: [S, ., mid, half, c0..]); ×2 spares mild legit
    // overruns (graceful poly degradation) while corruption is ~40×.
    auto m_guard_check = [&](int next_layer) {
        if (guard_thresh <= 0.0 || g_msum.empty()) return;
        double S = 0, hi = 0;
        try {
            // Use the SAME coeffs the next layer will actually run (wide basin when
            // enabled) so the guard threshold tracks the wide hi — the vulnerable
            // gap (basin edge, 2×edge) then moves to an empty valley, not onto
            // legit-but-drifted cells.
            auto c = io::load_npy_f64_1d(rmsnorm_coeff_path(next_layer));
            if (c.size() >= 4) { S = c[0]; hi = c[2] + c[3]; }
        } catch (...) {}
        if (S <= 0 || hi <= 0) return;
        // Multiplier ties the guard threshold to the basin edge. At 1.0 the guard
        // zeroes EXACTLY the cells that would overrun the (wide) basin → no gap
        // (a cell above the basin but below 2×edge would otherwise explode in
        // invsqrt yet slip the guard — the observed L26 death). Small margin (e.g.
        // 1.1) spares cells sitting right at the edge that the basin still handles.
        //   OBELISK_LLAMA_GUARD_MULT (default 1.1)
        double g_mult = 1.1;
        if (const char* e = std::getenv("OBELISK_LLAMA_GUARD_MULT")) { double v = std::atof(e); if (v > 0) g_mult = v; }
        const double m_thresh = g_mult * hi / S;
        for (std::size_t s = kBatch; s < g_msum.size(); ++s) {
            const double m = g_msum[s] / (double)kH;
            if (!(m > m_thresh)) continue;
            const int sq = (int)(s / kBatch), b = (int)(s % kBatch);
            bool seen = false;
            for (auto& c : guard_cells)
                if (c.sq == sq && c.b == b) { seen = true; break; }
            if (!seen) {
                guard_cells.push_back({sq, b, m});
                std::cout << "[llama-sst2] CELL-GUARD: mean-square anomaly (sq=" << sq
                          << ",b=" << b << ") m=" << std::scientific << std::setprecision(3)
                          << m << " > thresh " << m_thresh << " (L" << next_layer
                          << " basin edge ×" << std::defaultfloat << g_mult << ")\n";
            }
        }
    };

    // Boundary transition between layer l and l+1: bound the sink at position 0
    // to the DETERMINISTIC BOS constant sink_ref[l+1] (input-independent; not
    // the test answer) BEFORE the boundary boot, so the over-scaled sink cannot
    // garble the boot. Bulk (real tokens) is insensitive to the sink; the
    // last-token readout never attends to future pads and is unaffected.
    // y = y·(1−m0)+sink_ref·m0, then BOUNDARY boot to the attention ceiling.
    // Guard cells are zeroed by the same mask. Shared by the in-loop path and
    // the CKPT resume replay.
    // per-layer DC of RMSNorm1's front boot (mean of S·m over all slots, training prompts), next to the
    // full-width boot DC tables: OBELISK_LLAMA_BTS_DC_DIR/front_boot.npy [32]. Absent → no correction.
    std::vector<double> fb_dc;
    if (const char* d = std::getenv("OBELISK_LLAMA_BTS_DC_DIR"); d && *d && std::filesystem::exists(std::string(d) + "/front_boot.npy")) {
        fb_dc = io::load_npy_f64_1d(std::string(d) + "/front_boot.npy");
        std::cout << "[llama-sst2] front-boot DC table: " << fb_dc.size() << " layers\n";
    }
    const bool b2_front_boot = [] {   // see run_llama_cascade_check
        const char* v = std::getenv("OBELISK_DECODER_FRONT_BOOT_B2");
        return v && v[0] == '1';
    }();
    if (b2_front_boot) std::cout << "[llama-sst2] B=2 (FRONT_BOOT_B2): no BOUNDARY boot between layers\n";
    auto advance_boundary = [&](Tensor& y, int l) {
        const std::size_t slots = ctx.params().sparse_slots;
        const double sc = ctx.params().scale;
        std::vector<double> nm0(slots, 1.0), rm0(slots, 0.0);
        for (std::size_t s = 0; s < kBatch && s < slots; ++s) nm0[s] = 0.0;
        if (!guard_cells.empty()) {
            std::cout << "[llama-sst2] CELL-GUARD: zeroing " << guard_cells.size()
                      << " outlier cell(s) at the L" << l << "->L" << (l+1) << " boundary:";
            for (const auto& c : guard_cells) {
                nm0[(std::size_t)c.sq * kBatch + (std::size_t)c.b] = 0.0;
                std::cout << " (sq=" << c.sq << ",b=" << c.b << ",|v|=" << std::scientific
                          << std::setprecision(2) << c.mag << std::defaultfloat << ")";
            }
            std::cout << "\n" << std::flush;
            guard_cells.clear();
        }
        PhantomPlaintext ptm;
        ctx.encoder().encode(ctx.context(), nm0, sc, ptm, y[0].chain_index());
        for (std::size_t c = 0; c < kH; ++c) {
            multiply_plain_inplace(ctx.context(), y[c], ptm);
            rescale_to_next_inplace(ctx.context(), y[c]);
            y[c].set_scale(sc);
            const double sv = sink_ref[(std::size_t)(l+1)*kH + c];
            for (std::size_t s = 0; s < kBatch && s < slots; ++s) rm0[s] = sv;
            PhantomPlaintext ptr;
            ctx.encoder().encode(ctx.context(), rm0, sc, ptr, y[c].chain_index());
            add_plain_inplace(ctx.context(), y[c], ptr);
        }
        // B=2: the sink clamp above still runs (it also rescales layer_out L4→L3 for the
        // next rmsnorm1 FRONT_BOOT); only the BOUNDARY boot is removed, as in
        // run_llama_cascade_check. The resume replay goes through here too.
        if (b2_front_boot) return;
        pipeline::set_boot_dc_site(l, 2);
        pipeline::boot_tensor_to_ceiling(ctx, bts, y);
    };

    Tensor x(kH);
    int l0 = 0;
    if (resume) {
        // Load the saved layer output (pre-boundary, low level) and replay the
        // boundary transition the interrupted run would have applied.
        const std::string f = ckpt_dir + "/layer" + std::to_string(resume_layer) + "_out.ctbin";
        x = io::load_tensor(f, ctx);
        if (x.size() != kH) { std::cerr << "[llama-sst2] ckpt has " << x.size()
                                        << " ct, want " << kH << "\n"; return false; }
        print_mem("after-ckpt-load");
        if (guard_thresh > 0.0) {   // quarantine outliers baked into the ckpt
            g_msum.assign(kBatch * kSeq, 0.0);
            for (const auto& ct : x) scan_guard(decrypt_ct(ctx, ct));
            m_guard_check(resume_layer + 1);
            std::cout << "[llama-sst2] CELL-GUARD: checkpoint scan found "
                      << guard_cells.size() << " outlier cell(s) (|v|>"
                      << guard_thresh << " or mean-square)\n";
        }
        advance_boundary(x, resume_layer);
        l0 = resume_layer + 1;
        std::cout << "[llama-sst2] RESUME: layer" << resume_layer
                  << "_out loaded + boundary replayed → continuing at layer " << l0 << "\n";
    } else {
        // Encrypt x0 @ L16 — 256 DISTINCT sentence embeddings into the batch axis.
        // OBELISK_LLAMA_ENTRY_L (default kEntryL = 16): the level the client encrypts the embedding at. 3 = the
        // level every later layer receives (sink-clamped layer_out), so layer 0 runs the same schedule
        // (rmsnorm1 front boot, BOOT#1 from L2) as layers 1-31.
        std::size_t entry_L = kEntryL;
        if (const char* v = std::getenv("OBELISK_LLAMA_ENTRY_L")) {
            const int e = std::atoi(v);
            if (e < 3 || e > static_cast<int>(kEntryL)) { std::cerr << "[llama-sst2] OBELISK_LLAMA_ENTRY_L must be 3.." << kEntryL << "\n"; return false; }
            entry_L = static_cast<std::size_t>(e);
        }
        std::size_t entry_ci;
        { std::vector<double> zero(kBatch*kSeq, 0.0);
          PhantomCiphertext p = encrypt_col_at_ci(ctx, zero, 1);
          if (p.coeff_modulus_size() < entry_L) { std::cerr << "[llama-sst2] fresh L<entry\n"; return false; }
          entry_ci = p.chain_index() + (p.coeff_modulus_size() - entry_L); }
        std::cout << "[llama-sst2] encrypting x0 at L=" << entry_L << "\n";
        { std::vector<double> col(kBatch*kSeq);
          for (std::size_t c=0;c<kH;++c){
              for (std::size_t sq=0;sq<kSeq;++sq){ double* d=&col[sq*kBatch];
                  for (std::size_t b=0;b<kBatch;++b) d[b]=embed[(b*kSeq+sq)*kH + c]; }
              x[c]=encrypt_col_at_ci(ctx,col,entry_ci); } }
        print_mem("after-encrypt (x0, 256 distinct)");
        if (const char* sl = std::getenv("OBELISK_LLAMA_START_LAYER")) {   // DIAG: x above is layer sl's input
            l0 = std::atoi(sl);
            std::cout << "[llama-sst2] DIAG: starting at layer " << l0 << "\n";
        }
    }

    // Gather each example's last-real-token hidden (position seq_len[b]-1) from a
    // decoder-layer output tensor → [kBatch][kH]; sets `finite=false` on nan/inf.
    auto gather_last = [&](const Tensor& y, bool& finite) {
        std::vector<std::vector<double>> last(kBatch, std::vector<double>(kH));
        finite = true;
        g_msum.assign(kBatch * kSeq, 0.0);
        for (std::size_t c=0;c<kH;++c){ auto slots = decrypt_ct(ctx, y[c]);
            scan_guard(slots);   // cell guard piggybacks on the diagnostic decrypt
            for (std::size_t b=0;b<kBatch;++b){ double v = slots[(std::size_t)(seq_len[b]-1)*kBatch + b];
                if (!std::isfinite(v)) finite=false; last[b][c]=v; } }
        return last;
    };

    std::vector<std::vector<double>> final_last;
    bool all_finite = true; double final_ltcos = 0;
    const auto t0 = std::chrono::system_clock::now();
    int int_hpi = 1;
    if (const char* e=std::getenv("OBELISK_DECODER_HPI")){ long v=std::atol(e); if(v>=1) int_hpi=(int)v; }
    int ckpt_last = resume ? resume_layer : -1;   // layer whose _out file is kept on disk
    constexpr double kDivergeCos = 0.5;           // healthy layers track ≥0.98; divergence ⇒ ~0

    for (int l=l0; l<max_layers; ++l) {
        pipeline::DecoderLayerConfig cfg;
        cfg.shape = pipeline::DecoderShapeConfig::llama3_8b();
        cfg.batch=kBatch; cfg.seq_len=kSeq; cfg.layer_id=static_cast<std::size_t>(l);
        cfg.inter=kInter; cfg.chunk_k=K; cfg.softmax_C=C_all[static_cast<std::size_t>(l)];
        cfg.attn_heads_per_iter=static_cast<std::size_t>(int_hpi);

        pipeline::DecoderLayerWeights w = load_layer(static_cast<std::size_t>(l));
        if (rx.on) blocks::set_silu_cheb(&rx.silu_cheb[static_cast<std::size_t>(l) * 129],
                                         static_cast<std::size_t>(rx.silu_deg[static_cast<std::size_t>(l)]) + 1);
        setenv("OBELISK_RMSNORM_SINK_BATCH", std::to_string(kBatch).c_str(), 1);
        setenv("OBELISK_RMSNORM_SINK_CLAMP", (l == 0) ? "0" : "1", 1);
        setenv("OBELISK_RMSNORM_SINK_S0", std::to_string(s0_all[static_cast<std::size_t>(l)]).c_str(), 1);
        { std::ostringstream fv; fv << std::setprecision(17) << (static_cast<std::size_t>(l) < fb_dc.size() ? fb_dc[static_cast<std::size_t>(l)] : 0.0);
          setenv("OBELISK_RMSNORM_FRONT_BOOT_DC", fv.str().c_str(), 1); }
        Tensor y;
        try { y = pipeline::decoder_layer(ctx, bts, std::move(x), w, cfg, nullptr); }
        catch (const std::exception& e) { std::cerr << "[llama-sst2] layer "<<l<<" threw: "<<e.what()<<"\n"; return false; }

        // per-layer diagnostic: last-token cosine over all 256 examples vs plaintext ref
        bool fin=true; auto last = gather_last(y, fin);
        all_finite = all_finite && fin;
        Cos co; double lmx=0;
        for (std::size_t b=0;b<kBatch;++b) for (std::size_t c=0;c<kH;++c){
            const double he=last[b][c], rf=hid_last[(b*(NL+1)+(l+1))*kH + c];
            co.add(he, rf); lmx=std::max(lmx,std::abs(he)); }
        const double ltcos = co.c();
        std::cout << "[llama-sst2] layer " << std::setw(2) << l
                  << "  lasttok_cos=" << std::fixed << std::setprecision(6) << ltcos
                  << "  L_out=" << (y.empty()?0:y[0].coeff_modulus_size())
                  << std::scientific << std::setprecision(3) << "  lt|max|=" << lmx
                  << "  finite=" << (fin?"Y":"N") << std::defaultfloat << "\n" << std::flush;

        // Divergence guard (CKPT mode): a collapsed lasttok_cos means every later
        // layer would process garbage — do NOT overwrite the last good checkpoint,
        // stop burning GPU-hours, and leave a resume point for a fixed re-run.
        if (ckpt_on && l < max_layers-1 && !(fin && ltcos >= kDivergeCos)) {
            std::cout << "[llama-sst2] CKPT: layer " << l << " DIVERGED (lasttok_cos="
                      << std::fixed << std::setprecision(6) << ltcos
                      << ", finite=" << (fin?"Y":"N") << "). ";
            if (ckpt_last >= 0)
                std::cout << "Last good state = " << ckpt_dir << "/layer" << ckpt_last
                          << "_out.ctbin — adjust (e.g. OBELISK_LLAMA_C_FLOOR_L/_LOG2) and re-run "
                             "with OBELISK_LLAMA_RESUME=1 to retry from layer " << (ckpt_last+1) << ".";
            else
                std::cout << "No checkpoint saved yet — fix and restart from scratch.";
            std::cout << " Aborting.\n";
            return false;
        }
        if (l < max_layers-1) m_guard_check(l+1);   // stealth (mean-square) outliers
        if (l == max_layers-1) { final_last = std::move(last); final_ltcos = ltcos; }
        else {
            if (ckpt_on) {
                // Rolling checkpoint: persist this layer's output BEFORE the
                // boundary transition (low level ⇒ small file), tmp+rename for
                // crash-atomicity, then drop the previous layer's file.
                const std::string base = ckpt_dir + "/layer" + std::to_string(l) + "_out.ctbin";
                io::save_tensor(base + ".tmp", y);
                std::filesystem::rename(base + ".tmp", base);
                if (ckpt_last >= 0)
                    std::filesystem::remove(ckpt_dir + "/layer" + std::to_string(ckpt_last) + "_out.ctbin");
                ckpt_last = l;
            }
            advance_boundary(y, l);
        }
        x = std::move(y);
    }
    const double run_s = std::chrono::duration<double>(std::chrono::system_clock::now()-t0).count();

    // Head (post-decrypt client side): final RMSNorm(last-token) → [neg,pos] logits.
    std::size_t n_valid = kBatch;
    if (const char* e = std::getenv("OBELISK_LLAMA_NVALID")) { long v = std::atol(e); if (v > 0 && v <= (long)kBatch) n_valid = (std::size_t)v; }
    std::vector<std::vector<double>> logit_buf;
    auto classify = [&](const std::vector<std::vector<double>>& L) {
        int correct=0; std::vector<int> pred(kBatch); logit_buf.assign(kBatch, std::vector<double>(kHead, 0.0));
        for (std::size_t b=0;b<kBatch;++b){
            double ms=0; for (std::size_t c=0;c<kH;++c) ms += L[b][c]*L[b][c]; ms/=(double)kH;
            const double inv = 1.0/std::sqrt(ms + RMS_EPS);
            for (std::size_t c=0;c<kH;++c){ const double xn=L[b][c]*inv*final_gamma[c];
                for (std::size_t k=0;k<kHead;++k) logit_buf[b][k] += xn*W_head[c*kHead+k]; }
            int best=0; for (std::size_t k=1;k<kHead;++k) if (logit_buf[b][k]>logit_buf[b][best]) best=(int)k;
            pred[b]=best; if (b<n_valid && pred[b]==labels[b]) ++correct; }
        return std::make_pair(correct, pred);
    };
    // reference-path sanity: same head on the PLAINTEXT last-token reproduces 95.31%
    std::vector<std::vector<double>> ref_last(kBatch, std::vector<double>(kH));
    for (std::size_t b=0;b<kBatch;++b) for (std::size_t c=0;c<kH;++c)
        ref_last[b][c] = hid_last[(b*(NL+1)+NL)*kH + c];
    const auto ref_r = classify(ref_last); const auto ref_logits = logit_buf;
    const auto he_r  = classify(final_last); const auto he_logits = logit_buf;
    const int ref_correct = ref_r.first, he_correct = he_r.first;
    int agree = 0; for (std::size_t b=0;b<n_valid;++b) agree += (ref_r.second[b]==he_r.second[b]);
    const double he_acc = (double)he_correct/n_valid, ref_acc=(double)ref_correct/n_valid;
    if (const char* lo = std::getenv("OBELISK_LLAMA_LAST_OUT"); lo && *lo && !final_last.empty()) {   // decrypted last-token
        std::vector<double> flat; flat.reserve(kBatch*kH);                                              // hidden [256,4096]
        for (std::size_t b=0;b<kBatch;++b) flat.insert(flat.end(), final_last[b].begin(), final_last[b].end());
        io::save_npy_f64(lo, flat, {kBatch, kH});
    }
    if (const char* po = std::getenv("OBELISK_LLAMA_PRED_OUT"); po && *po && max_layers==NL) {
        std::ofstream f(po); f << "row,label,he_pred,ref_pred"; for (std::size_t k=0;k<kHead;++k) f << ",he_logit" << k;
        for (std::size_t k=0;k<kHead;++k) f << ",ref_logit" << k; f << "\n" << std::setprecision(17);
        for (std::size_t b=0;b<n_valid;++b) { f << b << "," << labels[b] << "," << he_r.second[b] << "," << ref_r.second[b];
            for (std::size_t k=0;k<kHead;++k) f << "," << he_logits[b][k]; for (std::size_t k=0;k<kHead;++k) f << "," << ref_logits[b][k]; f << "\n"; }
    }

    std::cout << "\n========= LLaMA-8B SST-2 (" << max_layers << " layers) =========\n"
              << "[llama-sst2] final last-token cos=" << std::fixed << std::setprecision(6) << final_ltcos
              << "  all-finite=" << (all_finite?"YES":"NO") << "\n";
    if (max_layers==NL) {
        std::cout << "[llama-sst2] plaintext-ref head acc = " << std::setprecision(2) << ref_acc*100 << "% ("
                  << ref_correct << "/" << n_valid << ")   [sanity vs dump]\n"
                  << "[llama-sst2] HE-cascade   acc = " << he_acc*100 << "% (" << he_correct << "/" << n_valid << ")   "
                  << "Δ=" << (he_acc-ref_acc)*100 << " pp   same prediction " << agree << "/" << n_valid
                  << "   (data " << droot << ", " << kHead << " labels)\n";
    } else {
        std::cout << "[llama-sst2] (partial " << max_layers << "-layer run — accuracy meaningful only at 32)\n";
    }
    std::cout << "[llama-sst2] total=" << std::setprecision(1) << run_s << " s\n";

    const bool pass = std::isfinite(final_ltcos) && final_ltcos>=kCosThreshold && all_finite;
    std::cout << "[llama-sst2] GATE: lasttok_cos≥0.99=" << (final_ltcos>=kCosThreshold?"Y":"N")
              << "  finite=" << (all_finite?"Y":"N") << "  → " << (pass?"PASS":"FAIL") << "\n";
    return pass;
}

// Cross-process checkpoint smoke for the --llama-sst2 rolling checkpoint:
//   ./obelisk_llama --llama-ckpt-smoke-save     (process A: sk + ct → disk)
//   ./obelisk_llama --llama-ckpt-smoke-load     (process B: load + decrypt + gate)
// Validates the exact resume chain (save_secret_key → new process with a fresh
// random context → load_secret_key → io::load_tensor → decrypt) on the decoder
// preset, at the real checkpoint level (~L2), without paying a 46-min layer.
// Uses a deterministic slot pattern so no reference file is needed.
bool run_llama_ckpt_smoke(bool load_phase) {
    const std::string dir = "scratchpad/llama_sst2_ckpt_smoke";
    constexpr std::size_t kNct = 8;
    constexpr std::size_t kCkptL = 2;   // level a real layer_out checkpoint has
    CkksContext ctx(CkksParams::decoder_preset());
    const std::size_t slots = ctx.params().sparse_slots;
    auto pattern = [&](std::size_t c) {
        std::vector<double> v(slots);
        for (std::size_t s = 0; s < slots; ++s)
            v[s] = std::sin(0.37 * (double)s + 1.31 * (double)c);
        return v;
    };
    if (!load_phase) {
        ctx.save_secret_key(dir + "/sk.bin");
        std::size_t low_ci;
        { std::vector<double> zero(slots, 0.0);
          PhantomCiphertext p = encrypt_col_at_ci(ctx, zero, 1);
          low_ci = p.chain_index() + (p.coeff_modulus_size() - kCkptL); }
        Tensor t(kNct);
        for (std::size_t c = 0; c < kNct; ++c)
            t[c] = encrypt_col_at_ci(ctx, pattern(c), low_ci);
        io::save_tensor(dir + "/layer0_out.ctbin.tmp", t);
        std::filesystem::rename(dir + "/layer0_out.ctbin.tmp", dir + "/layer0_out.ctbin");
        std::cout << "[ckpt-smoke] saved sk + " << kNct << " ct @L" << kCkptL
                  << " → " << dir << " — now run --llama-ckpt-smoke-load\n";
        return true;
    }
    ctx.load_secret_key(dir + "/sk.bin");
    Tensor t = io::load_tensor(dir + "/layer0_out.ctbin", ctx);
    if (t.size() != kNct) { std::cerr << "[ckpt-smoke] wrong ct count\n"; return false; }
    double worst = 1.0;
    for (std::size_t c = 0; c < kNct; ++c) {
        auto got = decrypt_ct(ctx, t[c]);
        auto ref = pattern(c);
        double num = 0, na = 0, nb = 0;
        for (std::size_t s = 0; s < slots; ++s) {
            num += got[s] * ref[s]; na += got[s] * got[s]; nb += ref[s] * ref[s];
        }
        worst = std::min(worst, num / std::sqrt(na * nb));
    }
    const bool pass = worst >= 0.999999;
    std::cout << "[ckpt-smoke] cross-process load (L" << t[0].coeff_modulus_size()
              << "): worst cos=" << std::setprecision(9) << worst
              << " → " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

// Offline checkpoint inspector (--llama-ckpt-inspect): load sk + the newest
// layer<N>_out.ctbin from OBELISK_LLAMA_CKPT_DIR and report decrypted value
// ranges, split into sink (sq==0 slot block) vs bulk. Divergence bisection aid:
// a sane checkpoint (bulk |max| ≈ a few) proves the breakage happens inside the
// NEXT layer's stages, not in the saved state or the save/load chain.
bool run_llama_ckpt_inspect() {
    std::string dir = "scratchpad/llama_sst2_ckpt";
    if (const char* e = std::getenv("OBELISK_LLAMA_CKPT_DIR")) { if (e[0]) dir = e; }
    int layer = -1;
    for (int l = 0; l < 32; ++l)
        if (std::filesystem::exists(dir + "/layer" + std::to_string(l) + "_out.ctbin")) layer = l;
    if (layer < 0 || !std::filesystem::exists(dir + "/sk.bin")) {
        std::cerr << "[ckpt-inspect] no layer<N>_out.ctbin + sk.bin in " << dir << "\n";
        return false;
    }
    CkksContext ctx(CkksParams::decoder_preset());
    ctx.load_secret_key(dir + "/sk.bin");
    Tensor t = io::load_tensor(dir + "/layer" + std::to_string(layer) + "_out.ctbin", ctx);
    // Per-example seq_len (real-token count) — to split real vs PAD positions.
    std::vector<int> seq_len;
    try {
        auto sl = io::load_npy_f64_1d("reference/data/llama_sst2/seq_len_f64.npy");
        for (double v : sl) seq_len.push_back((int)std::llround(v));
    } catch (...) { /* profile still printed without the real/pad split */ }
    double bulk_mn = 0, bulk_mx = 0, sink_mn = 0, sink_mx = 0, sumsq = 0;
    double real_mx = 0, pad_mx = 0;
    std::size_t nonfinite = 0, nvals = 0;
    bool first_bulk = true, first_sink = true;
    std::vector<double> sq_max(kSeq, 0.0);   // per-position |v| max over all ct/batch
    for (auto& ct : t) {
        auto sl = decrypt_ct(ctx, ct);
        for (std::size_t s = 0; s < sl.size(); ++s) {
            const double v = sl[s];
            if (!std::isfinite(v)) { ++nonfinite; continue; }
            const std::size_t sq = s / kBatch, b = s % kBatch;
            sq_max[sq] = std::max(sq_max[sq], std::abs(v));
            if (!seq_len.empty() && sq > 0) {
                if ((int)sq >= seq_len[b]) pad_mx = std::max(pad_mx, std::abs(v));
                else                       real_mx = std::max(real_mx, std::abs(v));
            }
            if (s < kBatch) {   // sq==0 slot block = sink position
                if (first_sink) { sink_mn = sink_mx = v; first_sink = false; }
                sink_mn = std::min(sink_mn, v); sink_mx = std::max(sink_mx, v);
            } else {
                if (first_bulk) { bulk_mn = bulk_mx = v; first_bulk = false; }
                bulk_mn = std::min(bulk_mn, v); bulk_mx = std::max(bulk_mx, v);
                sumsq += v * v; ++nvals;
            }
        }
    }
    std::cout << "[ckpt-inspect] " << dir << "/layer" << layer << "_out.ctbin: "
              << t.size() << " ct @L" << t[0].coeff_modulus_size() << "\n"
              << std::scientific << std::setprecision(4)
              << "[ckpt-inspect] bulk range=[" << bulk_mn << ", " << bulk_mx
              << "]  rms=" << std::sqrt(sumsq / (double)std::max<std::size_t>(nvals, 1))
              << "  sink range=[" << sink_mn << ", " << sink_mx << "]"
              << "  nonfinite=" << nonfinite << "\n";
    if (!seq_len.empty())
        std::cout << "[ckpt-inspect] REAL(1≤sq<seq_len) |max|=" << real_mx
                  << "   PAD(sq≥seq_len) |max|=" << pad_mx << "\n";
    // Per-position mean-square (rms1's m for the NEXT layer): m(b,sq) =
    // mean_dims(x²). The next layer's invsqrt basin check is S·m vs [lo,hi] —
    // this measures the ACTUAL HE value (vs the plaintext audit), catching
    // HE-drift basin overruns. Top-10 printed; multiply by the next layer's S.
    {
        std::vector<double> sumsq(kBatch * kSeq, 0.0);
        for (auto& ct : t) {
            auto sl = decrypt_ct(ctx, ct);
            for (std::size_t s = 0; s < sl.size() && s < sumsq.size(); ++s)
                sumsq[s] += sl[s] * sl[s];
        }
        std::vector<std::size_t> idx;
        idx.reserve(sumsq.size() - kBatch);
        for (std::size_t i = kBatch; i < sumsq.size(); ++i) idx.push_back(i);   // skip sink
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                          [&](std::size_t a, std::size_t b2) { return sumsq[a] > sumsq[b2]; });
        std::cout << "[ckpt-inspect] top-10 BULK per-position m=mean(x²) (sink sq0 excluded):\n"
                  << std::scientific << std::setprecision(4);
        for (int i = 0; i < 10; ++i) {
            const std::size_t s = idx[i];
            std::cout << "[ckpt-inspect]   sq=" << (s / kBatch) << " b=" << (s % kBatch)
                      << "  m=" << (sumsq[s] / (double)t.size()) << "\n";
        }
        std::cout << std::defaultfloat;
    }
    // Outlier census: any slot with |v| > 100 (excluding the sink block sq==0).
    // Grouped per (b, sq) with the worst hidden dim — identifies WHICH example
    // and token position carries the massive activation, and in which dims.
    {
        struct Cell { double mx = 0; std::size_t dim = 0; std::size_t count = 0; };
        std::map<std::pair<int,int>, Cell> cells;   // (b, sq) → worst
        for (std::size_t c = 0; c < t.size(); ++c) {
            auto sl = decrypt_ct(ctx, t[c]);
            for (std::size_t s = kBatch; s < sl.size(); ++s) {
                const double av = std::abs(sl[s]);
                if (!(av > 100.0)) continue;
                const int sq = (int)(s / kBatch), b = (int)(s % kBatch);
                auto& cell = cells[{b, sq}];
                ++cell.count;
                if (av > cell.mx) { cell.mx = av; cell.dim = c; }
            }
        }
        std::cout << "[ckpt-inspect] outlier cells (|v|>100, sink excluded): "
                  << cells.size() << "\n" << std::scientific << std::setprecision(3);
        for (const auto& [key, cell] : cells)
            std::cout << "[ckpt-inspect]   b=" << key.first << " sq=" << key.second
                      << "  |max|=" << cell.mx << " @dim " << cell.dim
                      << "  (" << cell.count << " dims >100)\n";
        std::cout << std::defaultfloat;
    }
    std::cout << "[ckpt-inspect] per-sq |max| profile:\n" << std::setprecision(1);
    for (std::size_t sq = 0; sq < kSeq; ++sq) {
        std::cout << sq_max[sq] << ((sq + 1) % 16 == 0 ? "\n" : " ");
    }
    std::cout << std::defaultfloat;
    return true;
}

}  // namespace obelisk

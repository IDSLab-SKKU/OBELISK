// Gate: 2_pipeline/causal_attention — LLaMA-3-8B layer-0 GQA self-attention,
// assembled end-to-end and gated on attn_out.npy. See causal_attention_check.cuh.

#include "causal_attention_check.cuh"

#include "bts.cuh"
#include "causal_attention.cuh"
#include "causal_softmax_exp_c_table.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "decoder_shape_config.cuh"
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

// ── Model / packing shape: LLaMA-3-8B.
constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
const     std::size_t kH      = 4096;
constexpr std::size_t kNH     = 32;
constexpr std::size_t kNKV    = 8;
const     std::size_t kHD     = 128;
const     std::size_t kNLayers = 32;
constexpr std::size_t kLayerId = 0;
// 8B: entry17 → qkv16 → rope15 → qkt14 → softmax(renorm 1-pass)14→3 → sm_v→2 → W_O→1.
const     std::size_t kEntryL  = 17;    // softmax L_in = entry−3
constexpr std::size_t kTargetOutL = 3;                 // renorm softmax → L3
const     double      kSoftmaxScale = 32.0;   // SCALE, folded into W_q
const     double      kRmsGammaFold = 256.0;  // √S

// ── Gate thresholds ─────────────────────────────────────────────────────────
constexpr double kCosThreshold = 0.999;   // pipeline precedent
constexpr double kMaxAbsGuard  = 100.0;   // divergence guard

const std::string kDir = "reference/data/llama/layer0";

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

// Encrypt one column-packed hidden dim directly at chain index `ci` (the ct is
// BORN at kEntryL — no fresh-top encrypt + modswitch chain, which would churn
// ~30-limb transients through the async pool for all 4096 cts).
PhantomCiphertext encrypt_col_at_ci(CkksContext& ctx, const std::vector<double>& col,
                                    std::size_t ci) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), col, ctx.params().scale, pt, ci);
    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    return ct;
}

// Build a folded DevWeight from a COLUMN slice [., c0:c0+cw] of a row-major
// [rows × total_cols] matrix, optionally scaling every entry by `scale`.
blocks::DevWeight dev_col_slice(const std::vector<double>& mat, std::size_t rows,
                                std::size_t total_cols, std::size_t c0, std::size_t cw,
                                double scale) {
    std::vector<double> slice(rows * cw);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t j = 0; j < cw; ++j)
            slice[r * cw + j] = mat[r * total_cols + (c0 + j)] * scale;
    return blocks::DevWeight(std::move(slice), rows, cw);
}

// Build a folded DevWeight from a ROW slice [r0:r0+rw, .] of a row-major
// [total_rows × cols] matrix (out_proj W_o per-head slice).
blocks::DevWeight dev_row_slice(const std::vector<double>& mat, std::size_t /*total_rows*/,
                                std::size_t cols, std::size_t r0, std::size_t rw) {
    std::vector<double> slice(rw * cols);
    for (std::size_t r = 0; r < rw; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            slice[r * cols + c] = mat[(r0 + r) * cols + c];
    return blocks::DevWeight(std::move(slice), rw, cols);
}

std::vector<std::vector<double>> load_table_rows(const std::string& path,
                                                 std::size_t half, std::size_t seq) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 2 || arr.shape[0] != half || arr.shape[1] != seq)
        throw std::runtime_error(path + ": expected [" + std::to_string(half) + "," +
                                 std::to_string(seq) + "]");
    std::vector<std::vector<double>> rows(half, std::vector<double>(seq));
    for (std::size_t i = 0; i < half; ++i)
        for (std::size_t sq = 0; sq < seq; ++sq)
            rows[i][sq] = arr.data[i * seq + sq];
    return rows;
}

// Cosine accumulator.
struct CosAcc {
    double dot = 0, nx = 0, ny = 0;
    void add(double he, double tr) { dot += he * tr; nx += he * he; ny += tr * tr; }
    double cos() const { double d = std::sqrt(nx) * std::sqrt(ny); return d > 0 ? dot / d : 0.0; }
};

}  // namespace

bool run_causal_attention_check() {
    setenv("OBELISK_CAUSAL_SM_SIGMA_FLOOR", "0.02", /*overwrite=*/0);
    setenv("OBELISK_CAUSAL_SM_RENORM", "1", /*overwrite=*/0);
    std::cout << "[causal-attn] " << "LLaMA-3-8B"
              << " layer-0 GQA self-attention END-TO-END (gate: attn_out.npy)\n"
              << "[causal-attn] H=" << kH << " NH=" << kNH << " NKV=" << kNKV << " HD=" << kHD
              << "  entry L=" << kEntryL << " (scale-32/1-pass renorm)\n";

    // Optional memory↔latency dial (no quality effect): query heads/iter.
    std::size_t heads_per_iter = 1;
    if (const char* e = std::getenv("OBELISK_CAUSAL_ATTN_HEADS_PER_ITER")) {
        long v = std::atol(e); if (v >= 1) heads_per_iter = static_cast<std::size_t>(v);
    }

    // ── 1. Load fixtures ─────────────────────────────────────────────────────
    std::vector<double> rms, gamma, attn_ref, sm_ref;
    std::vector<double> Wq_f, Wk_f, Wv_f, Wo_f;
    std::vector<std::vector<double>> cos_rows, sin_rows;
    std::vector<double> exp_c_table, C_vec;
    try {
        std::size_t d0, d1, d2;
        // rmsnorm1_out / attn_out are 2-D [seq, hidden] → generic loader.
        auto a_rms = io::load_npy_f64(std::string(kDir) + "/results/rmsnorm1_out.npy");
        if (a_rms.shape.size() != 2 || a_rms.shape[0] != kSeq || a_rms.shape[1] != kH)
            throw std::runtime_error("rmsnorm1_out.npy shape != [128,4096]");
        rms = std::move(a_rms.data);
        gamma = io::load_npy_f64_1d(std::string(kDir) + "/weights/rms_in_gamma.npy");
        if (gamma.size() != kH) throw std::runtime_error("rms_in_gamma.npy size != 4096");
        auto a_ao = io::load_npy_f64(std::string(kDir) + "/results/attn_out.npy");
        if (a_ao.shape.size() != 2 || a_ao.shape[0] != kSeq || a_ao.shape[1] != kH)
            throw std::runtime_error("attn_out.npy shape != [128,4096]");
        attn_ref = std::move(a_ao.data);
        sm_ref = io::load_npy_f64_3d(std::string(kDir) + "/results/softmax.npy", d0, d1, d2);
        if (d0 != kNH || d1 != kSeq || d2 != kSeq)
            throw std::runtime_error("softmax.npy shape != [32,128,128]");

        auto a_wq = io::load_npy_f64(std::string(kDir) + "/folded/W_q.npy");
        auto a_wk = io::load_npy_f64(std::string(kDir) + "/folded/W_k.npy");
        auto a_wv = io::load_npy_f64(std::string(kDir) + "/folded/W_v.npy");
        auto a_wo = io::load_npy_f64(std::string(kDir) + "/folded/W_o.npy");
        if (a_wq.shape.size() != 2 || a_wq.shape[0] != kH || a_wq.shape[1] != kH)
            throw std::runtime_error("folded/W_q.npy shape != [4096,4096]");
        if (a_wk.shape[0] != kH || a_wk.shape[1] != kNKV * kHD)
            throw std::runtime_error("folded/W_k.npy shape != [4096,1024]");
        if (a_wv.shape[0] != kH || a_wv.shape[1] != kNKV * kHD)
            throw std::runtime_error("folded/W_v.npy shape != [4096,1024]");
        if (a_wo.shape[0] != kH || a_wo.shape[1] != kH)
            throw std::runtime_error("folded/W_o.npy shape != [4096,4096]");
        Wq_f = std::move(a_wq.data); Wk_f = std::move(a_wk.data);
        Wv_f = std::move(a_wv.data); Wo_f = std::move(a_wo.data);

        cos_rows = load_table_rows(std::string(kDir) + "/weights/rope_cos.npy", kHD / 2, kSeq);
        sin_rows = load_table_rows(std::string(kDir) + "/weights/rope_sin.npy", kHD / 2, kSeq);

        auto tbl = io::load_npy_f64(std::string(kDir) + "/causal_softmax_exp_c.npy");
        if (tbl.shape.size() != 2 || tbl.shape[0] != kNLayers || tbl.shape[1] != kNH)
            throw std::runtime_error("causal_softmax_exp_c.npy shape != [32,32]");
        exp_c_table = std::move(tbl.data);
        C_vec = io::load_npy_f64_1d(std::string(kDir) + "/causal_softmax_C.npy");
        if (C_vec.empty()) throw std::runtime_error("causal_softmax_C.npy empty");
    } catch (const std::exception& e) {
        std::cerr << "[causal-attn] FAIL — fixtures: " << e.what() << "\n";
        return false;
    }
    const double C = C_vec[0];
    std::cout << "[causal-attn] loaded rmsnorm1_out[128,4096], attn_out[128,4096], "
                 "softmax[32,128,128], folded W_{q,k,v,o}, rope tables, exp_c[32,32], C="
              << std::scientific << std::setprecision(4) << C << std::defaultfloat << "\n";

    // ── 2. Gamma-free normed input:  blk[sq,c] = rmsnorm1_out[sq,c]/(256·γ[c]) ─
    // (folded W_{q,k,v} carry the 256·γ back → exact rmsnorm(x)·γ @ W).
    std::vector<double> blk(kSeq * kH);
    for (std::size_t sq = 0; sq < kSeq; ++sq)
        for (std::size_t c = 0; c < kH; ++c)
            blk[sq * kH + c] = rms[sq * kH + c] / (kRmsGammaFold * gamma[c]);

    // ── 3. Context + Bts + exp_c table (R1 re-allocate: decoder_preset chain +
    //       default BtsParams, both total_level=29, length 35) ────────────────
    print_mem("before-ctx");
    CkksContext ctx(CkksParams::decoder_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());   // total_level=29 matches re-allocated chain
    std::cout << "[causal-attn] Bts setup (decoder_preset chain, boot_level=13): "
              << std::chrono::duration<double>(std::chrono::system_clock::now() - t_b).count()
              << " s\n";
    (void)ctx.relin_key();
    blocks::causal_softmax::set_causal_exp_c_table(exp_c_table.data(), kNLayers, kNH);
    print_mem("after-bts");

    // ── 3a. BTS SELF-TEST at boot_level=13 (re-allocate risk) ─────────────────
    // boot_level=13 gives the boot's mod-reduction one fewer prime — verify the
    // boot still round-trips accurately BEFORE the expensive pipeline. If it
    // crashes or cos < 0.99, the re-allocate fails and only the vendored patch
    // remains (STOP + report).
    {
        std::vector<double> ref(kBatch * kSeq);
        for (std::size_t i = 0; i < ref.size(); ++i)
            ref[i] = 0.5 * std::cos(0.01 * static_cast<double>(i)) + 0.3;
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), ref, ctx.params().scale, pt);
        PhantomCiphertext ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
        while (ct.coeff_modulus_size() > 1) mod_switch_to_next_inplace(ctx.context(), ct);
        PhantomCiphertext boot = bts.apply(ct);
        boot.set_scale(ctx.params().scale);
        const auto got = decrypt_ct(ctx, boot);
        CosAcc bc; double bmax = 0; bool bfin = true;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(got[i])) bfin = false;
            bmax = std::max(bmax, std::abs(got[i] - ref[i]));
            bc.add(got[i], ref[i]);
        }
        std::cout << "[causal-attn] BTS self-test (boot L_out="
                  << boot.coeff_modulus_size() << "): cos=" << std::fixed
                  << std::setprecision(6) << bc.cos() << "  max|err|=" << std::scientific
                  << bmax << std::defaultfloat << "  finite=" << (bfin ? "Y" : "N") << "\n";
        // OBELISK_CAUSAL_ATTN_BTS_PROBE_ONLY=1 → measure boot accuracy at the
        // current OBELISK_DECODER_REMAINING/boot split, then exit (no full run).
        if (std::getenv("OBELISK_CAUSAL_ATTN_BTS_PROBE_ONLY"))
            return (bfin && bc.cos() >= 0.99);
        if (!bfin || bc.cos() < 0.99) {
            std::cerr << "[causal-attn] FAIL — boot INACCURATE at this boot_level "
                         "(cos=" << bc.cos() << " finite=" << bfin << ").\n";
            return false;
        }
    }

    // ── 4. Folded DevWeights ─────────────────────────────────────────────────
    // Wq[h]: col slice [h·HD:(h+1)·HD] of [4096×4096], ×(1/SCALE) so qkt emits
    //        Score_c = QK^T/(√HD·32) directly (1/√HD already in the fold).
    // Wk[g],Wv[g]: col slice [g·HD:(g+1)·HD] of [4096×1024].
    // Wo[h]: row slice [h·HD:(h+1)·HD] of [4096×4096]  (out_proj).
    pipeline::CausalAttnWeights w;
    w.Wq.reserve(kNH); w.Wo.reserve(kNH); w.Wk.reserve(kNKV); w.Wv.reserve(kNKV);
    for (std::size_t h = 0; h < kNH; ++h)
        w.Wq.push_back(dev_col_slice(Wq_f, kH, kH, h * kHD, kHD, 1.0 / kSoftmaxScale));
    for (std::size_t g = 0; g < kNKV; ++g) {
        w.Wk.push_back(dev_col_slice(Wk_f, kH, kNKV * kHD, g * kHD, kHD, 1.0));
        w.Wv.push_back(dev_col_slice(Wv_f, kH, kNKV * kHD, g * kHD, kHD, 1.0));
    }
    for (std::size_t h = 0; h < kNH; ++h)
        w.Wo.push_back(dev_row_slice(Wo_f, kH, kH, h * kHD, kHD));

    // ── 5. Encrypt input @ kEntryL (per-ct; the L=16 tensor is ~64 GiB) ───────
    // Determine the chain index whose ct has coeff_modulus_size == kEntryL, then
    // encode every column there so each ct is born at L16 (no modswitch churn).
    std::size_t entry_ci;
    {
        std::vector<double> zero(kBatch * kSeq, 0.0);
        PhantomCiphertext probe = encrypt_col_at_ci(ctx, zero, /*ci=*/1);
        const std::size_t Lmax = probe.coeff_modulus_size();
        if (Lmax < kEntryL) {
            std::cerr << "[causal-attn] FAIL — fresh encrypt L=" << Lmax
                      << " < entry L=" << kEntryL << "\n";
            return false;
        }
        entry_ci = probe.chain_index() + (Lmax - kEntryL);
        std::cout << "[causal-attn] fresh encrypt L=" << Lmax << " (chain_index="
                  << probe.chain_index() << ") → encode at chain_index=" << entry_ci
                  << " for L=" << kEntryL << "\n";
    }
    std::cout << "[causal-attn] encrypting input (4096 ct) at L=" << kEntryL << " ...\n";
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
                print_mem((std::string("encrypt ") + std::to_string(c + 1) + "/4096").c_str());
        }
    }
    if (input[0].coeff_modulus_size() != kEntryL) {
        std::cerr << "[causal-attn] FAIL — input delivered at L="
                  << input[0].coeff_modulus_size() << " != " << kEntryL << "\n";
        return false;
    }
    print_mem("after-encrypt (input @ L16)");

    // ── 6. Softmax cross-check capture mask (subset of heads; kept small so the
    //       captured probs + resident input stay within budget — at L=17 the
    //       input is ~68 GiB so the capture set is trimmed vs the L16 run) ──────
    std::vector<char> cap_mask(kNH, 0);
    const std::size_t cap_heads[] = {0, 16, 31};   // trimmed for the L17+renorm budget
    for (std::size_t h : cap_heads) cap_mask[h] = 1;
    std::vector<std::pair<std::size_t, Tensor>> captured;

    // ── 7. Run the pipeline ──────────────────────────────────────────────────
    const pipeline::DecoderShapeConfig cfg =
        pipeline::DecoderShapeConfig::llama3_8b();
    setenv("OBELISK_CAUSAL_ATTN_TRACE", "1", /*overwrite=*/0);  // stage_mem prints
    Tensor attn;
    auto t_run = std::chrono::system_clock::now();
    try {
        attn = pipeline::causal_attention(
            ctx, bts, std::move(input), w, cos_rows, sin_rows, cfg,
            kBatch, kSeq, kLayerId, C, heads_per_iter, kTargetOutL,
            &cap_mask, &captured);
    } catch (const std::exception& e) {
        std::cerr << "[causal-attn] FAIL — pipeline threw: " << e.what() << "\n";
        return false;
    }
    const double run_s = std::chrono::duration<double>(
        std::chrono::system_clock::now() - t_run).count();
    print_mem("after-pipeline");

    // ── 8. Decrypt attn_out + compare to attn_out.npy ────────────────────────
    // attn[c].slot[sq·batch+b] = attn_out[sq, c]  (broadcast over b; compare b=0).
    const std::size_t l_out = attn.empty() ? 0 : attn[0].coeff_modulus_size();
    CosAcc agg;
    double max_err = 0.0, max_abs = 0.0;
    bool finite = true;
    // Per-hidden-dim-block (128-wide) cosine — spatial breakdown of the summed
    // (post-W_O) output; W_O mixes all heads so these blocks are NOT per-head,
    // but they localize any spatially-concentrated divergence.
    std::vector<CosAcc> blk_acc(kNH);
    for (std::size_t c = 0; c < kH; ++c) {
        const auto slots = decrypt_ct(ctx, attn[c]);
        const std::size_t blk_id = c / kHD;
        for (std::size_t sq = 0; sq < kSeq; ++sq) {
            const double he = slots[sq * kBatch + 0];
            const double tr = attn_ref[sq * kH + c];
            if (!std::isfinite(he)) finite = false;
            max_abs = std::max(max_abs, std::abs(he));
            max_err = std::max(max_err, std::abs(he - tr));
            agg.add(he, tr);
            blk_acc[blk_id].add(he, tr);
        }
    }
    double blk_min = 2.0, blk_max = -2.0;
    for (auto& a : blk_acc) { blk_min = std::min(blk_min, a.cos()); blk_max = std::max(blk_max, a.cos()); }
    const double agg_cos = agg.cos();

    // ── 9. Softmax cross-check (in-context, captured subset) ─────────────────
    // captured probs[i].slot[sq·B+b] = Probs[b,h,sq,(sq+i)%S]. Compare valid sk≤sq.
    CosAcc sm_agg;
    double sm_min = 2.0, sm_max = -2.0, sm_sum = 0.0;
    std::size_t sm_cnt = 0;
    std::cout << "\n[causal-attn] in-context softmax cross-check (captured heads):\n";
    for (auto& kv : captured) {
        const std::size_t h = kv.first;
        Tensor& probs = kv.second;
        CosAcc hc;
        for (std::size_t i = 0; i < kSeq; ++i) {
            const auto slots = decrypt_ct(ctx, probs[i]);
            for (std::size_t sq = 0; sq < kSeq; ++sq) {
                const std::size_t sk = (sq + i) % kSeq;
                if (sk <= sq) {
                    const double he = slots[sq * kBatch + 0];
                    const double tr = sm_ref[(h * kSeq + sq) * kSeq + sk];
                    hc.add(he, tr);
                    sm_agg.add(he, tr);
                }
            }
        }
        const double c = hc.cos();
        sm_min = std::min(sm_min, c); sm_max = std::max(sm_max, c);
        sm_sum += c; ++sm_cnt;
        std::cout << "    head " << std::setw(2) << h << "  softmax cos="
                  << std::fixed << std::setprecision(6) << c << std::defaultfloat << "\n";
    }
    const double sm_mean = sm_cnt ? sm_sum / static_cast<double>(sm_cnt) : 0.0;

    // ── 10. Report + gate ────────────────────────────────────────────────────
    std::cout << "\n================= THE NUMBER =================\n"
              << "[causal-attn] attn_out AGGREGATE cosine = " << std::fixed << std::setprecision(6)
              << agg_cos << "\n"
              << "[causal-attn] attn_out per-128dim-block cosine: min=" << blk_min
              << " max=" << blk_max << "  (post-W_O blocks; not per-head)\n"
              << "[causal-attn] attn_out max|err| = " << std::scientific << std::setprecision(4)
              << max_err << "   max|out| = " << max_abs
              << "  (ref |max|=" << [&]{ double m=0; for(double v:attn_ref) m=std::max(m,std::abs(v)); return m; }()
              << ")\n" << std::defaultfloat
              << "[causal-attn] all-finite=" << (finite ? "YES" : "NO")
              << "   L_out=" << l_out << "\n"
              << "[causal-attn] in-context softmax cross-check ("<< sm_cnt <<" heads): agg cos="
              << std::fixed << std::setprecision(6) << sm_agg.cos()
              << "  per-head[min=" << sm_min << " mean=" << sm_mean << " max=" << sm_max << "]\n"
              << std::defaultfloat
              << "[causal-attn] run=" << std::fixed << std::setprecision(1) << run_s
              << " s  (heads_per_iter=" << heads_per_iter << ")\n" << std::defaultfloat
              << "=============================================\n";

    const bool cos_ok    = std::isfinite(agg_cos) && agg_cos >= kCosThreshold;
    const bool finite_ok = finite;
    const bool max_ok    = std::isfinite(max_abs) && max_abs < kMaxAbsGuard;
    const bool level_ok  = (l_out == kTargetOutL - 2);   // sm_v(−1) then out_proj(−1): 3→2→1
    const bool pass = cos_ok && finite_ok && max_ok;

    std::cout << "[causal-attn] GATE: aggcos≥0.999=" << (cos_ok ? "Y" : "N")
              << "  finite=" << (finite_ok ? "Y" : "N")
              << "  |max|<100=" << (max_ok ? "Y" : "N")
              << "  (L_out=1? " << (level_ok ? "Y" : "N") << ")"
              << "  → " << (pass ? "PASS" : "FAIL") << "\n";
    std::cout << "[causal-attn] VERDICT: v1-marginal causal_softmax "
              << (agg_cos >= kCosThreshold ? "WASHES OUT in attn_out (cos≥0.999 → boot-fix NOT needed)"
                                           : "DOMINATES attn_out (cos<0.999 → boot-fix matters)")
              << "\n";
    return pass;
}

}  // namespace obelisk

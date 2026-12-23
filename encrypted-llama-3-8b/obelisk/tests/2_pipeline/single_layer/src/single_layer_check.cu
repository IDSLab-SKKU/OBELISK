// End-to-end accuracy gate for pipeline::single_layer.
// Phase 1 milestone: HE BERT layer 0 vs plain BERT layer 0 cosine ≥ 0.9999.
//
//   run_single_layer_check()      — single dataset (bert_base/layer0, vs LN2_out.npy)
//   run_single_layer_check_5ds()  — 5 GLUE datasets end-to-end, ctx+BTS built
//                                   once and reused across the loop.

#include "single_layer_check.cuh"

#include "attention_config.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "single_layer.cuh"
#include "npy.cuh"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk {

namespace {

// Gate thresholds:
//   single bert_base/layer0 (clean in-distribution reference) : Phase-1 milestone 0.9999
//   per-ds GLUE end-to-end : 0.999 (the THOR-GELU + LN2 deg-28 approximation
//     naturally lands per-ds cosine at ~0.9997 — same value the staged
//     per-block 5ds gates accept; design tolerance is −0.11/−0.15pp cascade).
constexpr double kCosineThreshold     = 0.9999;
constexpr double kCosineThreshold5ds  = 0.999;
constexpr double kMeanAbsErrThreshold = 5e-2;
constexpr double kMaxAbsErrThreshold  = 0.5;

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;
constexpr std::size_t kHInter = 3072;
constexpr std::size_t kHeads  = 12;
constexpr std::size_t kHeadDim = 64;
constexpr std::size_t kEntryL  = 15;

void print_gpu_mem(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double free_g  = free_b  / (1024.0 * 1024.0 * 1024.0);
    const double total_g = total_b / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [mem " << tag << "] used="
              << std::fixed << std::setprecision(2) << (total_g - free_g)
              << " GiB  free=" << free_g << " GiB\n"
              << std::defaultfloat;
}

void disable_mempool_retention() {
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    uint64_t threshold = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
}

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0, nx = 0, ny = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        dot += x[i] * y[i];
        nx  += x[i] * x[i];
        ny  += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}

double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) s += std::abs(x[i] - y[i]);
    return s / static_cast<double>(n);
}

double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0;
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

std::vector<double> load_2d(const std::string& path,
                            std::size_t d0_expected,
                            std::size_t d1_expected) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 2) {
        throw std::runtime_error(path + ": expected rank-2");
    }
    if (arr.shape[0] != d0_expected || arr.shape[1] != d1_expected) {
        throw std::runtime_error(path + ": shape mismatch (got [" +
            std::to_string(arr.shape[0]) + "," + std::to_string(arr.shape[1]) +
            "], expected [" + std::to_string(d0_expected) + "," +
            std::to_string(d1_expected) + "])");
    }
    return std::move(arr.data);
}

std::vector<double> load_1d(const std::string& path, std::size_t d0_expected) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 1 || arr.shape[0] != d0_expected) {
        throw std::runtime_error(path + ": shape mismatch (expected [" +
            std::to_string(d0_expected) + "])");
    }
    return std::move(arr.data);
}

// Build the full per-layer weight set from a Python-prefolded bundle dir
// (reference/data/<src>/folded/, produced by dump_folded_weights.py). The
// matmul weights become VRAM-resident DevWeights (uploaded once); biases / LN
// γ,β stay host vectors. NO folding here — the bundle is already folded
// (W_Q/W_K ×qk_fold, b_Q/b_K ×qk_fold, W_inter ×1/64; b_inter RAW). Each
// <src>/folded/ is self-contained: per-source (fine-tuned) attention + the
// universal bert_base/layer0 FFN/LN2 the script merged in.
pipeline::SingleLayerWeights load_weights(const std::string& folded_dir) {
    pipeline::SingleLayerWeights w{};
    w.W_Q = blocks::DevWeight(load_2d(folded_dir + "/W_Q.npy", kHidden, kHidden),
                              kHidden, kHidden);
    w.W_K = blocks::DevWeight(load_2d(folded_dir + "/W_K.npy", kHidden, kHidden),
                              kHidden, kHidden);
    w.W_V = blocks::DevWeight(load_2d(folded_dir + "/W_V.npy", kHidden, kHidden),
                              kHidden, kHidden);
    w.b_Q = load_1d(folded_dir + "/b_Q.npy", kHidden);
    w.b_K = load_1d(folded_dir + "/b_K.npy", kHidden);
    w.b_V = load_1d(folded_dir + "/b_V.npy", kHidden);
    {
        // W_O/b_O prescale fold (mirrors bert_model.cu): when OBELISK_BTS1_PRESCALE=P>1,
        // fold ×1/P so res_attn arrives at the BTS pre-divided by P, consistent with
        // attention_full's X_a÷P PMUL + bts_attn's ×P restore. The Python bundle does
        // NOT fold this (only qk_fold + W_inter×1/64), so without it P>1 is inconsistent
        // (cos collapses). No-op at P=1 (the default for --single-layer).
        const char*  pe   = std::getenv("OBELISK_BTS1_PRESCALE");
        const double P    = (pe && std::atof(pe) > 0.0) ? std::atof(pe) : 1.0;
        const double fold = 1.0 / P;
        auto W_O_flat = load_2d(folded_dir + "/W_O.npy", kHidden, kHidden);
        auto b_O_vec  = load_1d(folded_dir + "/b_O.npy", kHidden);
        if (fold != 1.0) {
            for (double& v : W_O_flat) v *= fold;
            for (double& v : b_O_vec)  v *= fold;
        }
        w.W_O = blocks::DevWeight(W_O_flat, kHidden, kHidden);
        w.b_O = std::move(b_O_vec);
    }
    w.LN1_gamma = load_1d(folded_dir + "/LN1_gamma.npy", kHidden);
    w.LN1_beta  = load_1d(folded_dir + "/LN1_beta.npy",  kHidden);
    w.W_inter = blocks::DevWeight(load_2d(folded_dir + "/W_inter.npy", kHidden, kHInter),
                                  kHidden, kHInter);
    w.b_inter = load_1d(folded_dir + "/b_inter.npy", kHInter);
    w.W_outer = blocks::DevWeight(load_2d(folded_dir + "/W_outer.npy", kHInter, kHidden),
                                  kHInter, kHidden);
    w.b_outer = load_1d(folded_dir + "/b_outer.npy", kHidden);
    w.LN2_gamma = load_1d(folded_dir + "/LN2_gamma.npy", kHidden);
    w.LN2_beta  = load_1d(folded_dir + "/LN2_beta.npy",  kHidden);
    w.eps = 1e-12;
    return w;
}

// Encrypt a [batch, seq, hidden] flat embedding into 768 column-packed ct at
// L=kEntryL. Encodes each plaintext directly at the L=15 chain index so the
// ciphertext is created with the small RNS buffer from the start (phantom's
// mod_switch updates metadata but does NOT shrink the buffer — encrypting
// fresh at L=30 then dropping would leave the L=30-sized allocation alive).
Tensor encrypt_layer_input(CkksContext& ctx, const std::vector<double>& X_flat) {
    constexpr std::size_t kSlotCount = kBatch * kSeq;

    PhantomPlaintext probe_pt;
    std::vector<double> zeros(kSlotCount, 0.0);
    ctx.encoder().encode(ctx.context(), zeros, ctx.params().scale, probe_pt, 1);
    PhantomCiphertext probe_ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), probe_pt, probe_ct);
    const std::size_t kMaxL = probe_ct.coeff_modulus_size();
    const std::size_t kEntryChainIndex = 1 + (kMaxL - kEntryL);

    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);

    Tensor ct_X(kHidden);
    std::vector<double> column(kSlotCount);
    for (std::size_t h = 0; h < kHidden; ++h) {
        for (std::size_t b = 0; b < kBatch; ++b) {
            const std::size_t row_off = b * kSeq * kHidden;
            for (std::size_t s = 0; s < kSeq; ++s) {
                column[s * kBatch + b] = X_flat[row_off + s * kHidden + h];
            }
        }
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), column, ctx.params().scale,
                             pt, kEntryChainIndex);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct_X[h]);
        if ((h + 1) % 128 == 0) cudaMemPoolTrimTo(pool, 0);
    }
    cudaMemPoolTrimTo(pool, 0);
    return ct_X;
}

struct Metrics { double cos, mae, mxe; double secs; bool pass; };

std::string sci12(double v) {
    std::ostringstream os;
    os << std::setw(12) << std::setprecision(6) << v;
    return os.str();
}

// Run single_layer once on an already-encrypted X, decrypt, compare to ref.
Metrics run_layer_once(CkksContext& ctx, Bts& bts,
                       Tensor ct_X,
                       const pipeline::SingleLayerWeights& W,
                       const std::vector<double>& ref,
                       const char* label,
                       double cos_thr) {
    const auto cfg = bert_base_attention();
    auto t0 = std::chrono::system_clock::now();
    Tensor out = pipeline::single_layer(ctx, bts, std::move(ct_X),
                                        W, cfg, kBatch, kSeq);
    const double dt = std::chrono::duration<double>(
                          std::chrono::system_clock::now() - t0).count();

    auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
    if (decoded.size() != ref.size()) {
        throw std::runtime_error(std::string(label) + ": decoded size mismatch");
    }
    Metrics m{};
    m.cos = cosine(decoded, ref);
    m.mae = mean_abs_err(decoded, ref);
    m.mxe = max_abs_err(decoded, ref);
    m.secs = dt;
    m.pass = (m.cos >= cos_thr) && (m.mae <= kMeanAbsErrThreshold)
          && (m.mxe <= kMaxAbsErrThreshold);
    return m;
}

}  // namespace

bool run_single_layer_check() {
    disable_mempool_retention();

    const std::string dir   = "reference/data/bert_base/layer0";
    const std::string embed = "reference/data/bert_base/layer0/inputs/bert_embed.npy";

    std::cout << "[single_layer] loading fixtures ...\n";
    std::vector<double> X_flat, ref;
    std::size_t b=0, s=0, h=0;
    pipeline::SingleLayerWeights W;
    try {
        X_flat = io::load_npy_f64_3d(embed, b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[single_layer] FAIL — bert_embed shape unexpected\n";
            return false;
        }
        W   = load_weights(dir + "/weights/folded");   // bert_base/layer0 folded bundle
        ref = io::load_npy_f64_3d(dir + "/results/LN2_out.npy", b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[single_layer] FAIL — LN2_out shape unexpected\n";
            return false;
        }
    } catch (const std::exception& e) {
        std::cerr << "[single_layer] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    std::cout << "  X shape = [" << kBatch << ", " << kSeq << ", "
              << kHidden << "]\n  weights loaded (Q/K/V/O/inter/outer + LN1/LN2 γ/β)\n";

    std::cout << "[single_layer] constructing CkksContext ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_layer_input(ctx, X_flat);
    X_flat.clear(); X_flat.shrink_to_fit();
    std::cout << "  encrypt X at L=" << kEntryL << " elapsed = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t0).count()
              << " s (L=" << ct_X[0].coeff_modulus_size() << ")\n";
    print_gpu_mem("after-encrypt-X");

    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "  Bts setup elapsed = "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    print_gpu_mem("after-bts");
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    std::cout << "[single_layer] running pipeline::single_layer ...\n"
              << "  (heads/head_dim = " << kHeads << "/" << kHeadDim
              << "; BTS ×~1552, this takes ~12 min on Blackwell)\n";

    Metrics m;
    try {
        m = run_layer_once(ctx, bts, std::move(ct_X), W, ref, "single_layer",
                           kCosineThreshold);
    } catch (const std::exception& e) {
        std::cerr << "[single_layer] FAIL — block threw: " << e.what() << "\n";
        return false;
    }
    std::cout << "  single_layer elapsed = " << m.secs << " s\n";
    print_gpu_mem("after-encoder-layer");

    std::cout << "\n[single_layer] summary (elapsed=" << m.secs
              << " s, vs LN2_out.npy)\n"
              << "  ┌─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────────┼─────────────┼─────────────┼──────┤\n"
              << "  │ " << sci12(m.cos) << " │ " << sci12(m.mae) << " │ "
              << sci12(m.mxe) << " │ " << (m.pass ? "PASS" : "FAIL") << " │\n"
              << "  └─────────────┴─────────────┴─────────────┴──────┘\n"
              << std::setprecision(6)   // print_gpu_mem left precision=2 → 0.9999 shows as "1"
              << "  thresholds: cosine ≥ " << kCosineThreshold
              << ", mean|err| ≤ " << kMeanAbsErrThreshold
              << ", max|err| ≤ " << kMaxAbsErrThreshold << "\n"
              << "[single_layer] " << (m.pass ? "PASS" : "FAIL") << "\n";
    return m.pass;
}

bool run_single_layer_check_5ds() {
    disable_mempool_retention();

    static constexpr std::array<const char*, 5> kDatasets = {
        "sst2", "qnli", "rte", "mrpc", "benign"};

    std::cout << "[single_layer-5ds] end-to-end single_layer over 5 datasets\n"
              << "  per-ds: encrypt reference/data/<ds>/inputs/bert_embed.npy (L=15) →\n"
              << "          single_layer → vs reference/data/<ds>/results/LN2_out.npy\n"
              << "  weights: attention = per-ds fine-tuned (<ds>/),\n"
              << "           FFN       = universal bert_base/layer0/ (matches fixtures)\n"
              << "  (ctx + Bts built once, reused; ~12 min/ds → ~1 h total)\n";

    std::cout << "[single_layer-5ds] constructing CkksContext + Bts (~8 s) ...\n";
    CkksContext ctx(CkksParams::default_preset());
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");

    struct Row { std::string ds; Metrics m; bool ran; };
    std::vector<Row> rows;
    bool all_pass = true;

    for (const char* ds : kDatasets) {
        const std::string dir   = std::string("reference/data/") + ds + "/layer0";
        const std::string embed = dir + "/inputs/bert_embed.npy";
        std::cout << "\n[single_layer-5ds] === " << ds << " ===\n";

        std::vector<double> X_flat, ref;
        pipeline::SingleLayerWeights W;
        std::size_t b=0, s=0, h=0;
        try {
            X_flat = io::load_npy_f64_3d(embed, b, s, h);
            if (b != kBatch || s != kSeq || h != kHidden)
                throw std::runtime_error("bert_embed shape unexpected");
            // <ds>/folded bundle = per-ds (fine-tuned) attention + universal FFN.
            W   = load_weights(dir + "/weights/folded");
            ref = io::load_npy_f64_3d(dir + "/results/LN2_out.npy", b, s, h);
            if (b != kBatch || s != kSeq || h != kHidden)
                throw std::runtime_error("LN2_out shape unexpected");
        } catch (const std::exception& e) {
            std::cerr << "  [" << ds << "] FAIL — fixture load: " << e.what() << "\n";
            rows.push_back({ds, Metrics{}, false});
            all_pass = false;
            continue;
        }

        Metrics m;
        try {
            Tensor ct_X = encrypt_layer_input(ctx, X_flat);
            X_flat.clear(); X_flat.shrink_to_fit();
            m = run_layer_once(ctx, bts, std::move(ct_X), W, ref, ds,
                               kCosineThreshold5ds);
        } catch (const std::exception& e) {
            std::cerr << "  [" << ds << "] FAIL — block threw: " << e.what() << "\n";
            rows.push_back({ds, Metrics{}, false});
            all_pass = false;
            continue;
        }
        std::cout << "  [" << ds << "] cosine=" << std::scientific
                  << std::setprecision(6) << m.cos << "  mean|e|=" << m.mae
                  << "  max|e|=" << m.mxe << std::defaultfloat
                  << "  (" << std::fixed << std::setprecision(1) << m.secs
                  << " s)  " << (m.pass ? "PASS" : "FAIL") << "\n"
                  << std::defaultfloat;
        rows.push_back({ds, m, true});
        all_pass = all_pass && m.pass;
    }

    std::cout << "\n[single_layer-5ds] summary (end-to-end, vs LN2_out.npy)\n"
              << "  ┌─────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    for (const auto& r : rows) {
        std::cout << "  │ " << std::setw(7) << std::left << r.ds << std::right << " │ ";
        if (r.ran) {
            std::cout << std::scientific << std::setprecision(6) << r.m.cos << " │ "
                      << r.m.mae << " │ " << r.m.mxe << std::defaultfloat
                      << " │ " << (r.m.pass ? "PASS" : "FAIL") << " │\n";
        } else {
            std::cout << "     —        │      —       │      —       │ FAIL │\n";
        }
    }
    std::cout << "  └─────────┴──────────────┴──────────────┴──────────────┴──────┘\n"
              << "  gates: cosine ≥ " << kCosineThreshold5ds << "  mean|e| ≤ "
              << kMeanAbsErrThreshold << "  max|e| ≤ " << kMaxAbsErrThreshold << "\n"
              << "[single_layer-5ds] " << (all_pass ? "PASS" : "FAIL") << "\n";
    return all_pass;
}

}  // namespace obelisk

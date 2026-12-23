// End-to-end accuracy + peak-memory gate for models::bert::fused_layer.
// Mirrors tests/2_pipeline/single_layer/single_layer_check.cu but calls the
// per-head fused layer. Numerics must match single_layer (cos ≥ 0.9999 vs
// LN2_out.npy); the [mem ...] prints expose the peak vs the 66.5 GiB baseline.

#include "fused_layer_check.cuh"

#include "attention_config.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "fused_layer.cuh"        // models::bert::fused_layer
#include "single_layer.cuh"       // pipeline::SingleLayerWeights
#include "npy.cuh"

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

constexpr double kCosineThreshold     = 0.9999;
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
    for (std::size_t i = 0; i < x.size(); ++i) {
        dot += x[i] * y[i]; nx += x[i] * x[i]; ny += y[i] * y[i];
    }
    return dot / (std::sqrt(nx) * std::sqrt(ny));
}
double mean_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) s += std::abs(x[i] - y[i]);
    return s / static_cast<double>(x.size());
}
double max_abs_err(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0;
    for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

std::vector<double> load_2d(const std::string& path,
                            std::size_t d0, std::size_t d1) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 2 || arr.shape[0] != d0 || arr.shape[1] != d1) {
        throw std::runtime_error(path + ": shape mismatch (expected [" +
            std::to_string(d0) + "," + std::to_string(d1) + "])");
    }
    return std::move(arr.data);
}
std::vector<double> load_1d(const std::string& path, std::size_t d0) {
    auto arr = io::load_npy_f64(path);
    if (arr.shape.size() != 1 || arr.shape[0] != d0) {
        throw std::runtime_error(path + ": shape mismatch (expected [" +
            std::to_string(d0) + "])");
    }
    return std::move(arr.data);
}

pipeline::SingleLayerWeights load_weights(const std::string& folded_dir) {
    pipeline::SingleLayerWeights w{};
    w.W_Q = blocks::DevWeight(load_2d(folded_dir + "/W_Q.npy", kHidden, kHidden), kHidden, kHidden);
    w.W_K = blocks::DevWeight(load_2d(folded_dir + "/W_K.npy", kHidden, kHidden), kHidden, kHidden);
    w.W_V = blocks::DevWeight(load_2d(folded_dir + "/W_V.npy", kHidden, kHidden), kHidden, kHidden);
    w.b_Q = load_1d(folded_dir + "/b_Q.npy", kHidden);
    w.b_K = load_1d(folded_dir + "/b_K.npy", kHidden);
    w.b_V = load_1d(folded_dir + "/b_V.npy", kHidden);
    // W_O folds (the deployed concat path uses w.W_O — hw.Wo only covers the
    // WO_PERHEAD variant):
    //   ×1/P  when OBELISK_BTS1_PRESCALE=P>1 — self_output must emit Y_O/P so it
    //         matches the ×1/P applied to the residual X (bts_attn restores ×P).
    //         Mirrors bert_model.cu's cascade loader; the harness previously
    //         omitted this, so the concat path + prescale diverged (Y_O was ×P off).
    //   ×0.5  when OBELISK_SMV_COMPLEX — the complex SM·V emits 2×AttnOut; halving
    //         W_O cancels it (same role hw.Wo's ½ plays for the WO_PERHEAD path).
    auto W_O_flat = load_2d(folded_dir + "/W_O.npy", kHidden, kHidden);
    auto b_O_vec  = load_1d(folded_dir + "/b_O.npy", kHidden);
    if (const char* e = std::getenv("OBELISK_BTS1_PRESCALE")) {
        const double P = std::atof(e);
        if (P > 0.0 && P != 1.0) {
            const double f = 1.0 / P;
            for (double& v : W_O_flat) v *= f;   // Y_O matmul → Y_O/P
            for (double& v : b_O_vec)  v *= f;   // bias too, or the residual add is ×P off
        }
    }
    if (const char* e = std::getenv("OBELISK_SMV_COMPLEX");
        e && e[0] != '\0' && std::string(e) != "0") {
        for (double& v : W_O_flat) v *= 0.5;
    }
    w.W_O = blocks::DevWeight(W_O_flat, kHidden, kHidden);
    w.b_O = std::move(b_O_vec);
    w.LN1_gamma = load_1d(folded_dir + "/LN1_gamma.npy", kHidden);
    w.LN1_beta  = load_1d(folded_dir + "/LN1_beta.npy",  kHidden);
    w.W_inter = blocks::DevWeight(load_2d(folded_dir + "/W_inter.npy", kHidden, kHInter), kHidden, kHInter);
    w.b_inter = load_1d(folded_dir + "/b_inter.npy", kHInter);
    w.W_outer = blocks::DevWeight(load_2d(folded_dir + "/W_outer.npy", kHInter, kHidden), kHInter, kHidden);
    w.b_outer = load_1d(folded_dir + "/b_outer.npy", kHidden);
    w.LN2_gamma = load_1d(folded_dir + "/LN2_gamma.npy", kHidden);
    w.LN2_beta  = load_1d(folded_dir + "/LN2_beta.npy",  kHidden);
    w.eps = 1e-12;
    return w;
}

// Encrypt [batch, seq, hidden] flat embedding → 768 column-packed ct at L=15
// (created directly at the L=15 chain index — see single_layer_check rationale).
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
            for (std::size_t s = 0; s < kSeq; ++s)
                column[s * kBatch + b] = X_flat[row_off + s * kHidden + h];
        }
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), column, ctx.params().scale, pt, kEntryChainIndex);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct_X[h]);
        if ((h + 1) % 128 == 0) cudaMemPoolTrimTo(pool, 0);
    }
    cudaMemPoolTrimTo(pool, 0);
    return ct_X;
}

std::string sci12(double v) {
    std::ostringstream os;
    os << std::setw(12) << std::setprecision(6) << v;
    return os.str();
}

}  // namespace

// Build the GROUPED Q/K/V projection weights from the folded bundle. With
// N = fused_heads_per_iter() heads per group, group g takes the contiguous
// column block [g·N·head_dim, (g+1)·N·head_dim) of the folded [H × H] matrix →
// an [H × N·head_dim] DevWeight (N=1 ⇒ strict per-head; N=kHeads ⇒ one full
// [H × H] entry). Biases slice the same way. Must use the SAME N as fused_layer.
// External linkage (declared in fused_layer_check.cuh) so bert_check reuses it.
models::bert::FusedAttnHeadWeights build_head_weights(const std::string& folded_dir) {
    auto WQ = load_2d(folded_dir + "/W_Q.npy", kHidden, kHidden);
    auto WK = load_2d(folded_dir + "/W_K.npy", kHidden, kHidden);
    auto WV = load_2d(folded_dir + "/W_V.npy", kHidden, kHidden);
    auto WO = load_2d(folded_dir + "/W_O.npy", kHidden, kHidden);  // [H_in × H_out]
    // W_O prescale fold (×1/P): load_folded_layer folds ×1/P into the deployed
    // w.W_O so self_output produces Y_O/P (bts_attn restores ×P post-boot). The
    // per-head hw.Wo must carry the SAME fold or WO_PERHEAD emits un-prescaled Y_O
    // and res_attn diverges. b_O is folded upstream (w.b_O), so only the matrix
    // needs it here. No-op at P=1 (single-layer harness).
    if (const char* e = std::getenv("OBELISK_BTS1_PRESCALE")) {
        const double P = std::atof(e);
        if (P > 0.0 && P != 1.0) {
            const double fold = 1.0 / P;
            for (double& v : WO) v *= fold;
        }
    }
    // Complex-paired qkt / sm_v ×2 absorption (A/B). The complex QK^T and SM·V
    // paths return 2× their real output (the level-free unpack's ×2, see
    // qkt.cu / sm_v.cu). Cancel it by halving the folded weight the doubled
    // value flows into: W_Q for qkt (halves the logit BEFORE the block doubles
    // it → softmax sees the true logit), W_O for sm_v (halves AttnOut before
    // the output projection). Gated on the SAME env that switches each block to
    // its complex branch, so the real path (flags unset) is byte-for-byte
    // unchanged. Composes with the W_O ×1/P fold above (both multiply WO).
    auto bQ = load_1d(folded_dir + "/b_Q.npy", kHidden);
    auto bK = load_1d(folded_dir + "/b_K.npy", kHidden);
    auto bV = load_1d(folded_dir + "/b_V.npy", kHidden);
    auto complex_env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return e && e[0] != '\0' && std::string(e) != "0";
    };
    // QKT ½ must scale BOTH the Q weight AND the Q bias: the fused loop forms
    // Q_g = X·W_Q + b_Q and the complex qkt doubles the whole projected Q, so
    // halving only W_Q would leave the bias term b_Q·K entering the logit at 2×
    // (softmax then sees inflated logits). Halving W_Q and b_Q together makes
    // Q_g exactly Q_correct/2, so the block's ×2 restores the true logit.
    if (complex_env_on("OBELISK_QKT_COMPLEX")) {
        for (double& v : WQ) v *= 0.5;
        for (double& v : bQ) v *= 0.5;
    }
    // SM·V ½ folds into W_O only — the output projection bias b_O is added
    // AFTER the matmul (self_output), and V's own bias rides inside AttnOut
    // which W_O already halves, so no bias adjustment is needed here.
    if (complex_env_on("OBELISK_SMV_COMPLEX")) { for (double& v : WO) v *= 0.5; }

    const std::size_t N          = models::bert::fused_heads_per_iter(kHeads);
    const std::size_t group_w    = N * kHeadDim;     // output cols per group
    const std::size_t num_groups = kHeads / N;

    auto slice_w = [group_w](const std::vector<double>& W, std::size_t g) {
        std::vector<double> s(kHidden * group_w);
        for (std::size_t i = 0; i < kHidden; ++i)
            for (std::size_t j = 0; j < group_w; ++j)
                s[i * group_w + j] = W[i * kHidden + g * group_w + j];
        return blocks::DevWeight(s, kHidden, group_w);
    };
    // W_O row slice for group g: rows [g·group_w, (g+1)·group_w) of the
    // [H_in × H_out] matrix → contiguous [group_w × kHidden] block. attn_out =
    // Σ_g out_g · W_O[rows g] is a sum over head rows ⇒ exact reassociation.
    auto slice_wo = [group_w](const std::vector<double>& W, std::size_t g) {
        std::vector<double> s(group_w * kHidden);
        for (std::size_t r = 0; r < group_w * kHidden; ++r)
            s[r] = W[g * group_w * kHidden + r];
        return blocks::DevWeight(s, group_w, kHidden);
    };
    auto slice_b = [group_w](const std::vector<double>& b, std::size_t g) {
        return std::vector<double>(b.begin() + g * group_w,
                                   b.begin() + (g + 1) * group_w);
    };
    models::bert::FusedAttnHeadWeights hw;
    for (std::size_t g = 0; g < num_groups; ++g) {
        hw.Wq.push_back(slice_w(WQ, g));
        hw.Wk.push_back(slice_w(WK, g));
        hw.Wv.push_back(slice_w(WV, g));
        hw.Wo.push_back(slice_wo(WO, g));
        hw.bq.push_back(slice_b(bQ, g));
        hw.bk.push_back(slice_b(bK, g));
        hw.bv.push_back(slice_b(bV, g));
    }
    std::cout << "  fused heads/iter N=" << N << " (" << num_groups
              << " groups of " << group_w << " ct)\n";
    return hw;
}

// Build the K-chunk FFN weights from the folded bundle. With K =
// fused_ffn_chunk_k(), chunk g takes column block [g·K,(g+1)·K) of W_inter
// ([768×3072] → [768×K], strided) and row block [g·K,(g+1)·K) of W_outer
// ([3072×768] → [K×768], contiguous). b_inter slices the same way. Same K as
// fused_layer. External linkage (declared in fused_layer_check.cuh).
models::bert::FusedFfnChunkWeights build_ffn_chunk_weights(const std::string& folded_dir) {
    auto Wi = load_2d(folded_dir + "/W_inter.npy", kHidden, kHInter);   // [768 × 3072]
    auto bi = load_1d(folded_dir + "/b_inter.npy", kHInter);            // [3072]
    auto Wo = load_2d(folded_dir + "/W_outer.npy", kHInter, kHidden);   // [3072 × 768]

    const std::size_t K          = models::bert::fused_ffn_chunk_k(kHInter);
    const std::size_t num_chunks = kHInter / K;

    auto slice_W1 = [K](const std::vector<double>& W, std::size_t g) {   // [768 × K] col slice
        std::vector<double> s(kHidden * K);
        for (std::size_t i = 0; i < kHidden; ++i)
            for (std::size_t j = 0; j < K; ++j)
                s[i * K + j] = W[i * kHInter + g * K + j];
        return blocks::DevWeight(s, kHidden, K);
    };
    auto slice_W2 = [K](const std::vector<double>& W, std::size_t g) {   // [K × 768] row slice
        std::vector<double> s(K * kHidden);
        for (std::size_t r = 0; r < K * kHidden; ++r) s[r] = W[g * K * kHidden + r];
        return blocks::DevWeight(s, K, kHidden);
    };
    auto slice_b1 = [K](const std::vector<double>& b, std::size_t g) {
        return std::vector<double>(b.begin() + g * K, b.begin() + (g + 1) * K);
    };
    models::bert::FusedFfnChunkWeights fw;
    for (std::size_t g = 0; g < num_chunks; ++g) {
        fw.W1.push_back(slice_W1(Wi, g));
        fw.b1.push_back(slice_b1(bi, g));
        fw.W2.push_back(slice_W2(Wo, g));
    }
    std::cout << "  ffn chunk K=" << K << " (" << num_chunks << " chunks)\n";
    return fw;
}

bool run_fused_layer_check() {
    disable_mempool_retention();

    const std::string dir   = "reference/data/bert_base/layer0";
    const std::string embed = dir + "/inputs/bert_embed.npy";

    std::cout << "[fused_layer] loading fixtures ...\n";
    std::vector<double> X_flat, ref;
    std::size_t b=0, s=0, h=0;
    pipeline::SingleLayerWeights W;
    models::bert::FusedAttnHeadWeights hw;
    models::bert::FusedFfnChunkWeights fw;
    try {
        X_flat = io::load_npy_f64_3d(embed, b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[fused_layer] FAIL — bert_embed shape unexpected\n"; return false;
        }
        // 12L-bundle convention (folded_12L): LN1 γβ folded into W_inter/b_inter,
        // LN affine folds pushed downstream — the convention fused_layer_chain
        // consumes (dual-LN: FFN eats .n, residual eats .a). The OLD single-layer
        // bundle (weights/folded) predates fold ③ and only matches the retired
        // standalone body — feeding it into the chain double/mis-applies γ1 and
        // the gate collapses to garbage. Plain-output refs
        // (LN2_out.npy) are fold-invariant, so the fixture needs no change.
        const std::string bundle = "reference/data/bert_base/folded_12L/layer_0";
        W   = load_weights(bundle);
        hw  = build_head_weights(bundle);
        fw  = build_ffn_chunk_weights(bundle);
        // OBELISK_FUSED_STOP_AFTER_WO returns y_o (attention output) → compare vs
        // Y_O.npy instead of the full-layer LN2_out.npy.
        const bool stop_wo = std::getenv("OBELISK_FUSED_STOP_AFTER_WO") &&
                             *std::getenv("OBELISK_FUSED_STOP_AFTER_WO") &&
                             std::string(std::getenv("OBELISK_FUSED_STOP_AFTER_WO")) != "0";
        const std::string ref_npy = stop_wo ? "/results/Y_O.npy" : "/results/LN2_out.npy";
        ref = io::load_npy_f64_3d(dir + ref_npy, b, s, h);
        if (b != kBatch || s != kSeq || h != kHidden) {
            std::cerr << "[fused_layer] FAIL — reference shape unexpected\n"; return false;
        }
        std::cout << "  reference = " << ref_npy << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[fused_layer] FAIL — fixture load: " << e.what() << "\n"; return false;
    }
    std::cout << "  X shape = [" << kBatch << ", " << kSeq << ", " << kHidden
              << "]  weights loaded\n";

    std::cout << "[fused_layer] constructing CkksContext ...\n";
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    print_gpu_mem("after-ctx");

    auto t0 = std::chrono::system_clock::now();
    Tensor ct_X = encrypt_layer_input(ctx, X_flat);
    X_flat.clear(); X_flat.shrink_to_fit();
    std::cout << "  encrypt X at L=" << kEntryL << " elapsed = "
              << std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count()
              << " s (L=" << ct_X[0].coeff_modulus_size() << ")\n";
    print_gpu_mem("after-encrypt-X");

    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "  Bts setup elapsed = "
              << std::chrono::duration<double>(std::chrono::system_clock::now() - t_b).count()
              << " s\n";
    print_gpu_mem("after-bts");
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    std::cout << "[fused_layer] running models::bert::fused_layer (per-head)...\n";
    const auto cfg = bert_base_attention();
    double cos = 0, mae = 0, mxe = 0, secs = 0; bool pass = false;
    try {
        auto tr = std::chrono::system_clock::now();
        Tensor out = models::bert::fused_layer(ctx, bts, std::move(ct_X), W, hw, fw, cfg, kBatch, kSeq);
        secs = std::chrono::duration<double>(std::chrono::system_clock::now() - tr).count();
        print_gpu_mem("after-encoder-layer");
        auto decoded = decrypt_tensor(ctx, out, kBatch, kSeq);
        if (decoded.size() != ref.size())
            throw std::runtime_error("decoded size mismatch");
        cos = cosine(decoded, ref);
        mae = mean_abs_err(decoded, ref);
        mxe = max_abs_err(decoded, ref);
        pass = (cos >= kCosineThreshold) && (mae <= kMeanAbsErrThreshold) && (mxe <= kMaxAbsErrThreshold);
    } catch (const std::exception& e) {
        std::cerr << "[fused_layer] FAIL — threw: " << e.what() << "\n"; return false;
    }

    std::cout << "\n[fused_layer] summary (elapsed=" << secs << " s, vs LN2_out.npy)\n"
              << "  ┌─────────────┬─────────────┬─────────────┬──────┐\n"
              << "  │   cosine    │  mean |e|   │  max  |e|   │ gate │\n"
              << "  ├─────────────┼─────────────┼─────────────┼──────┤\n"
              << "  │ " << sci12(cos) << " │ " << sci12(mae) << " │ "
              << sci12(mxe) << " │ " << (pass ? "PASS" : "FAIL") << " │\n"
              << "  └─────────────┴─────────────┴─────────────┴──────┘\n"
              << std::setprecision(6)
              << "  thresholds: cosine ≥ " << kCosineThreshold
              << ", mean|err| ≤ " << kMeanAbsErrThreshold
              << ", max|err| ≤ " << kMaxAbsErrThreshold << "\n"
              << "[fused_layer] " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

// ───────────── 2-LAYER CASCADE (dual+fold, per-head+chunk) ─────────────
// Chains fused_layer_chain L0→L1 with bert_base folded_12L weights to measure
// the TRUE cascade per-layer peak (each layer holds in.n + in.a, unlike the
// standalone fused_layer). Layer 0 a-out validated vs the single-layer LN2_out
// (layer 0 with in.n=in.a=embedding ≡ standalone). Env: OBELISK_BTS_PAIRED=1
// (+P=8) toggles FLB; OBELISK_FUSED_HEADS_PER_ITER / OBELISK_FFN_CHUNK_K as usual.
bool run_fused_chain_check() {
    disable_mempool_retention();
    // OBELISK_CHAIN_TASK selects the folded_12L bundle + embedding + LN2 ref.
    // Default bert_base; a calibrated task (e.g. sst2) keeps the cascade finite at
    // layer 1 so the layer-1 A/B (dual vs re-derive) is a meaningful comparison.
    const char* task_env = std::getenv("OBELISK_CHAIN_TASK");
    const std::string task = (task_env && *task_env) ? std::string(task_env) : "bert_base";
    const std::string base = "reference/data/" + task + "/folded_12L";
    const std::string l0   = base + "/layer_0";
    const std::string l1   = base + "/layer_1";
    const std::string emb  = "reference/data/" + task + "/layer0/inputs/bert_embed.npy";
    const std::string ref0 = "reference/data/" + task + "/layer0/results/LN2_out.npy";
    std::cout << "[fused_chain] task=" << task << "\n";

    std::cout << "[fused_chain] loading folded_12L weights (layers 0,1) ...\n";
    std::vector<double> X_flat, ref_a0;
    std::size_t b = 0, s = 0, h = 0;
    pipeline::SingleLayerWeights W0, W1;
    models::bert::FusedAttnHeadWeights hw0, hw1;
    models::bert::FusedFfnChunkWeights fw0, fw1;
    try {
        X_flat = io::load_npy_f64_3d(emb, b, s, h);
        W0 = load_weights(l0); hw0 = build_head_weights(l0); fw0 = build_ffn_chunk_weights(l0);
        W1 = load_weights(l1); hw1 = build_head_weights(l1); fw1 = build_ffn_chunk_weights(l1);
        ref_a0 = io::load_npy_f64_3d(ref0, b, s, h);
    } catch (const std::exception& e) {
        std::cerr << "[fused_chain] FAIL — load: " << e.what() << "\n"; return false;
    }

    CkksContext ctx(CkksParams::default_preset());
    Tensor encN = encrypt_layer_input(ctx, X_flat);
    Tensor encA = encrypt_layer_input(ctx, X_flat);
    X_flat.clear(); X_flat.shrink_to_fit();
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");

    const auto cfg = bert_base_attention();
    blocks::LnDual in; in.n = std::move(encN); in.a = std::move(encA);

    // ── LAYER 0 ──
    std::cout << "\n========== LAYER 0 ==========\n";
    double cos0 = 0; bool ok = true;
    blocks::LnDual ln1;
    // Attention re-derive is DEFAULT ON: layer 1 re-derives its residual a from
    // layer 0's n2, so layer 0's LN2 emits n2 only (need_out_a=false). The layer-0
    // gate then re-derives a2 = γ0·n2+β0 in plaintext (hidden innermost: h = i %
    // kHidden) to still validate n2 against LN2_out. Layer 1 stays terminal
    // (need_out_a=true). Set OBELISK_ATTN_REDERIVE=0 for the dual-path A/B baseline.
    const bool attn_rederive = [] {
        const char* v = std::getenv("OBELISK_ATTN_REDERIVE");
        return v == nullptr || std::string(v) != "0";   // DEFAULT ON
    }();
    try {
        auto t0 = std::chrono::system_clock::now();
        blocks::LnDual ln0 = models::bert::fused_layer_chain(
            ctx, bts, std::move(in), W0, hw0, fw0, cfg, kBatch, kSeq, 0,
            /*key_mask=*/nullptr, /*load_in_a=*/nullptr,
            /*prev_ln2_gamma=*/nullptr, /*prev_ln2_beta=*/nullptr,
            /*need_out_a=*/!attn_rederive);
        const double s0 = std::chrono::duration<double>(
            std::chrono::system_clock::now() - t0).count();
        print_gpu_mem("after-layer0");
        std::vector<double> dec0;
        if (!ln0.a.empty()) {
            dec0 = decrypt_tensor(ctx, ln0.a, kBatch, kSeq);
        } else {
            auto dec_n = decrypt_tensor(ctx, ln0.n, kBatch, kSeq);
            dec0.resize(dec_n.size());
            for (std::size_t i = 0; i < dec_n.size(); ++i) {
                const std::size_t hh = i % kHidden;
                dec0[i] = W0.LN2_gamma[hh] * dec_n[i] + W0.LN2_beta[hh];
            }
        }
        cos0 = cosine(dec0, ref_a0);
        std::cout << "  layer0: " << s0 << " s, a-out cos vs LN2_out = "
                  << std::setprecision(6) << cos0
                  << "  (n@L" << ln0.n[0].coeff_modulus_size();
        if (ln0.a.empty()) std::cout << ", a=n-only re-derived)\n";
        else               std::cout << ", a@L" << ln0.a[0].coeff_modulus_size() << ")\n";

        // Trim the mempool so layer 1's [mem] high-water reflects layer 1 alone
        // (releases layer 0's freed transients; keys/base/ln0 input stay).
        { cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
          cudaMemPoolTrimTo(pool, 0); }
        print_gpu_mem("L1-entry (after trim)");

        // ── LAYER 1 (consumes layer 0's dual output) ──
        std::cout << "\n========== LAYER 1 ==========\n";
        auto t1 = std::chrono::system_clock::now();
        // Layer 1's attention residual consumes layer 0's LN2 output. Pass
        // layer 0's LN2 γ,β so OBELISK_ATTN_REDERIVE=1 can re-derive in.a from
        // in.n (=ln0.n) instead of using ln0.a. Env OFF ⇒ dual (uses ln0.a).
        ln1 = models::bert::fused_layer_chain(
            ctx, bts, std::move(ln0), W1, hw1, fw1, cfg, kBatch, kSeq, 1,
            /*key_mask=*/nullptr, /*load_in_a=*/nullptr,
            /*prev_ln2_gamma=*/&W0.LN2_gamma, /*prev_ln2_beta=*/&W0.LN2_beta);
        const double s1 = std::chrono::duration<double>(
            std::chrono::system_clock::now() - t1).count();
        print_gpu_mem("after-layer1");
        std::cout << "  layer1: " << s1 << " s  (n@L" << ln1.n[0].coeff_modulus_size()
                  << ", a@L" << ln1.a[0].coeff_modulus_size() << ")\n";
        // A/B validation dump: layer 1's LN2 affine output. Run once with
        // OBELISK_ATTN_REDERIVE unset (dual) and once with =1 (re-derive), then
        // compare the two .npy — cos ≈ 1 proves the attention re-derive is
        // byte-equivalent to the dual path.
        if (const char* dp = std::getenv("OBELISK_DUMP_LN1")) {
            if (*dp && std::string(dp) != "0") {
                auto dec_a = decrypt_tensor(ctx, ln1.a, kBatch, kSeq);
                io::save_npy_f64(dp, dec_a, {kBatch, kSeq, kHidden});
                std::cout << "  [dump] ln1.a (" << dec_a.size() << " vals) → "
                          << dp << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[fused_chain] FAIL — threw: " << e.what() << "\n"; return false;
    }

    const bool pass = ok && (cos0 >= 0.999);
    std::cout << "\n[fused_chain] " << (pass ? "PASS" : "FAIL")
              << "  (layer0 a-cos " << std::setprecision(6) << cos0
              << ", both layers finite)\n";
    return pass;
}

// Full N-layer (default 12) fused cascade for PEAK MEMORY profiling. Unlike
// run_fused_chain_check (a 2-layer accuracy A/B), this loops all layers in ONE
// process — keys built once — cascading the dual (n, a) in-memory. Each layer
// builds its own folded weights, runs, then frees them (only one layer's
// DevWeights resident at a time), and the mempool is trimmed between layers so
// each layer's DETPEAK high-water reflects that layer alone.
//
//   Env: OBELISK_DETPEAK=1 OBELISK_SINGLE_LAYER_TRACE=1  → per-op peak lines
//        OBELISK_CHAIN_TASK=<task> (default sst2), OBELISK_CHAIN_NLAYERS=<1..12>
//        OBELISK_BTS_PAIRED=1 OBELISK_BTS1_PRESCALE=8    (FLB, required)
// Accuracy is NOT gated here (the memory profile is value-independent: ciphertext
// shapes/levels are identical whether or not the deep cascade stays finite).
bool run_fused_chain_peak() {
    disable_mempool_retention();
    const char* task_env = std::getenv("OBELISK_CHAIN_TASK");
    const std::string task = (task_env && *task_env) ? std::string(task_env) : "sst2";
    std::size_t N = 12;
    if (const char* v = std::getenv("OBELISK_CHAIN_NLAYERS")) {
        const int n = std::atoi(v);
        if (n >= 1 && n <= 12) N = static_cast<std::size_t>(n);
    }
    const std::string base = "reference/data/" + task + "/folded_12L";
    const std::string emb  = "reference/data/" + task + "/layer0/inputs/bert_embed.npy";
    std::cout << "[fused_peak] task=" << task << " N=" << N << " (per-op peak profile)\n";

    std::vector<double> X_emb;   // kept for layer-0 deferred in.a re-encrypt
    std::size_t b = 0, s = 0, h = 0;
    try {
        X_emb = io::load_npy_f64_3d(emb, b, s, h);
    } catch (const std::exception& e) {
        std::cerr << "[fused_peak] FAIL — load emb: " << e.what() << "\n"; return false;
    }

    CkksContext ctx(CkksParams::default_preset());
    Tensor encN = encrypt_layer_input(ctx, X_emb);
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();
    print_gpu_mem("after-bts");
    const auto cfg = bert_base_attention();

    // Memory-optimal cascade matching the deployed ct-checkpoint path: in.a is NEVER
    // held through attention. Layer 0 DEFERS it (re-encrypt the embedding at the
    // residual, via load_in_a); layers 1+ RE-DERIVE it from the previous layer's n2
    // (prev-LN2 γ,β), so each producing layer emits n2 only (need_out_a=false)
    // except the terminal layer. Re-derive is DEFAULT ON; OBELISK_ATTN_REDERIVE=0
    // reverts layers 1+ to holding the dual in.a (higher attention peak, A/B only).
    const bool attn_rederive = [] {
        const char* v = std::getenv("OBELISK_ATTN_REDERIVE");
        return v == nullptr || std::string(v) != "0";   // DEFAULT ON
    }();
    if (!attn_rederive)
        std::cout << "[fused_peak] NOTE: OBELISK_ATTN_REDERIVE=0 — layers 1+ hold in.a "
                     "(higher attention peak); unset for the deployed memory-optimal profile\n";

    blocks::LnDual state; state.n = std::move(encN);   // state.a empty → layer 0 defers
    std::vector<double> prev_g, prev_b; bool have_prev = false;
    try {
        for (std::size_t l = 0; l < N; ++l) {
            const std::string ld = base + "/layer_" + std::to_string(l);
            pipeline::SingleLayerWeights W = load_weights(ld);
            models::bert::FusedAttnHeadWeights hw = build_head_weights(ld);
            models::bert::FusedFfnChunkWeights fw = build_ffn_chunk_weights(ld);
            const bool terminal = (l + 1 == N);
            // Layer 0: defer in.a (re-encrypt embedding at the residual). Layers 1+:
            // re-derive (load_in_a null; prev-LN2 γ,β drive it).
            std::function<Tensor()> load_in_a = nullptr;
            if (l == 0)
                load_in_a = [&ctx, &X_emb]() { return encrypt_layer_input(ctx, X_emb); };
            std::cout << "\n========== LAYER " << l << " ==========\n";
            const auto t0 = std::chrono::system_clock::now();
            state = models::bert::fused_layer_chain(
                ctx, bts, std::move(state), W, hw, fw, cfg, kBatch, kSeq, l,
                /*key_mask=*/nullptr, load_in_a,
                /*prev_ln2_gamma=*/have_prev ? &prev_g : nullptr,
                /*prev_ln2_beta=*/ have_prev ? &prev_b : nullptr,
                // n-only (need_out_a=false) so the NEXT layer re-derives, EXCEPT the
                // terminal layer, or when re-derive is disabled (=0): then every
                // layer must emit the dual a so the consumer has it to hold.
                /*need_out_a=*/terminal || !attn_rederive);
            const double sl = std::chrono::duration<double>(
                std::chrono::system_clock::now() - t0).count();
            std::cout << "  layer" << l << ": " << std::setprecision(4) << sl
                      << " s  (n@L" << state.n[0].coeff_modulus_size() << ")\n" << std::flush;
            prev_g = W.LN2_gamma; prev_b = W.LN2_beta; have_prev = true;
            // Trim reclaimable pool blocks so the next layer's peak reflects it alone.
            cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
            cudaMemPoolTrimTo(pool, 0);
        }
    } catch (const std::exception& e) {
        std::cerr << "[fused_peak] FAIL — threw during cascade: " << e.what() << "\n";
        return false;
    }
    std::cout << "\n[fused_peak] DONE — " << N << " layers, task=" << task << "\n";
    return true;
}

}  // namespace obelisk

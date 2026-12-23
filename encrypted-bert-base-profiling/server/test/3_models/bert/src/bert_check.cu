// The 12-layer encrypted cascade, one process per step (run.sh drives them).
//
// Client and server are separate processes; only the client holds the secret key.
//
//   client  --bert-keygen --task t          draw the secret key (he_chain/keys/,
//                                           client only) and write every evaluation
//                                           key the server needs (he_chain/eval_keys/)
//   client  --bert-encrypt-input --task t   encrypt the layer-0 input → he_chain/ct/input_{n,a}
//   server  --bert-step i --task t          load the evaluation keys (no secret key),
//                                           load the input ciphertext (layer 0: the
//                                           client's; else layer{i-1}_out_n), run layer i,
//                                           save layer{i}_out_n as ciphertext
//   client  --bert-decrypt-layer i --task t decrypt layer i's output → layer{i}_he_{n,a}.npy,
//                                           its deviation from the plaintext reference
//                                           → results_ct.csv
//   server  --bert-head --task t            pooler, tanh and classifier on ciphertext
//   client  --bert-decrypt-logits --task t  decrypt the logits
//
// The server role is enforced by CkksContext: a server-role context never
// generates or loads a secret key, and any request for one aborts.
//
// Single-process harness checks (client role, they encrypt and decrypt their own
// data): --ct-roundtrip-save/-load, --bert-ffn-sweep, --cls-head, --qkt-score.

#include "bert_check.cuh"

#include "attention_config.cuh"
#include "bert_model.cuh"        // models::bert::load_folded_layer
#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "cls_head.cuh"          // pipeline::cls_head / ClsHeadWeights
#include "codec.cuh"
#include "ct_io.cuh"             // io::save_tensor / load_tensor
#include "fused_layer.cuh"       // models::bert::fused_layer_chain
#include "fused_layer_check.cuh" // build_head_weights / build_ffn_chunk_weights
#include "ffn_intermediate.cuh"  // pipeline::ffn_intermediate (FFN-only sweep)
#include "ffn_gelu.cuh"          // pipeline::ffn_gelu
#include "ffn_final.cuh"         // pipeline::ffn_final
#include "ffn_residual_addition.cuh" // pipeline::ffn_residual_addition
#include "matmul_ptct.cuh"       // blocks::matmul_ptct_accumulate
#include "bias_add.cuh"          // blocks::bias_add_inplace
#include "ln_output.cuh"         // blocks::LnDual
#include "npy.cuh"
#include "single_layer.cuh"      // pipeline::single_layer_chain
#include "softmax_exp_c_table.cuh"  // blocks::set_softmax_exp_c_table

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>               // std::getenv
#include <memory>                // std::make_shared (OBELISK_STEP_PRELOAD)
#include <filesystem>
#include <fstream>
#include <system_error>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

// Key-switch time census accessors (defined in phantom-fhe-patch/src/evaluate.cu).
// Report total / BTS-internal / ex-BTS key-switch GPU time as a fraction of the
// device-synced layer latency. Inert unless OBELISK_KS_CENSUS is set.
extern "C" __attribute__((visibility("default"))) int  obelisk_ks_enabled();
extern "C" __attribute__((visibility("default"))) void obelisk_ks_reset();
extern "C" __attribute__((visibility("default"))) double obelisk_ks_total_ms();
extern "C" __attribute__((visibility("default"))) double obelisk_ks_bts_ms();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_ks_count();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_ks_count_bts();
extern "C" __attribute__((visibility("default"))) int obelisk_cat_n();
extern "C" __attribute__((visibility("default"))) double obelisk_cat_ms(int cat);
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_cat_count(int cat);
extern "C" __attribute__((visibility("default"))) int obelisk_ntt_enabled();
extern "C" __attribute__((visibility("default"))) double obelisk_ntt_ms();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_ntt_count();
// Single-key-switch sub-step census (defined in phantom-fhe-patch/src/eval_key_switch.cu).
// Times the four internal phases of every keyswitch_inplace so their sum gives the
// average composition of ONE key-switch. Inert unless OBELISK_KS_SUBSTEP is set.
// Sub-cat ids: 0=modup 1=innerprod 2=moddown 3=addct.
extern "C" __attribute__((visibility("default"))) int  obelisk_kssub_enabled();
extern "C" __attribute__((visibility("default"))) void obelisk_kssub_reset();
extern "C" __attribute__((visibility("default"))) int  obelisk_kssub_n();
extern "C" __attribute__((visibility("default"))) double obelisk_kssub_ms(int cat);
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_kssub_count(int cat);

namespace obelisk {

namespace {

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;
constexpr std::size_t kEntryL = 15;

// ── disk layout for the ciphertext cascade ─────────────────────────────────
//   he_chain/keys/secret_key.txt          client only (--bert-keygen)
//   he_chain/eval_keys/                   evaluation keys, written by the client,
//                                         read by the server (CkksContext::load_eval_keys)
//   he_chain/ct/input_{n,a}.ctbin          layer-0 input, encrypted by the client
//   he_chain/ct/layer{i}_out_n.ctbin       (overwritten — only LATEST kept)
//   he_chain/ct/layer{i}_out_a.ctbin       (dual checkpoint only)
//   he_chain/layer{i}_server.txt           the server step's time and peak memory
std::string secret_key_path(const std::string& chain_dir) {
    return chain_dir + "/keys/secret_key.txt";
}
std::string eval_key_dir(const std::string& chain_dir) {
    return chain_dir + "/eval_keys";
}
std::string input_ct_path(const std::string& chain_dir, char na) {
    return chain_dir + "/ct/input_" + na + ".ctbin";
}
std::string ct_out_path(const std::string& chain_dir, std::size_t layer, char na) {
    return chain_dir + "/ct/layer" + std::to_string(layer) + "_out_" + na + ".ctbin";
}
std::string server_record_path(const std::string& chain_dir, std::size_t layer) {
    return chain_dir + "/layer" + std::to_string(layer) + "_server.txt";
}

// run_cls_head_gate gate thresholds — named so the boolean checks and the
// printed "(gate ≤ …)" strings can't drift apart.
constexpr double      kClsHeadMaxAbsGate = 5e-2;
constexpr double      kClsHeadCosGate    = 0.9999;
constexpr std::size_t kClsHeadMaxFlips   = 2;

void print_gpu_mem(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double free_g  = free_b  / (1024.0 * 1024.0 * 1024.0);
    const double total_g = total_b / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  [mem " << tag << "] used="
              << std::fixed << std::setprecision(2) << (total_g - free_g)
              << " GiB  free=" << free_g << " GiB\n" << std::defaultfloat;
}

// Peak DEVICE memory ACTUALLY allocated, not the driver's "used" (which counts
// pool blocks the allocator retains after a free). phantom allocates through
// cudaMallocAsync, so the pool's UsedMemHigh watermark is the real peak.
void reset_peak_mem() {
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    uint64_t zero = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
    phantom::util::combined_used_high() = 0;   // OBELISK_BTS_OUTPUT_POOL=1 only
}

double peak_mem_gib() {
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    uint64_t high = 0;
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &high);
    // With the bootstrap output pool (OBELISK_BTS_OUTPUT_POOL=1) the live
    // footprint spans two pools: report the high-water of their sum.
    if (phantom::util::tracked_extra_pool() != nullptr)
        high = std::max<uint64_t>(high, phantom::util::combined_used_high());
    return static_cast<double>(high) / (1024.0 * 1024.0 * 1024.0);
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
bool all_finite(const std::vector<double>& x) {
    for (double v : x) if (!std::isfinite(v)) return false;
    return true;
}

std::vector<double> load_3d_checked(const std::string& path) {
    std::size_t b = 0, s = 0, h = 0;
    auto data = io::load_npy_f64_3d(path, b, s, h);
    if (b != kBatch || s != kSeq || h != kHidden) {
        throw std::runtime_error(path + ": shape [" + std::to_string(b) + "," +
            std::to_string(s) + "," + std::to_string(h) + "] != [256,128,768]");
    }
    return data;
}

// Encrypt a [batch, seq, hidden] flat tensor into 768 column-packed ct at L=15.
// Same encode-at-target-level idiom as single_layer_check (keeps the small RNS
// buffer from the start). Client operation: needs the secret key.
Tensor encrypt_at_entry(CkksContext& ctx, const std::vector<double>& X_flat,
                        std::size_t entry_L = kEntryL) {
    constexpr std::size_t kSlotCount = kBatch * kSeq;

    // Chain index 1 is the top data level (no special primes): kMaxL primes.
    const std::size_t kMaxL = ctx.context().get_context_data(1).parms().coeff_modulus().size();
    const std::size_t kEntryChainIndex = 1 + (kMaxL - entry_L);

    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);

    Tensor ct(kHidden);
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
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct[h]);
        if ((h + 1) % 128 == 0) cudaMemPoolTrimTo(pool, 0);
    }
    cudaMemPoolTrimTo(pool, 0);
    return ct;
}

std::string sci(double v) {
    std::ostringstream os;
    os << std::scientific << std::setprecision(6) << v;
    return os.str();
}

// Fixed-point, self-contained (own stream — doesn't inherit std::cout's
// ambient precision/format flags, unlike printing a bare double literal).
std::string fix(double v, int prec = 4) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

// Load the per-task attention padding mask [batch, seq] and build the softmax
// KEY-position slot-packed vector: key_mask[sk·batch + b] = mask[b, key=sk]. This is
// exactly the layout softmax2_l13/softmax_l13 expect (the block rotates it per query
// offset internally). The BERT attention mask is layer-INDEPENDENT, so one mask
// serves every layer of the cascade. Source preference:
//   1. <task>/cascade_ref/mask.npy        (general)
//   2. <task>/cascade_ref/layer2_mask.npy (existing sm2 fixture, identical content)
// Returns empty (→ unmasked) only if neither exists. Masking is REQUIRED for the
// real cascade (−43pp without it); a warning is printed if it falls through.
std::vector<double> load_key_mask_slots(const std::string& casc_dir, bool& have_mask) {
    have_mask = false;
    std::vector<double> mask_slots;
    const std::string paths[] = {casc_dir + "/mask.npy",
                                 casc_dir + "/layer2_mask.npy"};
    for (const std::string& p : paths) {
        try {
            auto arr = io::load_npy_f64(p);
            if (arr.shape.size() != 2 ||
                arr.shape[0] != kBatch || arr.shape[1] != kSeq) {
                std::cerr << "[bert-step] WARN — " << p << " shape mismatch ("
                          << "expected [" << kBatch << "," << kSeq << "]); skipping\n";
                continue;
            }
            mask_slots.assign(kBatch * kSeq, 0.0);
            for (std::size_t b = 0; b < kBatch; ++b)
                for (std::size_t sk = 0; sk < kSeq; ++sk)
                    mask_slots[sk * kBatch + b] = arr.data[b * kSeq + sk];
            have_mask = true;
            std::size_t nreal = 0;
            for (double v : mask_slots) if (v != 0.0) ++nreal;
            std::cout << "  loaded key mask from " << p << " → " << nreal << "/"
                      << (kBatch * kSeq) << " real key slots ("
                      << std::fixed << std::setprecision(1)
                      << (100.0 * static_cast<double>(nreal) /
                          static_cast<double>(kBatch * kSeq))
                      << "%)\n" << std::defaultfloat;
            return mask_slots;
        } catch (const std::exception&) {
            // try next candidate
        }
    }
    std::cerr << "[bert-step] WARN — no attention mask fixture (mask.npy / "
                 "layer2_mask.npy) in " << casc_dir
              << "; running UNMASKED (cascade accuracy will be wrong: −43pp)\n";
    return mask_slots;
}

// Deterministic pseudo-random [batch,seq,hidden] tensor for the ct round-trip
// test. Same `seed` ⇒ identical tensor across processes, so process B can
// reconstruct the original to compare against the disk round-trip.
std::vector<double> deterministic_tensor(std::uint64_t seed) {
    const std::size_t total = kBatch * kSeq * kHidden;
    std::vector<double> X(total);
    std::uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
    for (std::size_t i = 0; i < total; ++i) {
        // SplitMix64 — cheap, deterministic, no <random> seeding subtleties.
        s += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z =  z ^ (z >> 31);
        // map to ~[-1, 1)
        X[i] = (static_cast<double>(z >> 11) / static_cast<double>(1ull << 53)) * 2.0 - 1.0;
    }
    return X;
}

// Load the per-(layer,head) softmax exp_c calibration table
// (<task>/softmax_exp_c.npy, float64 [12,12] row-major) and install it as the
// process-global table for both softmax blocks. exp_c is softmax-scale-invariant
// and mask-folded → LEVEL-FREE (no extra BTS/rescale). If the file is absent the
// blocks fall back to the global sm1_exp_c()/sm2_exp_c() (back-compat). Prints a
// one-line confirmation incl. the worst-head value for `layer_id` (sanity).
void load_softmax_exp_c_table(const std::string& task,
                              const std::string& data_root,
                              std::size_t layer_id) {
    const std::string path = data_root + "/" + task + "/softmax_exp_c.npy";
    try {
        auto arr = io::load_npy_f64(path);
        if (arr.shape.size() != 2 || arr.shape[0] != 12 || arr.shape[1] != 12) {
            std::cerr << "[bert-step] WARN — " << path << " shape is not [12,12]"
                      << "; skipping per-head exp_c (global fallback)\n";
            return;
        }
        blocks::set_softmax_exp_c_table(arr.data.data());
        // Report the row for the current layer + its worst (max) head value.
        const std::size_t base = (layer_id < 12 ? layer_id : 0) * 12;
        double worst = arr.data[base];
        std::size_t worst_h = 0;
        for (std::size_t h = 1; h < 12; ++h) {
            if (arr.data[base + h] > worst) { worst = arr.data[base + h]; worst_h = h; }
        }
        std::cout << "  loaded per-head exp_c table from " << path
                  << " — layer " << layer_id << " worst head h" << worst_h
                  << " exp_c=" << std::fixed << std::setprecision(3) << worst
                  << std::defaultfloat << "\n";
    } catch (const std::exception&) {
        std::cout << "  no per-head exp_c table (" << path
                  << ") — using global sm1/sm2 exp_c fallback\n";
        blocks::set_softmax_exp_c_table(nullptr);
    }
}

}  // namespace

// ── --bert-keygen (client) ─────────────────────────────────────────────────
// The client's one-time key generation. Draws the secret key and writes it to
// he_chain/keys/ (stays with the client), then writes every evaluation key the
// server needs to he_chain/eval_keys/: relinearization, the Galois keys (the
// bootstrap set, which also serves every rotation of all 12 layers) and, with
// SSE, the two sparse-secret switching keys (main -> sparse restricted to
// q0·P, sparse -> main; the sparse secret is drawn here and discarded). No
// public key: the server encrypts nothing.
bool run_bert_keygen(const std::string& task) {
    disable_mempool_retention();
    const std::string chain_dir = "server/data/" + task + "/he_chain";
    const std::string sk_path   = secret_key_path(chain_dir);
    const std::string evk_dir   = eval_key_dir(chain_dir);

    std::cout << "================================================================\n"
              << "  bert-keygen  task=" << task << "  (client)\n"
              << "================================================================\n";
    try {
        const auto t0 = std::chrono::steady_clock::now();
        CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
        ctx.save_secret_key(sk_path);
        (void)ctx.relin_key();
        BtsKeys keys = Bts::generate_keys(ctx);
        const double gen_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        ctx.save_eval_keys(evk_dir, &keys.galois,
                           keys.sse ? &keys.sse_to_sparse : nullptr,
                           keys.sse ? &keys.sse_to_dense  : nullptr);
        const double all_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::uintmax_t bytes = 0;
        for (const auto& e : std::filesystem::directory_iterator(evk_dir))
            if (e.is_regular_file()) bytes += e.file_size();
        std::cout << "  secret key            → " << sk_path << "  (client only)\n"
                  << "  evaluation keys       → " << evk_dir << "  ("
                  << ctx.context().key_galois_tool_->galois_elts().size() << " Galois keys, relin"
                  << (keys.sse ? ", 2 SSE switching keys" : "") << "; "
                  << std::fixed << std::setprecision(2) << bytes / 1073741824.0 << " GiB)\n"
                  << "  generated in " << std::setprecision(1) << gen_s << " s, written in "
                  << (all_s - gen_s) << " s\n" << std::defaultfloat;
    } catch (const std::exception& e) {
        std::cerr << "[bert-keygen] FAIL — " << e.what() << "\n";
        return false;
    }
    std::cout << "[bert-keygen] PASS\n";
    return true;
}

// ── --bert-encrypt-input (client) ───────────────────────────────────────────
// Encrypts the layer-0 input (cascade_ref/embedding.npy) under the client's
// secret key: n at L=15 (the layer entry level) and the residual operand a at
// L=4 (it joins only at the attention residual, which runs at that level).
bool run_bert_encrypt_input(const std::string& task) {
    disable_mempool_retention();
    const std::string casc_dir  = "server/data/" + task + "/cascade_ref";
    const std::string chain_dir = "server/data/" + task + "/he_chain";
    std::cout << "================================================================\n"
              << "  bert-encrypt-input  task=" << task << "  (client)\n"
              << "================================================================\n";
    try {
        CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
        ctx.load_secret_key(secret_key_path(chain_dir));
        const std::vector<double> emb = load_3d_checked(casc_dir + "/embedding.npy");
        {
            Tensor n = encrypt_at_entry(ctx, emb);
            io::save_tensor(input_ct_path(chain_dir, 'n'), n);
            std::cout << "  n at L=" << n[0].coeff_modulus_size() << " → "
                      << input_ct_path(chain_dir, 'n') << "\n";
        }
        Tensor a = encrypt_at_entry(ctx, emb, /*entry_L=*/4);
        io::save_tensor(input_ct_path(chain_dir, 'a'), a);
        std::cout << "  a at L=" << a[0].coeff_modulus_size() << " → "
                  << input_ct_path(chain_dir, 'a') << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[bert-encrypt-input] FAIL — " << e.what() << "\n";
        return false;
    }
    std::cout << "[bert-encrypt-input] PASS\n";
    return true;
}

// ── --bert-step i (server) ──────────────────────────────────────────────────
// One encoder layer on ciphertext. A server-role process: it loads the
// evaluation keys the client wrote and never holds a secret key; it decrypts
// nothing (the client's --bert-decrypt-layer does, in its own process).
bool run_bert_step(std::size_t layer_id, const std::string& task) {
    disable_mempool_retention();

    const std::string data_root  = "server/data";
    const std::string casc_dir   = data_root + "/" + task + "/cascade_ref";
    const std::string chain_dir  = data_root + "/" + task + "/he_chain";
    const char* tag = "bert-step";

    std::cout << "================================================================\n"
              << "  " << tag << "  layer=" << layer_id << "  task=" << task
              << "  (server: evaluation keys only, no secret key)\n"
              << "================================================================\n";

    // ── 1. weights + mask (plaintext) ──────────────────────────────────────
    pipeline::SingleLayerWeights W;
    try {
        W = models::bert::load_folded_layer(task, layer_id, data_root);
    } catch (const std::exception& e) {
        std::cerr << "[" << tag << "] FAIL — weight load: " << e.what() << "\n";
        return false;
    }
    bool have_mask = false;
    std::vector<double> key_mask_slots = load_key_mask_slots(casc_dir, have_mask);
    const std::vector<double>* key_mask = have_mask ? &key_mask_slots : nullptr;

    // Per-(layer,head) softmax exp_c calibration (level-free, mask-folded). Must
    // be installed before the layer runs; each --bert-step is a separate
    // process so we (re)load it every invocation. Absent file → global fallback.
    load_softmax_exp_c_table(task, data_root, layer_id);

    // ── 2. server context + the client's evaluation keys, BTS ──────────────
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::server);
    double key_s = 0.0;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t bytes = ctx.load_eval_keys(
            eval_key_dir(chain_dir),
            CkksContext::kRelin | CkksContext::kGalois | CkksContext::kSse);
        key_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  no secret key in this process; loaded " << std::fixed
                  << std::setprecision(2) << bytes / 1073741824.0 << " GiB of evaluation keys from "
                  << eval_key_dir(chain_dir) << " in " << std::setprecision(1) << key_s << " s\n"
                  << std::defaultfloat;
    } catch (const std::exception& e) {
        std::cerr << "[" << tag << "] FAIL — load evaluation keys: " << e.what() << "\n";
        return false;
    }
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    print_gpu_mem("after-bts");
    reset_peak_mem();   // measure the layer's peak, not key loading/bootstrap setup

    // ── 3. obtain input (n,a) as ciphertext ────────────────────────────────
    // Residual RE-DERIVE (DEFAULT ON, matches fused_layer.cu): the cascade keeps an
    // n-only checkpoint and reconstructs each layer's attention-residual a IN-HE from
    // the previous layer's n (its LN2 γ,β) at the residual, mirroring the FFN
    // re-derive. Halves checkpoint disk at no latency cost — a is never decrypted,
    // re-encrypted, or stored. Layer 0 has no producing LN2, so it loads the
    // client's encrypted residual operand (input_a, L=4) when the residual needs it.
    // OBELISK_ATTN_REDERIVE=0 reverts to the dual (n,a) checkpoint, and then the
    // residual operand a (layer 0: input_a; later: the previous layer's _a) is
    // loaded here, before the layer timer, and stays resident in device memory
    // through the layer (drained to L=2 at entry), with no disk read inside the
    // timed region (README.md).
    const bool attn_rederive = [] {
        const char* v = std::getenv("OBELISK_ATTN_REDERIVE");
        return v == nullptr || std::string(v) != "0";
    }();
    // OBELISK_STEP_PRELOAD=1 (measurement, default off; README.md): no disk read
    // inside the layer timer. The per-head / per-chunk weights are built before
    // the timer, and a deferred residual operand (layer 0's input_a under the
    // default re-derivation) is read into host memory here and only copied to the
    // device where the layer needs it. Unset: as shipped (both inside the timer).
    const bool step_preload = [] {
        const char* v = std::getenv("OBELISK_STEP_PRELOAD");
        return v && *v && std::string(v) != "0";
    }();
    blocks::LnDual in;
    std::function<Tensor()> load_in_a;                     // null ⇒ in.a re-derived
    pipeline::SingleLayerWeights W_prev;                   // producing layer's γ,β source
    const std::vector<double>* prev_ln2_gamma = nullptr;
    const std::vector<double>* prev_ln2_beta  = nullptr;
    try {
        if (layer_id == 0 && !attn_rederive) {
            in.n = io::load_tensor(input_ct_path(chain_dir, 'n'), ctx);
            in.a = io::load_tensor(input_ct_path(chain_dir, 'a'), ctx);
            std::cout << "  loaded the client's encrypted input n and a (in.a RESIDENT, "
                         "OBELISK_ATTN_REDERIVE=0)\n";
        } else if (layer_id == 0 && step_preload) {
            in.n = io::load_tensor(input_ct_path(chain_dir, 'n'), ctx);
            auto a_file = std::make_shared<io::HostTensorFile>(
                io::read_tensor_file(input_ct_path(chain_dir, 'a')));
            load_in_a = [&ctx, a_file]() { return io::load_tensor(*a_file, ctx); };
            std::cout << "  loaded the client's encrypted input n (in.a DEFERRED to residual, "
                         "file in host memory: OBELISK_STEP_PRELOAD=1)\n";
        } else if (layer_id == 0) {
            in.n = io::load_tensor(input_ct_path(chain_dir, 'n'), ctx);
            const std::string a_path = input_ct_path(chain_dir, 'a');
            load_in_a = [&ctx, a_path]() { return io::load_tensor(a_path, ctx); };
            std::cout << "  loaded the client's encrypted input n (in.a DEFERRED to residual)\n";
        } else if (attn_rederive) {
            in.n = io::load_tensor(ct_out_path(chain_dir, layer_id - 1, 'n'), ctx);
            // Re-derive in.a from in.n via the producing layer's LN2 γ,β (no a load).
            W_prev = models::bert::load_folded_layer(task, layer_id - 1, data_root);
            prev_ln2_gamma = &W_prev.LN2_gamma;
            prev_ln2_beta  = &W_prev.LN2_beta;
            std::cout << "  loaded in.n ct from layer " << (layer_id - 1)
                      << " (in.a RE-DERIVED from n — n-only checkpoint)\n";
        } else {
            in.n = io::load_tensor(ct_out_path(chain_dir, layer_id - 1, 'n'), ctx);
            in.a = io::load_tensor(ct_out_path(chain_dir, layer_id - 1, 'a'), ctx);
            std::cout << "  loaded in.n and in.a ct from layer " << (layer_id - 1)
                      << " (in.a RESIDENT — dual checkpoint, OBELISK_ATTN_REDERIVE=0)\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "[" << tag << "] FAIL — input load: " << e.what() << "\n";
        return false;
    }
    std::cout << "  input n at L=" << in.n[0].coeff_modulus_size()
              << (prev_ln2_gamma ? " (in.a re-derived)\n"
                                 : (load_in_a ? " (in.a deferred)\n" : " (in.a resident)\n"));
    // ── 4. run + time ──────────────────────────────────────────────────────
    const std::string folded_dir = data_root + "/" + task +
        "/folded_12L/layer_" + std::to_string(layer_id);
    models::bert::FusedAttnHeadWeights hw_pre;   // OBELISK_STEP_PRELOAD only
    models::bert::FusedFfnChunkWeights fw_pre;
    if (step_preload) {
        try {
            hw_pre = build_head_weights(folded_dir);
            fw_pre = build_ffn_chunk_weights(folded_dir);
        } catch (const std::exception& e) {
            std::cerr << "[" << tag << "] FAIL — weight preload: " << e.what() << "\n";
            return false;
        }
        std::cout << "  per-head / per-chunk weights built before the layer timer "
                     "(OBELISK_STEP_PRELOAD=1)\n";
    }
    const auto cfg = bert_base_attention();
    blocks::LnDual out;
    double secs = 0.0;
    const bool ks_on = obelisk_ks_enabled() != 0;
    const bool sub_on = obelisk_kssub_enabled() != 0;
    try {
        // When the key-switch census is on, device-sync + reset so the census and
        // the layer timer share the same start, and sync again before reading the
        // stopwatch so `secs` is a true device-synced layer latency (the fraction
        // denominator). Env-gated → the deploy timing path is untouched.
        if (ks_on || sub_on) { cudaDeviceSynchronize(); }
        if (ks_on) obelisk_ks_reset();
        if (sub_on) obelisk_kssub_reset();
        auto t0 = std::chrono::system_clock::now();
        // The fused chain is the only cascade layer implementation
        // (pipeline::single_layer_chain survives only in its own pipeline-level
        // tests). All optimizations are env-toggled inside it.
        models::bert::FusedAttnHeadWeights hw;
        models::bert::FusedFfnChunkWeights fw;
        if (step_preload) {
            hw = std::move(hw_pre);
            fw = std::move(fw_pre);
        } else {
            hw = build_head_weights(folded_dir);
            fw = build_ffn_chunk_weights(folded_dir);
        }
        out = models::bert::fused_layer_chain(ctx, bts, std::move(in), W, hw, fw,
                                              cfg, kBatch, kSeq, layer_id, key_mask,
                                              load_in_a, prev_ln2_gamma, prev_ln2_beta,
                                              /*need_out_a=*/!attn_rederive);   // n-only cascade
        if (ks_on || sub_on) cudaDeviceSynchronize();
        secs = std::chrono::duration<double>(
                   std::chrono::system_clock::now() - t0).count();
    } catch (const std::exception& e) {
        std::cerr << "[" << tag << "] FAIL — fused_layer_chain threw: " << e.what() << "\n";
        return false;
    }
    std::cout << "  layer elapsed = " << std::fixed << std::setprecision(1)
              << secs << " s   peak allocated = " << std::setprecision(2)
              << peak_mem_gib() << " GiB\n";
    std::cout << "  fused_layer_chain elapsed = " << std::fixed
              << std::setprecision(1) << secs << " s"
              << "  (out.n L=" << out.n[0].coeff_modulus_size();
    if (!out.a.empty()) std::cout << ", out.a L=" << out.a[0].coeff_modulus_size();
    else                std::cout << ", out.a n-only";
    std::cout << ")\n" << std::defaultfloat;

    // ── primitive-latency census (OBELISK_KS_CENSUS=1) ─────────────────────
    if (ks_on) {
        cudaDeviceSynchronize();
        const double layer_ms = secs * 1000.0;
        auto pct = [&](double ms) { return layer_ms > 0 ? 100.0 * ms / layer_ms : 0.0; };

        // Category ids mirror the enum in phantom-fhe-patch/src/evaluate.cu:
        // 0=KS_BTS 1=KS_EXBTS 2=MUL_CT 3=MUL_PT 4=RESCALE 5=MODSWITCH 6=ADD.
        const int NC = obelisk_cat_n();
        double cat_ms[16] = {0}; unsigned long long cat_n[16] = {0};
        double sum_ms = 0.0;
        for (int c = 0; c < NC && c < 16; ++c) {
            cat_ms[c] = obelisk_cat_ms(c);
            cat_n[c]  = obelisk_cat_count(c);
            sum_ms += cat_ms[c];
        }
        const double ks_tot = cat_ms[0] + cat_ms[1];
        const double resid_ms = layer_ms - sum_ms;

        std::cout << std::defaultfloat << std::setprecision(4)
                  << "\n[ks-census] layer " << layer_id
                  << "  (GPU-event key-switch time; serial default-stream)\n"
                  << "[ks-census] layer latency (device-synced) = " << secs << " s\n"
                  << "[ks-census] total  KS = " << ks_tot / 1000.0 << " s  = " << pct(ks_tot) << " % of layer\n"
                  << "[ks-census]   bts  KS = " << cat_ms[0] / 1000.0 << " s  = " << pct(cat_ms[0]) << " % of layer\n"
                  << "[ks-census] exbts  KS = " << cat_ms[1] / 1000.0 << " s  = " << pct(cat_ms[1]) << " % of layer\n";

        // Full additive breakdown (should sum to ~100% with residual).
        auto emit = [&](const char* name, double ms, unsigned long long n) {
            std::cout << "[breakdown] " << std::left << std::setw(14) << name << std::right
                      << std::setw(10) << ms / 1000.0 << " s  " << std::setw(8) << pct(ms) << " %"
                      << "   count=" << n
                      << "   avg=" << (n ? ms / static_cast<double>(n) : 0.0) << " ms\n";
        };
        std::cout << "\n[breakdown] layer " << layer_id << "  full additive latency census (Σ + residual = 100%)\n";
        emit("key-switch", ks_tot, cat_n[0] + cat_n[1]);
        std::cout << "[breakdown]   (bts-KS)     " << std::right << std::setw(10) << cat_ms[0]/1000.0
                  << " s  " << std::setw(8) << pct(cat_ms[0]) << " %   count=" << cat_n[0] << "\n";
        std::cout << "[breakdown]   (exbts-KS)   " << std::right << std::setw(10) << cat_ms[1]/1000.0
                  << " s  " << std::setw(8) << pct(cat_ms[1]) << " %   count=" << cat_n[1] << "\n";
        emit("multiply", cat_ms[2] + cat_ms[3], cat_n[2] + cat_n[3]);
        std::cout << "[breakdown]   (mul ct*ct)  " << std::right << std::setw(10) << cat_ms[2]/1000.0
                  << " s  " << std::setw(8) << pct(cat_ms[2]) << " %   count=" << cat_n[2] << "\n";
        std::cout << "[breakdown]   (mul pt*ct)  " << std::right << std::setw(10) << cat_ms[3]/1000.0
                  << " s  " << std::setw(8) << pct(cat_ms[3]) << " %   count=" << cat_n[3] << "\n";
        emit("rescale", cat_ms[4], cat_n[4]);
        emit("modswitch", cat_ms[5], cat_n[5]);
        emit("add/linear", cat_ms[6], cat_n[6]);
        emit("residual", resid_ms, 0);
        std::cout << "[breakdown] SUM(cats)=" << sum_ms/1000.0 << " s (" << pct(sum_ms)
                  << " %) ; layer=" << secs << " s (100%)\n";

        // Overlapping NTT metric (not additive with the categories above).
        if (obelisk_ntt_enabled()) {
            const double ntt_ms = obelisk_ntt_ms();
            const unsigned long long ntt_c = obelisk_ntt_count();
            std::cout << "[breakdown] --- OVERLAPPING (nested inside key-switch/rescale/multiply; NOT additive) ---\n"
                      << "[breakdown] NTT+iNTT     " << std::right << std::setw(10) << ntt_ms/1000.0
                      << " s  " << std::setw(8) << pct(ntt_ms) << " %   launches=" << ntt_c
                      << "   avg=" << (ntt_c ? ntt_ms/static_cast<double>(ntt_c) : 0.0) << " ms\n";
        }
        std::cout << std::flush;
    }

    // ── single-key-switch sub-step census (OBELISK_KS_SUBSTEP=1) ────────────
    // Decomposes the internal cost of ONE key-switch: modup / inner-prod /
    // moddown / add-to-ct, summed over every switch in the layer. The four
    // buckets are the average composition of a single key-switch.
    if (sub_on) {
        cudaDeviceSynchronize();
        static const char* SUBN[4] = {"modup (RNS-decomp + iNTT/BConv/NTT up)",
                                      "inner-prod (digits . evk, pointwise MAD)",
                                      "moddown x2 (iNTT/BConv/NTT down + scale)",
                                      "add-to-ct x2 (accumulate into ct)"};
        const int NS = obelisk_kssub_n();
        double s_ms[8] = {0}; unsigned long long s_n[8] = {0}; double s_sum = 0.0;
        for (int c = 0; c < NS && c < 8; ++c) {
            s_ms[c] = obelisk_kssub_ms(c);
            s_n[c]  = obelisk_kssub_count(c);
            s_sum  += s_ms[c];
        }
        auto spct = [&](double ms) { return s_sum > 0 ? 100.0 * ms / s_sum : 0.0; };
        std::cout << "\n[ks-substep] layer " << layer_id
                  << "  internal composition of ONE key-switch"
                  << "  (Σ sub-phases over all switches = one average KS)\n";
        for (int c = 0; c < NS && c < 8; ++c) {
            std::cout << "[ks-substep] " << std::left << std::setw(42) << SUBN[c] << std::right
                      << std::fixed << std::setprecision(3)
                      << std::setw(10) << s_ms[c] / 1000.0 << " s  "
                      << std::setw(7) << std::setprecision(2) << spct(s_ms[c]) << " %"
                      << "   count=" << s_n[c]
                      << "   avg=" << std::setprecision(5)
                      << (s_n[c] ? s_ms[c] / static_cast<double>(s_n[c]) : 0.0) << " ms\n";
        }
        std::cout << "[ks-substep] Σ key-switch = " << std::setprecision(3) << s_sum / 1000.0
                  << " s over " << s_n[0] << " switches"
                  << "   avg KS = " << std::setprecision(5)
                  << (s_n[0] ? s_sum / static_cast<double>(s_n[0]) : 0.0) << " ms\n"
                  << std::defaultfloat << std::flush;
    }

    // ── 5. SAVE the output ciphertext (overwrite latest) ───────────────────
    try {
        io::save_tensor(ct_out_path(chain_dir, layer_id, 'n'), out.n);
        if (!out.a.empty())   // n-only under re-derive; a saved only in dual mode
            io::save_tensor(ct_out_path(chain_dir, layer_id, 'a'), out.a);
    } catch (const std::exception& e) {
        std::cerr << "[" << tag << "] FAIL — save output ciphertext: "
                  << e.what() << "\n";
        return false;
    }
    std::cout << "  saved output ciphertext → "
              << ct_out_path(chain_dir, layer_id, 'n')
              << (out.a.empty() ? " (n-only)\n" : " (+ _a)\n");

    // ── 6. record time and peak for the client's per-layer CSV row ─────────
    {
        std::ofstream rec(server_record_path(chain_dir, layer_id), std::ios::trunc);
        rec << std::fixed << std::setprecision(1) << secs << " "
            << std::setprecision(2) << peak_mem_gib() << " "
            << std::setprecision(1) << key_s << "\n";
    }
    std::cout << "[" << tag << " " << layer_id << "] done (decryption and the deviation from "
                 "the plaintext reference are the client's --bert-decrypt-layer)\n";
    return true;
}

// ── --bert-ffn-sweep : FFN-only latency/peak sweep over OBELISK_FFN_CHUNK_K ──
// Runs ONLY the FFN chunk loop (FC1 → GELU → FC2/accum + per-chunk trim) on a
// synthetic n1 @ L14, so a K-sweep costs ~FFN-time (not the whole 8-min layer).
// Latency/peak are data-independent, so the synthetic input is faithful; the FFN
// resident set (keys + n1 + accumulator, in.n already freed by attention in the
// real layer) matches the full-layer FFN-stage peak. peak = live (nonpool +
// UsedMemHigh). Mirrors fused_layer_chain §6 exactly (acc_ip + chunk_trim env).
bool run_bert_ffn_sweep(const std::string& task) {
    using namespace obelisk::pipeline;
    const std::string data_root = "server/data";
    const std::string chain_dir = data_root + "/" + task + "/he_chain";
    const std::size_t layer_id  = 0;

    CkksContext ctx(CkksParams::default_preset());
    try { ctx.load_secret_key(secret_key_path(chain_dir)); }
    catch (const std::exception& e) {
        std::cerr << "[ffn-sweep] FAIL load sk: " << e.what()
                  << " (run --bert-keygen --task " << task << " once)\n";
        return false;
    }
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    pipeline::SingleLayerWeights W;
    try { W = models::bert::load_folded_layer(task, layer_id, data_root); }
    catch (const std::exception& e) {
        std::cerr << "[ffn-sweep] FAIL weights: " << e.what() << "\n"; return false;
    }
    const std::string folded_dir =
        data_root + "/" + task + "/folded_12L/layer_" + std::to_string(layer_id);
    auto fw = build_ffn_chunk_weights(folded_dir);

    const std::size_t H       = kHidden;
    const std::size_t H_inter = W.W_inter.H_out;
    const std::size_t K       = models::bert::fused_ffn_chunk_k(H_inter);
    const std::size_t num_chunks = H_inter / K;
    if (fw.W1.size() != num_chunks) {
        std::cerr << "[ffn-sweep] FAIL: ffn-chunk count " << fw.W1.size()
                  << " != H_inter/K " << num_chunks << " (K=" << K << ")\n";
        return false;
    }

    // synthetic n1 @ L14 (data-independent latency/peak).
    std::vector<double> synth(kBatch * kSeq * kHidden, 0.05);
    Tensor n1 = encrypt_at_entry(ctx, synth, /*entry_L=*/14);

    const bool acc_ip     = std::getenv("OBELISK_FUSED_ACC_IN_PLACE") != nullptr;
    const bool chunk_trim = std::getenv("OBELISK_FFN_CHUNK_TRIM") != nullptr;

    cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
    if (chunk_trim) { cudaDeviceSynchronize(); cudaMemPoolTrimTo(pool, 0); }
    cudaDeviceSynchronize();
    unsigned long long zero = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);

    const auto t0 = std::chrono::steady_clock::now();
    Tensor accumulator;
    for (std::size_t g = 0; g < num_chunks; ++g) {
        Tensor chunk = ffn_intermediate(ctx, n1, fw.W1[g], K);
        chunk = ffn_gelu(ctx, std::move(chunk), fw.b1[g]);
        if (acc_ip) {
            blocks::matmul_ptct_accumulate(ctx, chunk, fw.W2[g], H,
                                           accumulator, /*init=*/g == 0);
            chunk.clear(); chunk.shrink_to_fit();
        } else {
            Tensor partial = ffn_final(ctx, chunk, fw.W2[g], H);
            chunk.clear(); chunk.shrink_to_fit();
            if (accumulator.empty()) accumulator = std::move(partial);
            else {
                accumulator = ffn_residual_addition(ctx, std::move(accumulator), partial);
                partial.clear(); partial.shrink_to_fit();
            }
        }
        if (chunk_trim) { cudaDeviceSynchronize(); cudaMemPoolTrimTo(pool, 0); }
    }
    blocks::bias_add_inplace(ctx, accumulator, W.b_outer);
    cudaDeviceSynchronize();
    const double secs = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    unsigned long long uh = 0, rc = 0;
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,        &uh);
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &rc);
    std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    const double G = 1024.0 * 1024.0 * 1024.0;
    const double dev_used = (t - f) / G;
    const double live     = (dev_used - rc / G) + uh / G;   // nonpool + UsedMemHigh
    std::cout << "[ffn-sweep] K=" << K << " chunks=" << num_chunks
              << " latency=" << std::fixed << std::setprecision(2) << secs << " s"
              << " ffn_peak_live=" << live << " GiB  (dev_used=" << dev_used << ")\n"
              << std::defaultfloat << std::flush;
    return true;
}

// ── --ct-roundtrip-save / --ct-roundtrip-load ───────────────────────────────
// CROSS-PROCESS ct round-trip validation. Two SEPARATE invocations:
//   Process A:  --ct-roundtrip-save --task t   keygen + encrypt a known
//               deterministic [256,128,768] tensor → save sk + ct to disk.
//   Process B:  --ct-roundtrip-load --task t   (fresh process) load sk + ct
//               → decrypt → compare to the SAME deterministic tensor.
// Confirms a ct round-trips across the disk boundary under a key that was
// itself persisted to disk (not just shared in-memory). seed is fixed so both
// processes reconstruct the identical plaintext independently.
constexpr std::uint64_t kRoundtripSeed = 0xC0FFEEull;

std::string roundtrip_ct_path(const std::string& chain_dir) {
    return chain_dir + "/ct/_roundtrip.ctbin";
}

bool run_ct_roundtrip_save(const std::string& task) {
    disable_mempool_retention();
    const std::string chain_dir = "server/data/" + task + "/he_chain";
    std::cout << "[ct-roundtrip-save] keygen + encrypt deterministic tensor (seed=0x"
              << std::hex << kRoundtripSeed << std::dec << ") → disk\n";
    try {
        CkksContext ctx(CkksParams::default_preset());
        ctx.save_secret_key(secret_key_path(chain_dir));
        std::vector<double> X = deterministic_tensor(kRoundtripSeed);
        Tensor ct = encrypt_at_entry(ctx, X);   // L=15, the checkpoint level
        io::save_tensor(roundtrip_ct_path(chain_dir), ct);
        // Same-process control: decrypt under the LIVE key (must be cos≈1).
        // The real cross-process test is run as a SEPARATE --ct-roundtrip-load
        // invocation (phantom only supports one CkksContext per process).
        auto d_live = decrypt_tensor(ctx, ct, kBatch, kSeq);
        std::cout << "  [control] decrypt under LIVE key: cos="
                  << cosine(d_live, X) << " (sanity)\n";
    } catch (const std::exception& e) {
        std::cerr << "[ct-roundtrip-save] FAIL — " << e.what() << "\n";
        return false;
    }
    std::cout << "  saved sk → " << secret_key_path(chain_dir) << "\n"
              << "  saved ct → " << roundtrip_ct_path(chain_dir) << "\n"
              << "[ct-roundtrip-save] PASS — now run --ct-roundtrip-load --task "
              << task << " in a FRESH process\n";
    return true;
}

bool run_ct_roundtrip_load(const std::string& task) {
    disable_mempool_retention();
    const std::string chain_dir = "server/data/" + task + "/he_chain";
    std::cout << "[ct-roundtrip-load] (fresh process) load persisted sk + ct → decrypt\n";
    std::vector<double> dec;
    try {
        CkksContext ctx(CkksParams::default_preset());
        ctx.load_secret_key(secret_key_path(chain_dir));   // SAME key from disk
        Tensor ct = io::load_tensor(roundtrip_ct_path(chain_dir), ctx);
        dec = decrypt_tensor(ctx, ct, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[ct-roundtrip-load] FAIL — " << e.what() << "\n";
        return false;
    }
    // The round-trip ct is large (~24 GB at full shape) — remove it now that
    // it's been loaded; it's a throwaway validation artifact.
    {
        std::error_code ec;
        std::filesystem::remove(roundtrip_ct_path(chain_dir), ec);
    }

    // Reconstruct the SAME plaintext process A encrypted (deterministic seed).
    std::vector<double> X = deterministic_tensor(kRoundtripSeed);
    if (dec.size() != X.size()) {
        std::cerr << "[ct-roundtrip-load] FAIL — size mismatch ("
                  << dec.size() << " vs " << X.size() << ")\n";
        return false;
    }
    const bool finite = all_finite(dec);
    const double cos = cosine(dec, X);
    const double maxe = max_abs_err(dec, X);
    // CKKS decrypt is approximate (scale 2^46); a correct cross-process round
    // trip is cos ≈ 1.0 and max|e| at the encoding-noise floor (~1e-4 for
    // tensor values in [-1,1]). A WRONG key gives cos ≈ 0 / huge error.
    const bool pass = finite && (cos >= 0.99999) && (maxe < 1e-2);
    std::cout << std::scientific << std::setprecision(6)
              << "  cos(decrypt, original) = " << cos << "\n"
              << "  max|e|                 = " << maxe << "\n"
              << std::defaultfloat
              << "  gate: finite && cos ≥ 0.99999 && max|e| < 1e-2\n"
              << "[ct-roundtrip-load] " << (pass ? "PASS" : "FAIL")
              << " — ciphertext round-trips across a 2-process DISK boundary\n";
    return pass;
}

// ── --bert-decrypt-layer (client) ──────────────────────────────────────────
// Load the saved layer-i output ciphertext, decrypt it with the client's secret
// key to .npy (input to the divergence guard and the scoring), and report its
// deviation from the plaintext reference (appended to he_chain/results_ct.csv
// with the server step's time). Does NOT re-run the layer. No evaluation key
// is needed to decrypt.
bool run_bert_decrypt_layer(std::size_t layer_id, const std::string& task) {
    disable_mempool_retention();

    const std::string data_root = "server/data";
    const std::string casc_dir  = data_root + "/" + task + "/cascade_ref";
    const std::string chain_dir = data_root + "/" + task + "/he_chain";

    std::cout << "================================================================\n"
              << "  bert-decrypt-layer  layer=" << layer_id << "  task=" << task << "  (client)\n"
              << "================================================================\n";

    // ── 1. client context + the client's secret key ───────────────────────
    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
    try {
        ctx.load_secret_key(secret_key_path(chain_dir));
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-layer] FAIL — load secret key: " << e.what()
                  << "\n         (generate it once with --bert-keygen --task " << task << ")\n";
        return false;
    }

    // ── 2. load the ciphertext checkpoint (n always; a only in dual mode) ──
    // Under the default n-only (re-derive) cascade there is no a checkpoint — a is
    // reconstructed in plaintext from n below (§3). The dual (OBELISK_ATTN_REDERIVE=0)
    // cascade still writes an a checkpoint, which is loaded and decrypted directly.
    Tensor ct_n, ct_a;
    const std::string a_path = ct_out_path(chain_dir, layer_id, 'a');
    bool have_a_ct = false;
    { std::ifstream probe(a_path, std::ios::binary); have_a_ct = probe.good(); }
    try {
        ct_n = io::load_tensor(ct_out_path(chain_dir, layer_id, 'n'), ctx);
        if (have_a_ct) ct_a = io::load_tensor(a_path, ctx);
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-layer] FAIL — load ciphertext: " << e.what() << "\n";
        return false;
    }
    std::cout << "  loaded ct (n) L=" << ct_n[0].coeff_modulus_size()
              << (have_a_ct ? "  ct (a) L=" + std::to_string(ct_a[0].coeff_modulus_size())
                            : std::string("  (a: re-derived from n)")) << "\n";

    // ── 3. decrypt (re-derive a = γ·n+β in plaintext when no a checkpoint) ──
    // γ,β are this layer's LN2 parameters (hidden innermost: h = i % kHidden);
    // the re-derived a equals the next layer's in-HE re-derive up to bootstrap noise.
    std::vector<double> dec_n, dec_a;
    try {
        dec_n = decrypt_tensor(ctx, ct_n, kBatch, kSeq);
        Tensor().swap(ct_n);
        if (have_a_ct) {
            dec_a = decrypt_tensor(ctx, ct_a, kBatch, kSeq);
        } else {
            const auto W = models::bert::load_folded_layer(task, layer_id, data_root);
            dec_a.resize(dec_n.size());
            for (std::size_t i = 0; i < dec_n.size(); ++i) {
                const std::size_t hh = i % kHidden;
                dec_a[i] = W.LN2_gamma[hh] * dec_n[i] + W.LN2_beta[hh];
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-layer] FAIL — decrypt: " << e.what() << "\n";
        return false;
    }

    // ── 4. sanity print ────────────────────────────────────────────────────
    const bool finite = all_finite(dec_n) && all_finite(dec_a);
    double min_n = dec_n[0], max_n = dec_n[0];
    double min_a = dec_a[0], max_a = dec_a[0];
    for (double v : dec_n) { min_n = std::min(min_n, v); max_n = std::max(max_n, v); }
    for (double v : dec_a) { min_a = std::min(min_a, v); max_a = std::max(max_a, v); }
    std::cout << std::scientific << std::setprecision(6)
              << "  dec_n  range [" << min_n << ", " << max_n << "]"
              << "  finite=" << (all_finite(dec_n) ? "YES" : "NO") << "\n"
              << "  dec_a  range [" << min_a << ", " << max_a << "]"
              << "  finite=" << (all_finite(dec_a) ? "YES" : "NO") << "\n"
              << std::defaultfloat;

    if (!finite) {
        std::cerr << "[bert-decrypt-layer] FAIL — non-finite values in decrypted output\n";
        return false;
    }

    // ── 5. save .npy ───────────────────────────────────────────────────────
    const std::vector<std::size_t> shp = {kBatch, kSeq, kHidden};
    const std::string out_n = chain_dir + "/layer" + std::to_string(layer_id) + "_he_n.npy";
    const std::string out_a = chain_dir + "/layer" + std::to_string(layer_id) + "_he_a.npy";
    try {
        io::save_npy_f64(out_n, dec_n, shp);
        io::save_npy_f64(out_a, dec_a, shp);
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-layer] FAIL — save npy: " << e.what() << "\n";
        return false;
    }
    std::cout << "  saved → " << out_n << "\n"
              << "  saved → " << out_a << "\n";

    // ── 6. deviation from the plaintext reference → results_ct.csv ─────────
    // Reported, not judged: accuracy is the task score at the end. Skipped if the
    // reference fixture is absent.
    try {
        const std::vector<double> ref_n = load_3d_checked(
            casc_dir + "/layer" + std::to_string(layer_id) + "_ref_n.npy");
        const std::vector<double> ref_a = load_3d_checked(
            casc_dir + "/layer" + std::to_string(layer_id) + "_ref_a.npy");
        const double cos_n  = cosine(dec_n, ref_n),       cos_a  = cosine(dec_a, ref_a);
        const double mean_n = mean_abs_err(dec_n, ref_n), mean_a = mean_abs_err(dec_a, ref_a);
        const double maxe_n = max_abs_err(dec_n, ref_n),  maxe_a = max_abs_err(dec_a, ref_a);
        double secs = std::nan("");
        { std::ifstream rec(server_record_path(chain_dir, layer_id)); if (rec) rec >> secs; }
        const std::string csv = chain_dir + "/results_ct.csv";
        bool exists = false;
        { std::ifstream probe(csv); exists = probe.good(); }
        std::ofstream out_csv(csv, std::ios::app);
        if (!exists) out_csv << "layer,cos_n,cos_a,mean_n,mean_a,max_n,max_a,latency_s\n";
        out_csv << layer_id << "," << sci(cos_n) << "," << sci(cos_a) << ","
                << sci(mean_n) << "," << sci(mean_a) << ","
                << sci(maxe_n) << "," << sci(maxe_a) << ","
                << std::fixed << std::setprecision(1) << secs << "\n";
        std::cout << "\n[bert-decrypt-layer " << layer_id << "] vs plaintext reference\n"
                  << "         cosine        mean|e|       max|e|\n"
                  << "  n   " << sci(cos_n) << "  " << sci(mean_n) << "  " << sci(maxe_n) << "\n"
                  << "  a   " << sci(cos_a) << "  " << sci(mean_a) << "  " << sci(maxe_a) << "\n"
                  << "  server layer time = " << fix(secs, 1) << " s ; CSV row appended\n";
    } catch (const std::exception& e) {
        std::cout << "  (no plaintext reference for layer " << layer_id << ": " << e.what() << ")\n";
    }
    std::cout << "[bert-decrypt-layer " << layer_id << "] PASS\n";
    return true;
}

// ── --bert-head --task t (server) ───────────────────────────────────────────
// layer11 ct_n (γ-folded LN2_out, L=15) → cls_head → logit ct saved.
// Weights: folded_12L bundle (layer11 γ fold ③ already baked in) + per-task
// tanh calibration (<task>/{tanh_window,tanh_coeffs}.npy).
namespace {
pipeline::ClsHeadWeights load_cls_head_weights(const std::string& task) {
    const std::string fold = "server/data/" + task + "/folded_12L/";
    const std::string base = "server/data/" + task + "/";
    auto Wp = io::load_npy_f64(fold + "pooler_W_folded.npy");
    auto bp = io::load_npy_f64(fold + "pooler_b_folded.npy");
    auto Wc = io::load_npy_f64(fold + "classifier_W.npy");
    auto bc = io::load_npy_f64(fold + "classifier_b.npy");
    const std::string win_path = base + "tanh_window.npy";
    const std::string cf_path  = base + "tanh_coeffs.npy";
    if (!std::filesystem::exists(win_path) || !std::filesystem::exists(cf_path))
        throw std::runtime_error("tanh head calibration missing for task '" + task +
                                 "' — regenerate the tanh window fixture for task " + task);
    auto win = io::load_npy_f64(win_path);
    auto cf  = io::load_npy_f64(cf_path);
    if (Wp.shape.size() != 2 || Wp.shape[0] != kHidden || Wp.shape[1] != kHidden)
        throw std::runtime_error("pooler_W_folded shape != [768,768]");
    if (Wc.shape.size() != 2 || Wc.shape[0] != kHidden)
        throw std::runtime_error("classifier_W shape != [768, n_labels], got [" +
            std::to_string(Wc.shape.size() ? Wc.shape[0] : 0) + ", ...]");
    if (win.data.size() != 1 || (cf.data.size() != 16 && cf.data.size() != 32))
        throw std::runtime_error("tanh_window/tanh_coeffs malformed — run "
                                 "calibrate_tanh_window.py --task " + task);
    const double W_win = win.data[0];
    if (!std::isfinite(W_win) || W_win <= 0.0)
        throw std::runtime_error("tanh_window value invalid (" + std::to_string(W_win) +
                                 ") — rerun calibrate_tanh_window.py --task " + task);
    pipeline::ClsHeadWeights w;
    w.Wp_scaled = Wp.data;  for (double& v : w.Wp_scaled) v /= W_win;
    w.bp_scaled = bp.data;  for (double& v : w.bp_scaled) v /= W_win;
    w.tanh_coeffs = cf.data;
    w.Wc = Wc.data;  w.bc = bc.data;
    std::cout << "  cls_head weights loaded (W_win=" << W_win
              << ", n_labels=" << w.bc.size() << ")\n";
    return w;
}
std::string head_ct_path(const std::string& chain_dir) {
    return chain_dir + "/ct/head_logits.ctbin";
}
}  // namespace

bool run_bert_head(const std::string& task) {
    disable_mempool_retention();

    const std::string chain_dir = "server/data/" + task + "/he_chain";

    std::cout << "================================================================\n"
              << "  bert-head  task=" << task << "\n"
              << "================================================================\n";

    // ── 1. server context + the relinearization key (the head has no BTS
    //       and no rotation; the tanh poly's squarings need relinearization) ──
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::server);
    try {
        ctx.load_eval_keys(eval_key_dir(chain_dir), CkksContext::kRelin);
    } catch (const std::exception& e) {
        std::cerr << "[bert-head] FAIL — load evaluation keys: " << e.what() << "\n";
        return false;
    }
    std::cout << "  server: no secret key; relinearization key loaded from "
              << eval_key_dir(chain_dir) << "\n";

    // ── 2. weights (kilobyte npys — fail fast, before the multi-GB ct) ─────
    pipeline::ClsHeadWeights w;
    try {
        w = load_cls_head_weights(task);
    } catch (const std::exception& e) {
        std::cerr << "[bert-head] FAIL — weight load: " << e.what() << "\n";
        return false;
    }

    // ── 3. load layer11's ct_n (γ-folded LN2_out) — the head's input ───────
    Tensor ct_n;
    try {
        ct_n = io::load_tensor(ct_out_path(chain_dir, 11, 'n'), ctx);
    } catch (const std::exception& e) {
        std::cerr << "[bert-head] FAIL — load layer11 input ciphertext: " << e.what()
                  << "\n         (run --bert-step 11 --task " << task
                  << " first; --bert-head must run BEFORE layer11's ctbin is deleted)\n";
        return false;
    }
    std::cout << "  loaded layer11 ct_n at L=" << ct_n[0].coeff_modulus_size() << "\n";

    // Drop to the level the head needs before it runs. At L=15 the 768 inputs and
    // the 768 pooler outputs together exceed a 24 GiB card; at cost + 1 they take
    // about half. Modulus switching only removes primes, the values stay.
    const std::size_t head_L = pipeline::cls_head_level_cost(w) + 1;
    for (auto& c : ct_n)
        while (c.coeff_modulus_size() > head_L) mod_switch_to_next_inplace(ctx.context(), c);
    std::cout << "  switched to L=" << ct_n[0].coeff_modulus_size()
              << " (head needs " << head_L << ")\n";

    // ── 4. run + time ────────────────────────────────────────────────────────
    Tensor logits;
    double secs = 0.0;
    try {
        auto t0 = std::chrono::steady_clock::now();
        logits = pipeline::cls_head(ctx, ct_n, w);
        secs = std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0).count();
    } catch (const std::exception& e) {
        std::cerr << "[bert-head] FAIL — cls_head threw: " << e.what() << "\n";
        return false;
    }
    std::cout << "  cls_head elapsed = " << std::fixed << std::setprecision(1)
              << secs << " s  (out L=" << logits[0].coeff_modulus_size()
              << ", n_labels=" << logits.size() << ")\n" << std::defaultfloat;
    print_gpu_mem("after-head");

    // ── 5. save logit ciphertext ────────────────────────────────────────────
    try {
        io::save_tensor(head_ct_path(chain_dir), logits);
    } catch (const std::exception& e) {
        std::cerr << "[bert-head] FAIL — save logit ciphertext: " << e.what() << "\n";
        return false;
    }
    std::cout << "  saved logits (" << logits.size() << " ct) → "
              << head_ct_path(chain_dir) << "\n"
              << "[bert-head] PASS\n";
    return true;
}

// ── --bert-decrypt-logits --task t (client) ─────────────────────────────────
// Decrypt the saved logit ciphertext (from --bert-head) to .npy. Does NOT
// re-run the head. decrypt_tensor only touches ctx.secret_key()/encoder() —
// no evaluation key is needed.
bool run_bert_decrypt_logits(const std::string& task) {
    disable_mempool_retention();

    const std::string chain_dir = "server/data/" + task + "/he_chain";

    std::cout << "================================================================\n"
              << "  bert-decrypt-logits  task=" << task << "\n"
              << "================================================================\n";

    // ── 1. client context + the client's secret key (decrypt-only) ─────────
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
    try {
        ctx.load_secret_key(secret_key_path(chain_dir));
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-logits] FAIL — load secret key: " << e.what()
                  << "\n         (generate it once with --bert-keygen --task " << task << ")\n";
        return false;
    }
    std::cout << "  loaded persisted secret key\n";

    // ── 2. load the logit ciphertext ────────────────────────────────────────
    Tensor ct;
    try {
        ct = io::load_tensor(head_ct_path(chain_dir), ctx);
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-logits] FAIL — load logit ciphertext: " << e.what()
                  << "\n         (run --bert-head --task " << task << " first)\n";
        return false;
    }
    const std::size_t n_ct = ct.size();
    std::cout << "  loaded logit ct (" << n_ct << ") at L="
              << (n_ct ? ct[0].coeff_modulus_size() : 0) << "\n";

    // ── 3. decrypt ───────────────────────────────────────────────────────────
    std::vector<double> dec;
    try {
        dec = decrypt_tensor(ctx, ct, kBatch, kSeq);
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-logits] FAIL — decrypt: " << e.what() << "\n";
        return false;
    }
    print_gpu_mem("after-decrypt");

    // ── 4. sanity print ────────────────────────────────────────────────────
    const bool finite = all_finite(dec);
    double min_v = dec.empty() ? 0.0 : dec[0];
    double max_v = dec.empty() ? 0.0 : dec[0];
    for (double v : dec) { min_v = std::min(min_v, v); max_v = std::max(max_v, v); }
    std::cout << "  logits range [" << sci(min_v) << ", " << sci(max_v) << "]"
              << "  finite=" << (finite ? "YES" : "NO") << "\n";

    if (!finite) {
        std::cerr << "[bert-decrypt-logits] FAIL — non-finite values in decrypted logits\n";
        return false;
    }

    // ── 5. save .npy — shape [batch, seq, n_ct] (decrypt_tensor's layout) ──
    const std::string out_path = chain_dir + "/head_logits_he.npy";
    const std::vector<std::size_t> shp = {kBatch, kSeq, n_ct};
    try {
        io::save_npy_f64(out_path, dec, shp);
    } catch (const std::exception& e) {
        std::cerr << "[bert-decrypt-logits] FAIL — save npy: " << e.what() << "\n";
        return false;
    }
    std::cout << "  saved → " << out_path << "\n"
              << "[bert-decrypt-logits] PASS\n";
    return true;
}

// ── --cls-head --task t ─────────────────────────────────────────────────────
// Composite gate for pipeline::cls_head on REAL cascade data: re-encrypt the
// decrypted layer-11 output of a full 12-layer HE cascade (layer11_he_n.npy,
// γ-folded LN2_out) at L=15 — exactly the level the head sees in the cascade —
// run the all-ciphertext head, and check the dual criteria:
//   criterion 1 (HE fidelity vs plaintext POLY head, same coeffs, double
//     precision):  CLS-logit max|Δ| ≤ 5e-2  &&  cos ≥ 0.9999.  Isolates HE
//     noise — poly softness cancels because both sides use the same poly.
//   criterion 2 (task level vs plaintext EXACT-tanh head):  argmax flips
//     ≤ 2/256.  (vs-exact cosine is informational only — the coefficient-
//     bounded poly's theoretical ceiling is ~0.97-0.98, unusable as a gate.)
bool run_cls_head_gate(const std::string& task) {
    std::cout << "================================================================\n"
              << "  cls-head gate  task=" << task
              << "  (re-encrypt REAL 12L-cascade layer-11 output)\n"
              << "================================================================\n";
    disable_mempool_retention();

    const std::string base    = "server/data/" + task;
    const std::string fx_path = base + "/he_chain/layer11_he_n.npy";

    // ── 1. fixture (decrypted layer-11 output of a full 12L HE cascade) ────
    if (!std::filesystem::exists(fx_path)) {
        std::cerr << "[cls-head] SKIP — fixture missing: " << fx_path
                  << "\n         (run a 12L cascade first — any exp_c config)\n";
        return false;
    }
    std::vector<double> X;
    try {
        X = load_3d_checked(fx_path);
    } catch (const std::exception& e) {
        std::cerr << "[cls-head] FAIL — fixture load: " << e.what() << "\n";
        return false;
    }
    std::cout << "  fixture: " << fx_path << "\n";

    // ── 2. weights (validated + pre-divided by W_win) + raw W_win ──────────
    // load_cls_head_weights only keeps the PRE-DIVIDED pooler weights; the
    // exact-tanh reference needs the raw window value, so load it separately.
    pipeline::ClsHeadWeights w;
    double W_win = 0.0;
    try {
        w = load_cls_head_weights(task);
        auto win = io::load_npy_f64(base + "/tanh_window.npy");
        if (win.data.size() != 1) throw std::runtime_error("tanh_window.npy not scalar");
        W_win = win.data[0];
    } catch (const std::exception& e) {
        std::cerr << "[cls-head] FAIL — weight load: " << e.what() << "\n";
        return false;
    }
    const std::size_t n_labels = w.bc.size();
    const std::size_t n_coeffs = w.tanh_coeffs.size();

    // ── 3. plaintext references (double precision, CLS rows only) ──────────
    // CLS row b = X[(b*kSeq + 0)*kHidden + h].  Wp_scaled is row-major
    // [H_in × H_out] (= W_p_folded / W_win), so t = cls·Wp_scaled + bp_scaled.
    //   poly path : a_poly[j]  = Horner(tanh_coeffs low-to-high, t[j])
    //   exact path: a_exact[j] = tanh(W_win · t[j])   (= tanh(cls·W_p + b_p))
    std::vector<double> lg_poly(kBatch * n_labels), lg_exact(kBatch * n_labels);
    {
        std::vector<double> t(kHidden), a_poly(kHidden), a_exact(kHidden);
        for (std::size_t b = 0; b < kBatch; ++b) {
            const double* cls = X.data() + (b * kSeq + 0) * kHidden;
            for (std::size_t j = 0; j < kHidden; ++j) {
                double acc = 0.0;
                for (std::size_t h = 0; h < kHidden; ++h)
                    acc += cls[h] * w.Wp_scaled[h * kHidden + j];
                t[j] = acc + w.bp_scaled[j];
            }
            for (std::size_t j = 0; j < kHidden; ++j) {
                double r = w.tanh_coeffs[n_coeffs - 1];
                for (std::size_t k = n_coeffs - 1; k-- > 0;)
                    r = r * t[j] + w.tanh_coeffs[k];
                a_poly[j]  = r;
                a_exact[j] = std::tanh(W_win * t[j]);
            }
            for (std::size_t l = 0; l < n_labels; ++l) {
                double sp = 0.0, se = 0.0;
                for (std::size_t j = 0; j < kHidden; ++j) {
                    sp += a_poly[j]  * w.Wc[j * n_labels + l];
                    se += a_exact[j] * w.Wc[j * n_labels + l];
                }
                lg_poly [b * n_labels + l] = sp + w.bc[l];
                lg_exact[b * n_labels + l] = se + w.bc[l];
            }
        }
    }
    std::cout << "  plain references computed (poly + exact tanh) over "
              << kBatch << " CLS rows\n";

    // ── 4. HE path: encrypt at L=15 → cls_head → decrypt CLS logits ────────
    print_gpu_mem("before-ctx");
    CkksContext ctx(CkksParams::default_preset());
    (void)ctx.relin_key();  // tanh poly's internal squarings

    Tensor ct;
    double enc_secs = 0.0;
    try {
        auto t0 = std::chrono::steady_clock::now();
        ct = encrypt_at_entry(ctx, X);
        enc_secs = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count();
        std::cout << "  encrypted fixture: " << kHidden << " ct at L="
                  << ct[0].coeff_modulus_size() << "  (" << std::fixed
                  << std::setprecision(1) << enc_secs << " s)\n"
                  << std::defaultfloat;
        print_gpu_mem("after-encrypt");
    } catch (const std::exception& e) {
        std::cerr << "[cls-head] FAIL — encrypt_at_entry threw: " << e.what() << "\n";
        return false;
    }

    Tensor logits;
    double head_secs = 0.0;
    try {
        auto t0 = std::chrono::steady_clock::now();
        logits = pipeline::cls_head(ctx, ct, w);
        head_secs = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0).count();
    } catch (const std::exception& e) {
        std::cerr << "[cls-head] FAIL — cls_head threw: " << e.what() << "\n";
        return false;
    }
    std::cout << "  cls_head elapsed = " << std::fixed << std::setprecision(1)
              << head_secs << " s  (out L=" << logits[0].coeff_modulus_size()
              << ", n_labels=" << logits.size() << ")\n" << std::defaultfloat;
    print_gpu_mem("after-head");

    std::vector<double> he_lg(kBatch * n_labels);
    try {
        auto dec = decrypt_tensor(ctx, logits, kBatch, kSeq);
        for (std::size_t b = 0; b < kBatch; ++b)
            for (std::size_t l = 0; l < n_labels; ++l)
                he_lg[b * n_labels + l] = dec[(b * kSeq + 0) * n_labels + l];
    } catch (const std::exception& e) {
        std::cerr << "[cls-head] FAIL — decrypt: " << e.what() << "\n";
        return false;
    }

    // ── 5. criterion 1 — HE fidelity vs plain-poly head ────────────────────
    const bool   finite = all_finite(he_lg);
    const double max_d  = max_abs_err(he_lg, lg_poly);
    const double cos_p  = cosine(he_lg, lg_poly);
    const bool   crit1  = finite && (max_d <= kClsHeadMaxAbsGate) && (cos_p >= kClsHeadCosGate);

    // ── 6. criterion 2 — argmax flips vs exact-tanh head ───────────────────
    auto argmax_row = [n_labels](const std::vector<double>& v, std::size_t b) {
        std::size_t best = 0;
        for (std::size_t l = 1; l < n_labels; ++l)
            if (v[b * n_labels + l] > v[b * n_labels + best]) best = l;
        return best;
    };
    std::size_t flips_he = 0, flips_plain = 0;
    for (std::size_t b = 0; b < kBatch; ++b) {
        const std::size_t am_exact = argmax_row(lg_exact, b);
        if (argmax_row(he_lg,   b) != am_exact) ++flips_he;
        if (argmax_row(lg_poly, b) != am_exact) ++flips_plain;
    }
    const bool   crit2 = (flips_he <= kClsHeadMaxFlips);
    const double cos_e = cosine(he_lg, lg_exact);

    // ── 7. report ───────────────────────────────────────────────────────────
    std::cout << "\n[cls-head] summary  (finite=" << (finite ? "YES" : "NO") << ")\n"
              << "  criterion 1 — HE fidelity vs plain-poly head (isolates HE noise):\n"
              << "    max|Δ| = " << sci(max_d) << "   (gate ≤ " << sci(kClsHeadMaxAbsGate) << ")\n"
              << "    cos    = " << sci(cos_p) << "   (gate ≥ " << fix(kClsHeadCosGate) << ")\n"
              << "  criterion 2 — task level vs exact-tanh head:\n"
              << "    argmax flips (HE vs exact)     = " << flips_he << "/" << kBatch
              << "   (gate ≤ " << kClsHeadMaxFlips << ")\n"
              << "    [info] flips (plain poly vs exact) = " << flips_plain << "/"
              << kBatch << "   (sanity — expect ≤ 1, matches calibration)\n"
              << "    [info] cos(HE, exact-tanh)         = " << sci(cos_e)
              << "   (informational only — poly ceiling ~0.97)\n"
              << "  latency: encrypt " << std::fixed << std::setprecision(1)
              << enc_secs << " s, head " << head_secs << " s\n"
              << std::defaultfloat
              << "[cls-head] fidelity(" << (crit1 ? "ok" : "FAIL")
              << ") + flips(" << (crit2 ? "ok" : "FAIL") << ") → "
              << ((crit1 && crit2) ? "PASS" : "FAIL") << "\n";
    return crit1 && crit2;
}

// ── --qkt-score <i> --task <t> ───────────────────────────────────────────────
// Single-process harness (client role): like run_bert_step (ct input + mask + exp_c), but
// instead of running the whole layer it sets OBELISK_QKT_SCORE_CSV so the env-
// gated hook in attention_full_chain decrypts the real per-head QK^T, records
// masked per-head score min/max, appends CSV rows, and throws to exit after qkt.
bool run_qkt_score(std::size_t layer_id, const std::string& task) {
    disable_mempool_retention();

    const std::string data_root = "server/data";
    const std::string casc_dir  = data_root + "/" + task + "/cascade_ref";
    const std::string chain_dir = data_root + "/" + task + "/he_chain";
    const std::string csv_path  = chain_dir + "/qkt_score_table.csv";

    std::cout << "================================================================\n"
              << "  qkt-score  layer=" << layer_id << "  task=" << task << "\n"
              << "================================================================\n";

    // ── 1. weights + mask + exp_c (plaintext) ──────────────────────────────
    pipeline::SingleLayerWeights W;
    try {
        W = models::bert::load_folded_layer(task, layer_id, data_root);
    } catch (const std::exception& e) {
        std::cerr << "[qkt-score] FAIL — weight load: " << e.what() << "\n";
        return false;
    }
    bool have_mask = false;
    std::vector<double> key_mask_slots = load_key_mask_slots(casc_dir, have_mask);
    const std::vector<double>* key_mask = have_mask ? &key_mask_slots : nullptr;
    load_softmax_exp_c_table(task, data_root, layer_id);

    // ── 2. context + sk + BTS ──────────────────────────────────────────────
    CkksContext ctx(CkksParams::default_preset());
    try {
        ctx.load_secret_key(secret_key_path(chain_dir));
    } catch (const std::exception& e) {
        std::cerr << "[qkt-score] FAIL — load secret key: " << e.what()
                  << "\n         (generate it once with --bert-keygen --task "
                  << task << ")\n";
        return false;
    }
    Bts bts(ctx, BtsParams::default_preset());
    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    // ── 3. input (n,a) as ciphertext ───────────────────────────────────────
    blocks::LnDual in;
    try {
        if (layer_id == 0) {
            std::vector<double> emb = load_3d_checked(casc_dir + "/embedding.npy");
            in.n = encrypt_at_entry(ctx, emb);
            // Lean residual operand (as --bert-encrypt-input): a drains to L2 anyway.
            in.a = encrypt_at_entry(ctx, emb, /*entry_L=*/4);
            std::cout << "  encrypted embedding fixture (layer 0 entry; a@L4 lean)\n";
        } else {
            in.n = io::load_tensor(ct_out_path(chain_dir, layer_id - 1, 'n'), ctx);
            in.a = io::load_tensor(ct_out_path(chain_dir, layer_id - 1, 'a'), ctx);
            std::cout << "  loaded input (n,a) ciphertext from layer "
                      << (layer_id - 1) << " checkpoint\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "[qkt-score] FAIL — input load/encrypt: " << e.what() << "\n";
        return false;
    }

    // ── 4. write CSV header once (if absent) ───────────────────────────────
    {
        std::ifstream probe(csv_path);
        const bool exists = probe.good();
        probe.close();
        if (!exists) {
            std::ofstream hdr(csv_path, std::ios::app);
            hdr << "layer,head,score_min,score_max\n";
        }
    }

    // ── 5. arm the env hook and run (qkv+qkt only — hook throws after) ──────
    setenv("OBELISK_QKT_SCORE_CSV", csv_path.c_str(), /*overwrite=*/1);
    const auto cfg = bert_base_attention();
    bool recorded = false;
    try {
        pipeline::single_layer_chain(ctx, bts, std::move(in), W, cfg,
                                     kBatch, kSeq, layer_id, key_mask);
    } catch (const std::exception& e) {
        // The hook throws after writing the CSV rows — this is the expected exit.
        const std::string msg = e.what();
        if (msg.find("OBELISK_QKT_SCORE_CSV") != std::string::npos) {
            recorded = true;
        } else {
            std::cerr << "[qkt-score] FAIL — unexpected throw: " << msg << "\n";
            unsetenv("OBELISK_QKT_SCORE_CSV");
            return false;
        }
    }
    unsetenv("OBELISK_QKT_SCORE_CSV");

    if (!recorded) {
        std::cerr << "[qkt-score] FAIL — layer completed without hitting the "
                     "qkt-score hook (hook not reached?)\n";
        return false;
    }
    std::cout << "[qkt-score " << layer_id << "] PASS — rows appended to "
              << csv_path << "\n";
    return true;
}

}  // namespace obelisk

#include "encrypt_inputs.cuh"

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "evaluate_int_scalar.cuh"
#include "npy.cuh"

#include "phantom.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {

namespace {

constexpr std::size_t kBatch  = 256;
constexpr std::size_t kSeq    = 128;
constexpr std::size_t kHidden = 768;

// QKV pipeline entry level — modswitch fresh L=30 → L=15.
constexpr std::size_t kTargetL = 15;

constexpr std::array<const char*, 5> kDefaultDatasets = {
    "sst2", "qnli", "rte", "mrpc", "benign"
};

// Deploy-tree layout: plaintext inputs come from the client generators
// (client/data/generator/bert-base/gen_<ds>.py), encrypted inputs land next
// to them. Paths are relative to the repo root (run the binary from there).
std::string fixture_path(const std::string& ds) {
    return "client/data/dataset/bert-base/" + ds + "/bert_embed.npy";
}
std::string client_ct_path(const std::string& ds) {
    return "client/data/dataset/bert-base/" + ds + "/X.ctbin";
}
constexpr const char* kDefaultSkPath = "client/data/keys/sk.bin";

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    if (cts.empty()) return;
    const std::size_t start_L = cts[0].coeff_modulus_size();
    if (target_L > start_L) {
        throw std::runtime_error("modswitch_tensor_to_L: target_L > current");
    }
    if (target_L == start_L) return;
    const std::size_t target_chain_index =
        cts[0].chain_index() + (start_L - target_L);
    for (auto& ct : cts) {
        mod_switch_to_inplace(ctx.context(), ct, target_chain_index);
    }
}

}  // namespace

bool run_encrypt_inputs(const EncryptInputsOptions& opts) {
    std::vector<std::string> datasets = opts.datasets;
    if (datasets.empty()) {
        for (const char* d : kDefaultDatasets) datasets.emplace_back(d);
    }

    std::cout << "[encrypt_inputs] datasets:";
    for (const auto& d : datasets) std::cout << " " << d;
    std::cout << "\n[encrypt_inputs] target level L=" << kTargetL
              << "  (modswitch from fresh L=30)\n";
    std::cout << "[encrypt_inputs] force=" << (opts.force ? "yes" : "no")
              << "  (skip existing files unless force)\n";

    const std::string sk_path =
        opts.sk_path.empty() ? kDefaultSkPath : opts.sk_path;
    const bool sk_exists = std::filesystem::exists(sk_path);

    // Decide which datasets actually need work — context construction is
    // expensive (~10s), skip if everything is already up to date. A ctbin
    // without the sk that encrypted it is undecryptable, so a missing sk
    // file forces re-encryption regardless of `force`.
    std::vector<std::string> todo;
    for (const auto& ds : datasets) {
        if (!opts.force && sk_exists &&
            std::filesystem::exists(client_ct_path(ds))) {
            std::cout << "[encrypt_inputs/" << ds << "] up-to-date: "
                      << client_ct_path(ds) << " (use --force to overwrite)\n";
        } else {
            if (!sk_exists && std::filesystem::exists(client_ct_path(ds))) {
                std::cout << "[encrypt_inputs/" << ds << "] WARNING — existing "
                          << client_ct_path(ds) << " but no sk at " << sk_path
                          << "; re-encrypting (old ctbin was orphaned)\n";
            }
            todo.push_back(ds);
        }
    }
    if (todo.empty()) {
        std::cout << "[encrypt_inputs] nothing to do.\n";
        return true;
    }

    std::cout << "[encrypt_inputs] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    // Secret-key persistence — the "encrypt once, replay forever" anchor.
    // First run: persist the freshly generated sk. Later runs: overwrite the
    // fresh random sk with the persisted one, so new ctbins stay decryptable
    // together with the old ones, and single-process test harnesses (client
    // role) can load_secret_key(sk_path) to decrypt / derive evaluation keys.
    if (sk_exists) {
        ctx.load_secret_key(sk_path);
        std::cout << "[encrypt_inputs] secret key loaded ← " << sk_path << "\n";
    } else {
        std::filesystem::create_directories(
            std::filesystem::path(sk_path).parent_path());
        ctx.save_secret_key(sk_path);
        std::cout << "[encrypt_inputs] secret key generated → " << sk_path
                  << "  (KEEP CLIENT-SIDE — never ship to the server)\n";
    }

    bool all_ok = true;
    for (const auto& ds : todo) {
        std::cout << "\n[encrypt_inputs/" << ds << "] loading "
                  << fixture_path(ds) << " ...\n";

        std::vector<double> X;
        try {
            std::size_t b = 0, s = 0, h = 0;
            X = io::load_npy_f64_3d(fixture_path(ds), b, s, h);
            if (b != kBatch || s != kSeq || h != kHidden) {
                throw std::runtime_error("bert_embed unexpected shape");
            }
        } catch (const std::exception& e) {
            std::cerr << "[encrypt_inputs/" << ds << "] FAIL — fixture load: "
                      << e.what() << "\n";
            all_ok = false;
            continue;
        }

        // Encrypt in hidden-dim chunks, mod-switching each chunk to kTargetL
        // immediately. All 768 ct at fresh L=30 would need ~24 GiB at once
        // (768 × 2 poly × 30 primes × 2^16 × 8B) — OOMs a 24 GiB card. Chunked,
        // the transient is kEncChunk fresh-L ct (~3 GiB) on top of the L=15
        // accumulation (~12 GiB).
        constexpr std::size_t kEncChunk = 96;
        auto t0 = std::chrono::system_clock::now();
        Tensor ct_X;
        ct_X.reserve(kHidden);
        std::vector<double> chunk_flat;
        for (std::size_t h0 = 0; h0 < kHidden; h0 += kEncChunk) {
            const std::size_t hc = std::min(kEncChunk, kHidden - h0);
            // Slice hidden columns [h0, h0+hc) out of row-major [b, s, h].
            chunk_flat.resize(kBatch * kSeq * hc);
            for (std::size_t r = 0; r < kBatch * kSeq; ++r) {
                for (std::size_t j = 0; j < hc; ++j) {
                    chunk_flat[r * hc + j] = X[r * kHidden + h0 + j];
                }
            }
            Tensor part = encrypt_tensor(ctx, chunk_flat, kBatch, kSeq, hc);
            modswitch_tensor_to_L(ctx, part, kTargetL);
            for (auto& ct : part) ct_X.push_back(std::move(ct));
        }
        auto dt_enc = std::chrono::duration<double>(
                          std::chrono::system_clock::now() - t0).count();
        std::cout << "[encrypt_inputs/" << ds << "] encrypt+modswitch: " << dt_enc
                  << " s (" << (kHidden + kEncChunk - 1) / kEncChunk
                  << " chunks of " << kEncChunk
                  << ", now L=" << ct_X[0].coeff_modulus_size() << ")\n";

        // Release plaintext — encryption captured everything we need.
        X.clear(); X.shrink_to_fit();

        const std::string out_path = client_ct_path(ds);
        t0 = std::chrono::system_clock::now();
        try {
            io::save_tensor(out_path, ct_X);
        } catch (const std::exception& e) {
            std::cerr << "[encrypt_inputs/" << ds << "] FAIL — save: "
                      << e.what() << "\n";
            all_ok = false;
            continue;
        }
        auto dt_save = std::chrono::duration<double>(
                           std::chrono::system_clock::now() - t0).count();
        const std::size_t bytes = std::filesystem::file_size(out_path);
        const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
        std::cout << "[encrypt_inputs/" << ds << "] saved " << out_path
                  << "  (" << gib << " GiB in " << dt_save << " s)\n";
    }

    std::cout << "\n[encrypt_inputs] " << (all_ok ? "PASS" : "FAIL") << "\n";
    return all_ok;
}

// ──────────────────────────────────────────────────────────────────────
// Round-trip sanity check
// ──────────────────────────────────────────────────────────────────────

bool run_ct_io_roundtrip_check() {
    std::cout << "[ct_io_roundtrip] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());

    // Small but full-shape tensor — 768 ct at the canonical packing.
    // Random-ish but deterministic plaintext.
    const std::size_t total = kBatch * kSeq * kHidden;
    std::vector<double> X(total);
    for (std::size_t i = 0; i < total; ++i) {
        const double t = (static_cast<double>(i % 997) - 498.0) / 498.0;
        X[i] = t * 0.5;  // ~[-0.5, 0.5]
    }

    std::cout << "[ct_io_roundtrip] encrypt → save → load → decrypt ...\n";
    Tensor ct_orig = encrypt_tensor(ctx, X, kBatch, kSeq, kHidden);
    modswitch_tensor_to_L(ctx, ct_orig, kTargetL);

    const std::string tmp_path =
        "obelisk/client/data/_roundtrip_tmp/X.ctbin";

    io::save_tensor(tmp_path, ct_orig);
    auto X_baseline = decrypt_tensor(ctx, ct_orig, kBatch, kSeq);

    // Release the original ct so the load path is exercised from scratch.
    ct_orig.clear(); ct_orig.shrink_to_fit();

    Tensor ct_loaded = io::load_tensor(tmp_path, ctx);
    auto X_roundtrip = decrypt_tensor(ctx, ct_loaded, kBatch, kSeq);

    // Cleanup temp file.
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::filesystem::remove(std::filesystem::path(tmp_path).parent_path(), ec);

    if (X_baseline.size() != X_roundtrip.size()) {
        std::cerr << "[ct_io_roundtrip] FAIL — size mismatch\n";
        return false;
    }

    double max_abs_diff = 0;
    double max_abs_val  = 0;
    for (std::size_t i = 0; i < X_baseline.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff,
                                std::abs(X_baseline[i] - X_roundtrip[i]));
        max_abs_val  = std::max(max_abs_val, std::abs(X_baseline[i]));
    }
    std::cout << "[ct_io_roundtrip] max |orig_decrypt - roundtrip_decrypt| = "
              << max_abs_diff << "  (orig max|val|=" << max_abs_val << ")\n";

    // If save/load is bit-exact (cudaMemcpy round-trip on the raw uint64 RNS
    // buffer + same parms_id / scale), the two decrypts must be IDENTICAL —
    // no extra noise is introduced. Anything > 0 means we corrupted state.
    const bool pass = (max_abs_diff == 0.0);
    std::cout << "[ct_io_roundtrip] " << (pass ? "PASS" : "FAIL") << "\n";
    return pass;
}

// ──────────────────────────────────────────────────────────────────────
// ct·ct round-trip check — does save/load preserve state needed for
// downstream multiplication, not just decryption?
// ──────────────────────────────────────────────────────────────────────

bool run_ct_io_ctct_roundtrip_check() {
    std::cout << "[ct_io_ctct] constructing CkksContext (default_preset) ...\n";
    CkksContext ctx(CkksParams::default_preset());
    const auto& pctx = ctx.context();
    (void)ctx.relin_key();   // pre-materialize relin key for the cc mults
    const double canonical_scale = ctx.params().scale;

    const std::size_t slot_count = ctx.params().sparse_slots;
    const std::size_t target_L   = 3;

    // Two simple slot vectors: a in [0.01..0.04], b in [2.3..2.5] — roughly
    // the magnitudes seen for chain Probs[h][i] and chain V[c] at sm_v entry.
    std::vector<double> slots_a(slot_count), slots_b(slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots_a[i] = 0.01 + 0.03 * static_cast<double>(i % 1000) / 1000.0;
        slots_b[i] = 2.3  + 0.2  * static_cast<double>(i % 1000) / 1000.0;
    }

    auto encrypt_at_L = [&](const std::vector<double>& slots) {
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), slots, canonical_scale, pt);
        PhantomCiphertext ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
        while (ct.coeff_modulus_size() > target_L) {
            mod_switch_to_next_inplace(ctx.context(), ct);
        }
        return ct;
    };

    auto ctct = [&](const PhantomCiphertext& x, const PhantomCiphertext& y) {
        PhantomCiphertext z = x;        // deep copy (no in-place mutation of x)
        multiply_inplace(pctx, z, y);
        relinearize_inplace(pctx, z, ctx.relin_key());
        rescale_to_next_inplace(pctx, z);
        z.set_scale(canonical_scale);
        return z;
    };

    auto decode = [&](const PhantomCiphertext& ct) {
        PhantomPlaintext pt;
        auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), ct, pt);
        std::vector<double> out;
        ctx.encoder().decode(ctx.context(), pt, out);
        return out;
    };

    std::cout << "[ct_io_ctct] encrypt 2 ct at L=" << target_L << " ...\n";
    PhantomCiphertext ct_a = encrypt_at_L(slots_a);
    PhantomCiphertext ct_b = encrypt_at_L(slots_b);

    std::cout << "[ct_io_ctct] in-memory ct_a × ct_b → decrypt → record\n";
    auto vals_inmem = decode(ctct(ct_a, ct_b));

    // save ct_a, then re-load (use Tensor wrapper for io API)
    const std::string tmp_path = "obelisk/client/data/_ctct_tmp/ct_a.ctbin";
    {
        Tensor wrap;
        wrap.push_back(ct_a);   // copy
        io::save_tensor(tmp_path, wrap);
    }
    // Diagnose: read SAVED FILE bytes and compare to in-memory ct_a GPU buffer
    // (scenario 1: simple encrypt + modswitch — should be bit-exact).
    {
        const std::size_t n_u64 = ct_a.size() * ct_a.coeff_modulus_size() * ct_a.poly_modulus_degree();
        std::vector<uint64_t> mem_buf(n_u64), file_buf(n_u64);
        cudaDeviceSynchronize();
        cudaMemcpy(mem_buf.data(), ct_a.data(), n_u64 * 8, cudaMemcpyDeviceToHost);
        std::ifstream f(tmp_path, std::ios::binary);
        f.seekg(8 + 4 + 4 + 64);  // magic + version + count + 1×CtHeader
        f.read(reinterpret_cast<char*>(file_buf.data()), n_u64 * 8);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < n_u64; ++i) {
            if (mem_buf[i] != file_buf[i]) ++bad;
        }
        std::cout << "[ct_io_ctct] (basic) saved-file vs in-memory poly bytes: "
                  << bad << " / " << n_u64 << " mismatched\n";
    }
    std::cout << "[ct_io_ctct] saved → load ct_a' from disk\n";
    Tensor loaded = io::load_tensor(tmp_path, ctx);
    if (loaded.size() != 1) {
        std::cerr << "[ct_io_ctct] FAIL — loaded.size=" << loaded.size() << "\n";
        return false;
    }
    PhantomCiphertext ct_a_loaded = std::move(loaded[0]);

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::filesystem::remove(std::filesystem::path(tmp_path).parent_path(), ec);

    // Sanity: loaded ct_a' decrypts to same slots as ct_a (the existing
    // roundtrip check already covers this, but assert for clarity).
    {
        auto a_inmem  = decode(ct_a);
        auto a_loaded = decode(ct_a_loaded);
        double max_diff = 0;
        for (std::size_t i = 0; i < a_inmem.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(a_inmem[i] - a_loaded[i]));
        }
        std::cout << "[ct_io_ctct] decode(ct_a) vs decode(ct_a'): max|diff|="
                  << max_diff << " (should be 0)\n";
    }

    std::cout << "[ct_io_ctct] ct_a' × ct_b → decrypt → compare\n";
    auto vals_loaded = decode(ctct(ct_a_loaded, ct_b));

    double max_abs_diff = 0, max_inmem_abs = 0;
    for (std::size_t i = 0; i < vals_inmem.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff,
                                std::abs(vals_inmem[i] - vals_loaded[i]));
        max_inmem_abs = std::max(max_inmem_abs, std::abs(vals_inmem[i]));
    }
    std::cout << "[ct_io_ctct] in-memory ct·ct slot[0..4]:";
    for (int j = 0; j < 5; ++j) std::cout << " " << vals_inmem[j];
    std::cout << "\n[ct_io_ctct] loaded   ct·ct slot[0..4]:";
    for (int j = 0; j < 5; ++j) std::cout << " " << vals_loaded[j];
    std::cout << "\n[ct_io_ctct] max|inmem - loaded| = " << max_abs_diff
              << "   (inmem max|val|=" << max_inmem_abs << ")\n";

    // ct·ct + relin + rescale should be deterministic for a given (ct_a, ct_b)
    // pair under a fixed relin key. Loaded copy of ct_a should produce the
    // SAME result. Non-zero diff => save/load drops state needed for ct·ct.
    const bool basic_pass = (max_abs_diff < 1e-8);
    std::cout << "[ct_io_ctct] basic: " << (basic_pass ? "PASS" : "FAIL") << "\n";

    // ──────────────────────────────────────────────────────────────────
    // Scenario 2: multiply_int_scalar_inplace before save (softmax pattern).
    // softmax_l13 multiplies its output ct by an integer (k_final ≈ 8192)
    // before the final ct·ct. The integer multiplication is 0-level and skips
    // the standard rescale path — does ct_io preserve the resulting state?
    // ──────────────────────────────────────────────────────────────────
    std::cout << "\n[ct_io_ctct] === scenario 2: int_scalar then save/load ===\n";
    PhantomCiphertext ct_int_inmem = encrypt_at_L(slots_a);
    multiply_int_scalar_inplace(pctx, ct_int_inmem, 8192ULL);
    // multiply_int_scalar_inplace fires its kernel on phantom's non-blocking
    // custom stream and returns immediately; ct_io's cudaMemcpy runs on stream
    // 0 and does NOT synchronize with it. OBELISK_CTCT_SYNC=1 forces a
    // device-wide sync before save to isolate that race.
    if (std::getenv("OBELISK_CTCT_SYNC")) {
        std::cout << "[ct_io_ctct] OBELISK_CTCT_SYNC=1 — cudaDeviceSynchronize before save\n";
        cudaDeviceSynchronize();
    }
    std::cout << "[ct_io_ctct] applied multiply_int_scalar(8192) on inmem ct\n";

    // Save BEFORE the post-int_scalar normal-rescale (this is what softmax
    // would do if it saved at this point; in actual softmax the int_scalar
    // is followed by ct·ct mult).  We're testing if the bare int_scalar
    // operation leaves state that save/load loses.
    PhantomCiphertext ct_int_loaded;
    {
        Tensor wrap;
        wrap.push_back(ct_int_inmem);
        io::save_tensor(tmp_path, wrap);
        // DIAG: compare saved-file bytes vs in-memory ct GPU buffer.
        {
            const std::size_t n_u64 = ct_int_inmem.size()
                                    * ct_int_inmem.coeff_modulus_size()
                                    * ct_int_inmem.poly_modulus_degree();
            std::vector<uint64_t> mem_buf(n_u64), file_buf(n_u64);
            cudaDeviceSynchronize();
            cudaMemcpy(mem_buf.data(), ct_int_inmem.data(), n_u64 * 8,
                       cudaMemcpyDeviceToHost);
            std::ifstream f(tmp_path, std::ios::binary);
            f.seekg(8 + 4 + 4 + 64);  // magic + version + count + 1×CtHeader
            f.read(reinterpret_cast<char*>(file_buf.data()), n_u64 * 8);
            std::size_t bad = 0;
            std::size_t first_bad = 0;
            for (std::size_t i = 0; i < n_u64; ++i) {
                if (mem_buf[i] != file_buf[i]) {
                    if (bad == 0) first_bad = i;
                    ++bad;
                }
            }
            std::cout << "[ct_io_ctct] (s2) saved-file vs in-memory poly bytes: "
                      << bad << " / " << n_u64 << " mismatched";
            if (bad) {
                std::cout << "   first @ idx=" << first_bad
                          << "  mem=0x" << std::hex << mem_buf[first_bad]
                          << "  file=0x" << file_buf[first_bad] << std::dec;
            }
            std::cout << "\n";
        }
        // DIAG: snapshot inmem GPU bytes BEFORE load
        const std::size_t n_u64_pre = ct_int_inmem.size()
                                    * ct_int_inmem.coeff_modulus_size()
                                    * ct_int_inmem.poly_modulus_degree();
        std::vector<uint64_t> mem_pre_load(n_u64_pre);
        cudaDeviceSynchronize();
        cudaMemcpy(mem_pre_load.data(), ct_int_inmem.data(),
                   n_u64_pre * 8, cudaMemcpyDeviceToHost);

        Tensor reloaded = io::load_tensor(tmp_path, ctx);
        ct_int_loaded = std::move(reloaded[0]);
        // DIAG: immediately after load, compare loaded GPU buffer vs inmem.
        {
            const std::size_t n_u64 = ct_int_loaded.size()
                                    * ct_int_loaded.coeff_modulus_size()
                                    * ct_int_loaded.poly_modulus_degree();
            std::vector<uint64_t> mem_buf(n_u64), load_buf(n_u64);
            cudaDeviceSynchronize();
            cudaMemcpy(mem_buf.data(),  ct_int_inmem.data(),  n_u64 * 8, cudaMemcpyDeviceToHost);
            cudaMemcpy(load_buf.data(), ct_int_loaded.data(), n_u64 * 8, cudaMemcpyDeviceToHost);
            std::size_t bad = 0;
            std::size_t first_bad = 0;
            for (std::size_t i = 0; i < n_u64; ++i) {
                if (mem_buf[i] != load_buf[i]) {
                    if (bad == 0) first_bad = i;
                    ++bad;
                }
            }
            std::cout << "[ct_io_ctct] (s2 post-load) inmem-post GPU vs loaded GPU: "
                      << bad << " / " << n_u64 << " mismatched";
            if (bad) {
                std::cout << "   first @ idx=" << first_bad
                          << "  mem=0x" << std::hex << mem_buf[first_bad]
                          << "  load=0x" << load_buf[first_bad] << std::dec;
            }
            std::cout << "\n";

            // Compare inmem PRE-load vs inmem POST-load
            std::size_t inmem_changed = 0;
            for (std::size_t i = 0; i < n_u64; ++i) {
                if (mem_pre_load[i] != mem_buf[i]) ++inmem_changed;
            }
            std::cout << "[ct_io_ctct] (s2 post-load) inmem changed by load_tensor: "
                      << inmem_changed << " / " << n_u64 << " words\n";
            // Compare inmem PRE-load vs loaded
            std::size_t pre_vs_load = 0;
            for (std::size_t i = 0; i < n_u64; ++i) {
                if (mem_pre_load[i] != load_buf[i]) ++pre_vs_load;
            }
            std::cout << "[ct_io_ctct] (s2 post-load) inmem-PRE vs loaded: "
                      << pre_vs_load << " / " << n_u64 << " mismatched\n";
            // What does that idx mean? n_u64 = size * coeff * N. Split:
            const std::size_t N = ct_int_loaded.poly_modulus_degree();
            const std::size_t coeff = ct_int_loaded.coeff_modulus_size();
            const std::size_t which_poly = first_bad / (coeff * N);
            const std::size_t which_modulus = (first_bad % (coeff * N)) / N;
            const std::size_t which_idx = first_bad % N;
            std::cout << "[ct_io_ctct] (s2 post-load) first bad @ poly="
                      << which_poly << " modulus_idx=" << which_modulus
                      << " coeff_idx=" << which_idx << "\n";
        }
        std::filesystem::remove(tmp_path, ec);
        std::filesystem::remove(std::filesystem::path(tmp_path).parent_path(), ec);
    }

    // Sanity: decoded values must match (basic decrypt invariant).
    {
        auto d_inmem  = decode(ct_int_inmem);
        auto d_loaded = decode(ct_int_loaded);
        double dec_diff = 0;
        for (std::size_t i = 0; i < d_inmem.size(); ++i) {
            dec_diff = std::max(dec_diff, std::abs(d_inmem[i] - d_loaded[i]));
        }
        std::cout << "[ct_io_ctct] post-int_scalar decode diff: " << dec_diff
                  << " (should be 0)  inmem slot[0]=" << d_inmem[0]
                  << " loaded slot[0]=" << d_loaded[0] << "\n";
    }

    // Direct GPU buffer byte comparison — proves whether ct_io's save/load
    // is bit-exact for the polynomial buffer post-int_scalar.
    {
        const std::size_t n_u64 = ct_int_inmem.size()
                                * ct_int_inmem.coeff_modulus_size()
                                * ct_int_inmem.poly_modulus_degree();
        std::vector<uint64_t> buf_in(n_u64), buf_load(n_u64);
        cudaDeviceSynchronize();
        cudaMemcpy(buf_in.data(),   ct_int_inmem.data(),   n_u64 * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(buf_load.data(), ct_int_loaded.data(),  n_u64 * 8, cudaMemcpyDeviceToHost);
        std::size_t mismatches = 0;
        std::size_t first_bad = 0;
        for (std::size_t i = 0; i < n_u64; ++i) {
            if (buf_in[i] != buf_load[i]) {
                if (mismatches == 0) first_bad = i;
                ++mismatches;
            }
        }
        std::cout << "[ct_io_ctct] GPU polynomial bytes: "
                  << mismatches << " / " << n_u64 << " mismatched";
        if (mismatches > 0) {
            std::cout << "   first @ idx=" << first_bad
                      << "  inmem=0x" << std::hex << buf_in[first_bad]
                      << "  loaded=0x" << buf_load[first_bad] << std::dec;
        }
        std::cout << "\n";
        std::cout << "[ct_io_ctct] inmem.scale=" << std::setprecision(18) << ct_int_inmem.scale()
                  << "  loaded.scale=" << ct_int_loaded.scale() << std::defaultfloat << "\n";
        std::cout << "[ct_io_ctct] inmem.chain=" << ct_int_inmem.chain_index()
                  << "  loaded.chain=" << ct_int_loaded.chain_index() << "\n";
        std::cout << "[ct_io_ctct] inmem.ntt_form=" << ct_int_inmem.is_ntt_form()
                  << "  loaded.ntt_form=" << ct_int_loaded.is_ntt_form() << "\n";
        std::cout << "[ct_io_ctct] inmem.size=" << ct_int_inmem.size()
                  << "  loaded.size=" << ct_int_loaded.size() << "\n";
        std::cout << "[ct_io_ctct] inmem.noise_deg=" << ct_int_inmem.GetNoiseScaleDeg()
                  << "  loaded.noise_deg=" << ct_int_loaded.GetNoiseScaleDeg() << "\n";
        std::cout << "[ct_io_ctct] inmem.corr_factor=" << ct_int_inmem.correction_factor()
                  << "  loaded.corr_factor=" << ct_int_loaded.correction_factor() << "\n";
    }

    // Now ct·ct each version with ct_b and compare.
    auto vals_int_inmem  = decode(ctct(ct_int_inmem,  ct_b));
    auto vals_int_loaded = decode(ctct(ct_int_loaded, ct_b));
    double s2_diff = 0, s2_max = 0;
    for (std::size_t i = 0; i < vals_int_inmem.size(); ++i) {
        s2_diff = std::max(s2_diff,
                           std::abs(vals_int_inmem[i] - vals_int_loaded[i]));
        s2_max  = std::max(s2_max, std::abs(vals_int_inmem[i]));
    }
    std::cout << "[ct_io_ctct] inmem  (int_scalar) ct·ct slot[0..4]:";
    for (int j = 0; j < 5; ++j) std::cout << " " << vals_int_inmem[j];
    std::cout << "\n[ct_io_ctct] loaded (int_scalar) ct·ct slot[0..4]:";
    for (int j = 0; j < 5; ++j) std::cout << " " << vals_int_loaded[j];
    std::cout << "\n[ct_io_ctct] max|inmem - loaded| (int_scalar path) = "
              << s2_diff << "   (inmem max|val|=" << s2_max << ")\n";
    const bool s2_pass = (s2_diff < 1e-8);
    std::cout << "[ct_io_ctct] int_scalar path: " << (s2_pass ? "PASS" : "FAIL") << "\n";

    // ──────────────────────────────────────────────────────────────────
    // Scenario 3: int_scalar then ct·ct + rescale (softmax's actual pattern).
    // softmax never saves immediately after int_scalar — the int_scalar is
    // always followed by ct·ct mult + rescale + set_scale. The rescale
    // *should* normalize the ct state. Does the saved ct still survive
    // a downstream ct·ct?
    // ──────────────────────────────────────────────────────────────────
    std::cout << "\n[ct_io_ctct] === scenario 3: int_scalar → ct·ct + rescale → save/load ===\n";
    PhantomCiphertext ct_pattern_inmem = encrypt_at_L(slots_a);
    multiply_int_scalar_inplace(pctx, ct_pattern_inmem, 8192ULL);
    // Now ct·ct (softmax's "absorb int factor" pattern): multiply by ct_b
    // at same L, relin, rescale, set_scale.
    PhantomCiphertext ct_b_alignedL = ct_b;  // copy ct_b for the alignment
    // ct_pattern_inmem is still at L=3 after int_scalar (0-level op); ct_b
    // is also at L=3. So they align without further modswitch.
    PhantomCiphertext ct_after_pattern = ctct(ct_pattern_inmem, ct_b_alignedL);
    if (std::getenv("OBELISK_CTCT_SYNC")) {
        cudaDeviceSynchronize();
    }
    std::cout << "[ct_io_ctct] applied int_scalar(8192) + ct·ct + rescale; new L="
              << ct_after_pattern.coeff_modulus_size() << "\n";

    // Now save THIS ct (the post-rescale one — analogous to softmax's
    // saved Probs which has been through rescale).
    PhantomCiphertext ct_after_loaded;
    {
        Tensor wrap;
        wrap.push_back(ct_after_pattern);
        io::save_tensor(tmp_path, wrap);
        Tensor reloaded = io::load_tensor(tmp_path, ctx);
        ct_after_loaded = std::move(reloaded[0]);
        std::filesystem::remove(tmp_path, ec);
        std::filesystem::remove(std::filesystem::path(tmp_path).parent_path(), ec);
    }

    // Decode sanity.
    {
        auto d_inmem  = decode(ct_after_pattern);
        auto d_loaded = decode(ct_after_loaded);
        double dec_diff = 0;
        for (std::size_t i = 0; i < d_inmem.size(); ++i) {
            dec_diff = std::max(dec_diff, std::abs(d_inmem[i] - d_loaded[i]));
        }
        std::cout << "[ct_io_ctct] post-pattern decode diff: " << dec_diff
                  << " (should be 0)  inmem slot[0]=" << d_inmem[0] << "\n";
    }

    // Now multiply each version by a FRESH ct_c at the same level — this
    // is the "downstream sm_v ct·ct" scenario.
    // After the pattern, ct_after_pattern is at L=2 (one rescale dropped one).
    // Fresh ct_c also at L=2 to match.
    auto encrypt_at_L2 = [&](const std::vector<double>& slots) {
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), slots, canonical_scale, pt);
        PhantomCiphertext ct;
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
        while (ct.coeff_modulus_size() > ct_after_pattern.coeff_modulus_size()) {
            mod_switch_to_next_inplace(ctx.context(), ct);
        }
        return ct;
    };
    std::vector<double> slots_c(slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots_c[i] = 1.5 + 0.1 * static_cast<double>(i % 1000) / 1000.0;
    }
    PhantomCiphertext ct_c = encrypt_at_L2(slots_c);

    // sm_v's check_inputs requires identical scale; snap.
    const double snap_scale = ct_after_pattern.scale();
    ct_c.set_scale(snap_scale);
    ct_after_loaded.set_scale(snap_scale);

    auto vals_s3_inmem  = decode(ctct(ct_after_pattern,  ct_c));
    auto vals_s3_loaded = decode(ctct(ct_after_loaded,   ct_c));
    double s3_diff = 0, s3_max = 0;
    for (std::size_t i = 0; i < vals_s3_inmem.size(); ++i) {
        s3_diff = std::max(s3_diff,
                           std::abs(vals_s3_inmem[i] - vals_s3_loaded[i]));
        s3_max  = std::max(s3_max, std::abs(vals_s3_inmem[i]));
    }
    std::cout << "[ct_io_ctct] inmem  (pattern) downstream ct·ct slot[0..4]:";
    for (int j = 0; j < 5; ++j) std::cout << " " << vals_s3_inmem[j];
    std::cout << "\n[ct_io_ctct] loaded (pattern) downstream ct·ct slot[0..4]:";
    for (int j = 0; j < 5; ++j) std::cout << " " << vals_s3_loaded[j];
    std::cout << "\n[ct_io_ctct] max|inmem - loaded| (pattern path) = "
              << s3_diff << "   (inmem max|val|=" << s3_max << ")\n";
    const bool s3_pass = (s3_diff < 1e-8);
    std::cout << "[ct_io_ctct] pattern path: " << (s3_pass ? "PASS" : "FAIL") << "\n";

    const bool overall = basic_pass && s2_pass && s3_pass;
    std::cout << "\n[ct_io_ctct] overall: " << (overall ? "PASS" : "FAIL") << "\n";
    return overall;
}

}  // namespace obelisk

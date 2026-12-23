#include "he_ln2_stage.cuh"

#include "bert_ln2_l2.cuh"
#include "bert_ln2_wide.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ln_output.cuh"
#include "npy.cuh"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {
namespace {

constexpr std::size_t kBatch = 256, kSeq = 128, kHidden = 768;
constexpr std::size_t kLevelPreLN2 = 2;   // single_layer.cu LN2 entry level

// Mirrors single_layer.cu:is_hard_ln2 (incl. the OBELISK_LN2WIDE_L11 lever).
bool is_hard_ln2(std::size_t layer_id) {
    (void)layer_id;
    return layer_id >= 2;   // mirrors fused_layer.cu: wide LN2 on layers 2-11 (narrow only on 0 and 1, where every training-split token stays inside the narrow basin)
}

std::vector<double> load_vec768(const std::string& path) {
    auto arr = io::load_npy_f64(path);
    if (arr.data.size() != kHidden) {
        throw std::runtime_error(path + ": expected 768 elements, got " +
                                 std::to_string(arr.data.size()));
    }
    return std::move(arr.data);
}

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    for (auto& ct : cts) {
        while (ct.coeff_modulus_size() > target_L) {
            mod_switch_to_next_inplace(ctx.context(), ct);
        }
    }
}

}  // namespace

bool run_he_ln2_stage(std::size_t layer_id, const std::string& task,
                      const std::string& in_path,
                      const std::string& out_n_path,
                      const std::string& out_a_path) {
    const char* hi_env = std::getenv("OBELISK_LN2WIDE_HI3500");
    const bool hi3500_on = hi_env && *hi_env && std::string(hi_env) != "0";
    const bool wide = is_hard_ln2(layer_id);
    std::cout << "[he-ln2-stage] layer=" << layer_id << " task=" << task
              << " variant=" << (wide ? "wide" : "narrow")
              << " HI3500=" << (hi3500_on ? "on" : "off")
              << "\n  in=" << in_path << "\n  out_n=" << out_n_path
              << "\n  out_a=" << out_a_path << "\n";

    // ── 1. Load flat ResFFN + per-layer γ/β ──────────────────────────────
    std::vector<double> flat;
    std::vector<double> gamma, beta;
    try {
        auto arr = io::load_npy_f64(in_path);
        if (arr.shape.size() != 3 || arr.shape[0] != kBatch ||
            arr.shape[1] != kSeq || arr.shape[2] != kHidden) {
            std::cerr << "[he-ln2-stage] FAIL — input shape != [256,128,768]\n";
            return false;
        }
        flat = std::move(arr.data);
        const std::string wdir = "server/data/" + task + "/folded_12L/layer_" +
                                 std::to_string(layer_id) + "/";
        gamma = load_vec768(wdir + "LN2_gamma.npy");
        beta  = load_vec768(wdir + "LN2_beta.npy");
    } catch (const std::exception& e) {
        std::cerr << "[he-ln2-stage] FAIL — load: " << e.what() << "\n";
        return false;
    }

    // ── 2. Context + Bts (fresh keys — self-contained encrypt/decrypt) ──
    CkksContext ctx(CkksParams::default_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[he-ln2-stage] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();

    // ── 3. Encrypt (column packing) → L=2 ────────────────────────────────
    auto t_e = std::chrono::system_clock::now();
    Tensor res_ffn = encrypt_tensor(ctx, flat, kBatch, kSeq, kHidden);
    modswitch_tensor_to_L(ctx, res_ffn, kLevelPreLN2);
    std::cout << "[he-ln2-stage] encrypt+modswitch: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_e).count() << " s\n";

    // ── 4. Dual LN2 block (narrow / wide per deployed dispatch) ─────────
    blocks::LnDual ln2;
    auto t_l = std::chrono::system_clock::now();
    try {
        ln2 = wide
            ? blocks::bert_ln2_wide::bert_ln_wide_dual(ctx, bts, res_ffn,
                                                       gamma, beta)
            : blocks::bert_ln2_l2::bert_ln_l2_dual(ctx, bts, res_ffn,
                                                   gamma, beta);
    } catch (const std::exception& e) {
        std::cerr << "[he-ln2-stage] FAIL — LN2 block (L" << layer_id
                  << ") threw: " << e.what() << "\n";
        return false;
    }
    std::cout << "[he-ln2-stage] LN2 block: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_l).count()
              << " s  L_n=" << ln2.n[0].coeff_modulus_size()
              << " L_a=" << ln2.a[0].coeff_modulus_size() << "\n";

    // ── 5. Decrypt + write both outputs ─────────────────────────────────
    try {
        io::save_npy_f64(out_n_path, decrypt_tensor(ctx, ln2.n, kBatch, kSeq),
                         {kBatch, kSeq, kHidden});
        io::save_npy_f64(out_a_path, decrypt_tensor(ctx, ln2.a, kBatch, kSeq),
                         {kBatch, kSeq, kHidden});
    } catch (const std::exception& e) {
        std::cerr << "[he-ln2-stage] FAIL — save: " << e.what() << "\n";
        return false;
    }
    std::cout << "[he-ln2-stage] wrote " << out_n_path << ", " << out_a_path << "\n";
    return true;
}

}  // namespace obelisk

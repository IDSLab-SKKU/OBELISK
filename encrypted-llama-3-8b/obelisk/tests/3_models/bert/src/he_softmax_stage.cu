#include "he_softmax_stage.cuh"

#include "attention_config.cuh"
#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "softmax2_l13.cuh"
#include "softmax_exp_c_table.cuh"
#include "softmax_l13.cuh"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {
namespace {

constexpr std::size_t kBatch = 256, kSeq = 128, kHeads = 12, kHeadDim = 64;
constexpr std::size_t kInputL = 13;

// Same construction as bert_check.cu:load_key_mask_slots — KEY-position
// slot-packed mask: mask_slots[sk*B + b] = mask[b, key=sk].
std::vector<double> load_key_mask_slots(const std::string& casc_dir,
                                        bool& have_mask) {
    have_mask = false;
    std::vector<double> mask_slots;
    const std::string paths[] = {casc_dir + "/mask.npy",
                                 casc_dir + "/layer2_mask.npy"};
    for (const std::string& p : paths) {
        try {
            auto arr = io::load_npy_f64(p);
            if (arr.shape.size() != 2 ||
                arr.shape[0] != kBatch || arr.shape[1] != kSeq) {
                std::cerr << "[he-sm-stage] WARN — " << p
                          << " shape mismatch; skipping\n";
                continue;
            }
            mask_slots.assign(kBatch * kSeq, 0.0);
            for (std::size_t b = 0; b < kBatch; ++b)
                for (std::size_t sk = 0; sk < kSeq; ++sk)
                    mask_slots[sk * kBatch + b] = arr.data[b * kSeq + sk];
            have_mask = true;
            std::cout << "[he-sm-stage] loaded key mask from " << p << "\n";
            return mask_slots;
        } catch (const std::exception&) { /* try next */ }
    }
    std::cerr << "[he-sm-stage] WARN — no mask fixture in " << casc_dir
              << "; running UNMASKED (cascade accuracy will be wrong)\n";
    return mask_slots;
}

PhantomCiphertext encrypt_antidiag(CkksContext& ctx,
                                   const std::vector<double>& slots) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), slots, ctx.params().scale, pt, 1);
    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);
    while (ct.coeff_modulus_size() > kInputL) {
        mod_switch_to_next_inplace(ctx.context(), ct);
    }
    return ct;
}

std::vector<double> decrypt_single_ct(const CkksContext& ctx,
                                      const PhantomCiphertext& ct) {
    PhantomPlaintext pt;
    auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
    sk.decrypt(ctx.context(), ct, pt);
    std::vector<double> slots;
    ctx.encoder().decode(ctx.context(), pt, slots);
    return slots;
}

}  // namespace

bool run_he_softmax_stage(std::size_t layer_id, const std::string& task,
                          const std::string& in_path,
                          const std::string& out_path) {
    std::cout << "[he-sm-stage] layer=" << layer_id << " task=" << task
              << "\n  in=" << in_path << "\n  out=" << out_path << "\n";

    // Per-(layer,head) exp_c table — SAME file-presence semantics as the full
    // chain (bert_check.cu:load_softmax_exp_c_table): present → install, absent
    // → global sm1/sm2 fallback. Keeps the hybrid harness a faithful mirror of
    // whichever config the chain runs.
    const std::string exp_c_path = "reference/data/" + task + "/softmax_exp_c.npy";
    try {
        auto tbl = io::load_npy_f64(exp_c_path);
        if (tbl.shape.size() == 2 && tbl.shape[0] == 12 && tbl.shape[1] == 12) {
            blocks::set_softmax_exp_c_table(tbl.data.data());
            std::cout << "[he-sm-stage] exp_c table LOADED from " << exp_c_path << "\n";
        } else {
            std::cerr << "[he-sm-stage] WARN — " << exp_c_path
                      << " shape != [12,12]; using global fallback\n";
            blocks::set_softmax_exp_c_table(nullptr);
        }
    } catch (const std::exception&) {
        std::cout << "[he-sm-stage] no exp_c table (" << exp_c_path
                  << ") — global sm1/sm2 fallback\n";
        blocks::set_softmax_exp_c_table(nullptr);
    }

    // ── 1. Load anti-diag folded scores ─────────────────────────────────
    io::NpyArrayF64 arr;
    try {
        arr = io::load_npy_f64(in_path);
    } catch (const std::exception& e) {
        std::cerr << "[he-sm-stage] FAIL — load " << in_path << ": "
                  << e.what() << "\n";
        return false;
    }
    if (arr.shape.size() != 4 || arr.shape[0] != kHeads ||
        arr.shape[1] != kSeq || arr.shape[2] != kBatch ||
        arr.shape[3] != kSeq) {
        std::cerr << "[he-sm-stage] FAIL — input shape != [12,128,256,128]\n";
        return false;
    }

    // ── 2. Context + Bts (fresh keys — self-contained encrypt/decrypt) ──
    CkksContext ctx(CkksParams::default_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[he-sm-stage] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();

    // ── 3. Mask (cascade_ref). exp_c table already loaded above. ────────
    bool have_mask = false;
    auto mask_slots = load_key_mask_slots(
        "reference/data/" + task + "/cascade_ref", have_mask);
    const std::vector<double>* key_mask = have_mask ? &mask_slots : nullptr;

    // ── 4. Per head: encrypt → sm1/sm2 block → decrypt ──────────────────
    const AttentionConfig cfg_one{1, kHeadDim};
    const bool use_sm2 = (layer_id == 2);
    std::vector<double> out_buf(kHeads * kSeq * kBatch * kSeq, 0.0);
    std::vector<double> slot_buf(kBatch * kSeq);

    for (std::size_t h = 0; h < kHeads; ++h) {
        auto t_h = std::chrono::system_clock::now();
        std::vector<Tensor> one_in(1);
        one_in[0].reserve(kSeq);
        for (std::size_t i = 0; i < kSeq; ++i) {
            const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
            for (std::size_t sq = 0; sq < kSeq; ++sq)
                for (std::size_t b = 0; b < kBatch; ++b)
                    slot_buf[sq * kBatch + b] = arr.data[base_hi + b * kSeq + sq];
            one_in[0].push_back(encrypt_antidiag(ctx, slot_buf));
        }

        std::vector<Tensor> one_out;
        try {
            // Mirrors 2_pipeline/attention/3_softmax/src/softmax.cu dispatch.
            // stab_const 13.0 matches the pipeline dispatch (softmax.cu); softmax_check.cu's 12.5 is a pre-calibration residual.
            one_out = use_sm2
                ? blocks::softmax2_l13::softmax(
                      ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                      layer_id, /*qk_folded_in_weights=*/true,
                      /*target_output_L=*/3, /*global_head_index=*/h,
                      /*stab_const=*/13.0, /*newton_iters=*/6, key_mask)
                : blocks::softmax_l13::softmax(
                      ctx, bts, std::move(one_in), cfg_one, kBatch, kSeq,
                      layer_id, /*qk_folded_in_weights=*/true,
                      /*target_output_L=*/3, /*global_head_index=*/h,
                      /*stab_const=*/13.0, /*newton_iters=*/6, key_mask);
        } catch (const std::exception& e) {
            std::cerr << "[he-sm-stage] FAIL — softmax(L" << layer_id
                      << ", h" << h << ") threw: " << e.what() << "\n";
            return false;
        }

        for (std::size_t i = 0; i < kSeq; ++i) {
            auto slots = decrypt_single_ct(ctx, one_out[0][i]);
            const std::size_t base_hi = ((h * kSeq + i) * kBatch) * kSeq;
            for (std::size_t sq = 0; sq < kSeq; ++sq)
                for (std::size_t b = 0; b < kBatch; ++b)
                    out_buf[base_hi + b * kSeq + sq] = slots[sq * kBatch + b];
        }
        std::cout << "[he-sm-stage] head " << h << " done"
                  << "  L_out=" << one_out[0][0].coeff_modulus_size()
                  << " ("
                  << std::chrono::duration<double>(
                         std::chrono::system_clock::now() - t_h).count()
                  << " s)\n";
    }

    // ── 5. Write anti-diag probs ─────────────────────────────────────────
    try {
        io::save_npy_f64(out_path, out_buf, {kHeads, kSeq, kBatch, kSeq});
    } catch (const std::exception& e) {
        std::cerr << "[he-sm-stage] FAIL — save " << out_path << ": "
                  << e.what() << "\n";
        return false;
    }
    std::cout << "[he-sm-stage] wrote " << out_path << "\n";
    return true;
}

}  // namespace obelisk

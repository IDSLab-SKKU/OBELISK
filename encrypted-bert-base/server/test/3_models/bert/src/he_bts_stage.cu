#include "he_bts_stage.cuh"

#include "bts.cuh"
#include "bts_attn.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

namespace obelisk {
namespace {
constexpr std::size_t kBatch = 256, kSeq = 128, kHidden = 768;
}

bool run_he_bts_stage(const std::string& in_path, const std::string& out_path) {
    std::cout << "[he-bts-stage] in=" << in_path << "\n  out=" << out_path << "\n";

    std::vector<double> flat;
    try {
        auto arr = io::load_npy_f64(in_path);
        if (arr.shape.size() != 3 || arr.shape[0] != kBatch ||
            arr.shape[1] != kSeq || arr.shape[2] != kHidden) {
            std::cerr << "[he-bts-stage] FAIL — input shape != [256,128,768]\n";
            return false;
        }
        flat = std::move(arr.data);
    } catch (const std::exception& e) {
        std::cerr << "[he-bts-stage] FAIL — load: " << e.what() << "\n";
        return false;
    }

    CkksContext ctx(CkksParams::default_preset());
    auto t_b = std::chrono::system_clock::now();
    Bts bts(ctx, BtsParams::default_preset());
    std::cout << "[he-bts-stage] Bts setup: "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_b).count() << " s\n";
    (void)ctx.relin_key();

    Tensor x = encrypt_tensor(ctx, flat, kBatch, kSeq, kHidden);

    auto t_l = std::chrono::system_clock::now();
    Tensor y;
    try {
        y = pipeline::bts_attn(ctx, bts, std::move(x));
    } catch (const std::exception& e) {
        std::cerr << "[he-bts-stage] FAIL — bts_attn threw: " << e.what() << "\n";
        return false;
    }
    std::cout << "[he-bts-stage] bts_attn (768 boot): "
              << std::chrono::duration<double>(
                     std::chrono::system_clock::now() - t_l).count()
              << " s  L_out=" << y[0].coeff_modulus_size() << "\n";

    try {
        io::save_npy_f64(out_path, decrypt_tensor(ctx, y, kBatch, kSeq),
                         {kBatch, kSeq, kHidden});
    } catch (const std::exception& e) {
        std::cerr << "[he-bts-stage] FAIL — save: " << e.what() << "\n";
        return false;
    }
    std::cout << "[he-bts-stage] wrote " << out_path << "\n";
    return true;
}

}  // namespace obelisk

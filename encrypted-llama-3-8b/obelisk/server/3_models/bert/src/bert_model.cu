#include "bert_model.cuh"

#include "matmul_ptct.cuh"   // blocks::DevWeight
#include "npy.cuh"           // io::load_npy_f64

#include <cstdlib>   // std::getenv, std::atof
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace obelisk::models::bert {

namespace {

constexpr std::size_t kHidden = 768;
constexpr std::size_t kHInter = 3072;

// Read OBELISK_BTS1_PRESCALE once.  Returns 1.0 (no-op) when unset or ≤ 0.
// Applied at load time to W_O and b_O only (attention self-output projection).
// Matches the bts_attn post-boot multiply-by-P: by dividing these weights/biases
// by P at load time, every res_attn slot is pre-divided by P before the BTS, so
// bts_attn's multiply_int_scalar_inplace(P) restores the original magnitude.
double bts1_prescale() {
    static const double val = [] {
        const char* e = std::getenv("OBELISK_BTS1_PRESCALE");
        if (!e) return 1.0;
        const double v = std::atof(e);
        return (v > 0.0) ? v : 1.0;
    }();
    return val;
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

}  // namespace

pipeline::SingleLayerWeights load_folded_layer(const std::string& task,
                                               std::size_t        layer_id,
                                               const std::string& data_root) {
    const std::string d = data_root + "/" + task + "/folded_12L/layer_" +
                          std::to_string(layer_id);

    pipeline::SingleLayerWeights w{};
    w.W_Q = blocks::DevWeight(load_2d(d + "/W_Q.npy", kHidden, kHidden),
                              kHidden, kHidden);
    w.W_K = blocks::DevWeight(load_2d(d + "/W_K.npy", kHidden, kHidden),
                              kHidden, kHidden);
    w.W_V = blocks::DevWeight(load_2d(d + "/W_V.npy", kHidden, kHidden),
                              kHidden, kHidden);
    w.b_Q = load_1d(d + "/b_Q.npy", kHidden);
    w.b_K = load_1d(d + "/b_K.npy", kHidden);
    w.b_V = load_1d(d + "/b_V.npy", kHidden);
    {
        // W_O / b_O prescale fold: when OBELISK_BTS1_PRESCALE=P>1, multiply both
        // by 1/P so that the self-output projection produces Y_O/P, making
        // res_attn = (X_a/P + Y_O/P) = (original res_attn)/P before the BTS.
        // bts_attn then multiplies back by P after the boot to restore magnitude.
        // Guard: fold factor read once via static initializer → applied exactly
        // once per load call, never double-applied even if W_O is reused.
        const double fold = 1.0 / bts1_prescale();  // 1.0 when prescale==1 (no-op)
        auto W_O_flat = load_2d(d + "/W_O.npy", kHidden, kHidden);
        auto b_O_vec  = load_1d(d + "/b_O.npy", kHidden);
        if (fold != 1.0) {
            for (double& v : W_O_flat) v *= fold;
            for (double& v : b_O_vec)  v *= fold;
        }
        // Complex-paired SM·V ×2 absorption (OBELISK_SMV_COMPLEX): the fused
        // attention's deployed concat path projects the (2×AttnOut) concat
        // through w.W_O, so halving W_O cancels the block's ×2. b_O is added
        // after the matmul and V's bias rides inside AttnOut (already halved by
        // W_O), so only the matrix is scaled. Gated on the same env that
        // switches SM·V to its complex branch → real path byte-for-byte
        // unchanged. (The qkt ½ lives in build_head_weights' hw.Wq/hw.bq, which
        // the fused loop uses for Q — w.W_Q here is unused on the fused path.)
        if (const char* e = std::getenv("OBELISK_SMV_COMPLEX");
            e && e[0] != '\0' && std::string(e) != "0") {
            for (double& v : W_O_flat) v *= 0.5;
        }
        w.W_O = blocks::DevWeight(W_O_flat, kHidden, kHidden);
        w.b_O = std::move(b_O_vec);
    }
    w.LN1_gamma = load_1d(d + "/LN1_gamma.npy", kHidden);
    w.LN1_beta  = load_1d(d + "/LN1_beta.npy",  kHidden);
    w.W_inter = blocks::DevWeight(load_2d(d + "/W_inter.npy", kHidden, kHInter),
                                  kHidden, kHInter);
    w.b_inter = load_1d(d + "/b_inter.npy", kHInter);
    w.W_outer = blocks::DevWeight(load_2d(d + "/W_outer.npy", kHInter, kHidden),
                                  kHInter, kHidden);
    w.b_outer = load_1d(d + "/b_outer.npy", kHidden);
    w.LN2_gamma = load_1d(d + "/LN2_gamma.npy", kHidden);
    w.LN2_beta  = load_1d(d + "/LN2_beta.npy",  kHidden);
    w.eps = 1e-12;
    return w;
}

}  // namespace obelisk::models::bert

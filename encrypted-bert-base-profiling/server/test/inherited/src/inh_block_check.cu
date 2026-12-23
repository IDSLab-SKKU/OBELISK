// inh_block_check — HE block checks for the (4,21,1) inherited operators,
// without bootstrap keys (relin key only), against plaintext fixtures (the
// fixture generator is not included). A client-role test process: it draws its own keys, encrypts and
// decrypts; the encrypted cascade (--bert-step) never runs this.
//
//   inh_block_check --ln   <in.npy> <ref.npy> <mask.npy>   # [256,128,768]: MOAI LN at L=21
//   inh_block_check --gelu <in.npy> <ref.npy> <mask.npy>   # [256,128,K]:  THOR GELU at L=13
//   inh_block_check --moai-gelu <in.npy> <ref.npy> <mask.npy>     # [256,128,K]: MOAI gelu_v2 at L=9
//   inh_block_check --moai-softmax <in.npy> <ref.npy> <mask.npy>  # [256,128,128]: MOAI softmax_boot at L=13
//   (an optional 5th argument saves the decrypted HE output as .npy)
//
// The two MOAI modes check the MOAI-row blocks (OBELISK_INH_GELU=moai,
// OBELISK_INH_SOFTMAX=moai) against plaintext fixtures that evaluate MOAI's own
// polynomials, so the expected
// result is cos ≈ 1. --moai-gelu encrypts x/64 (the FC1 fold), drops it to L=9
// (MOAI's GELU input level) and runs moai_gelu::gelu(in_scale 1/64). The fixture
// holds raw FC1 outputs x ∈ [−20, 10]. --moai-softmax takes one head's scores in
// the anti-diagonal layout in[b, sq, i] = Score[b, sq, (sq+i) mod 128] with
// Score = QKᵀ/√HD, encrypts in_scale·Score (OBELISK_INH_CHECK_SM_IN_SCALE,
// default 1/32 = the layer-0 bundle fold), drops it to L=13 and runs
// moai_softmax::softmax with MOAI's c for layer OBELISK_INH_CHECK_LAYER
// (default 0) and the key mask from mask.npy. It needs bootstrap keys on the
// L=21, α=1 chain (OBELISK_SWEEP_REMAINING=20 OBELISK_SWEEP_ALPHA=1). Both modes
// print the per-call ct·ct multiplication, relinearization and rotation counts
// from Phantom's op counters (the softmax count has one bootstrap subtracted),
// to compare with the static counts in moai_gelu/spec.md and moai_softmax/spec.md.
//
// --ln encrypts x and drops it to L=21 (the bootstrap output level under
// OBELISK_SWEEP_REMAINING=20 OBELISK_SWEEP_ALPHA=1), runs moai_ln::layernorm(eps 1e-12, out_scale 1) and
// compares n with ref. --gelu encrypts s = x/64, drops it to L=13 (the FFN's FC1
// output level), runs blocks::gelu (THOR deg-31∘27 under OBELISK_INHERITED=1) and
// compares with ref. Both report cosine and errors over real tokens (mask = 1)
// and the output level.

#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "npy.cuh"
#include "gelu.cuh"
#include "moai_ln.cuh"
#include "moai_gelu.cuh"
#include "moai_softmax.cuh"
#include "bts.cuh"
#include "modswitch.cuh"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace obelisk;

// Phantom's always-on op counters (thirdparty/phantom-fhe/src/evaluate.cu).
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hmul();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_relin();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_galois();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hconj();

namespace {

struct OpSnap {
    unsigned long long hmul, relin, galois, hconj;
    static OpSnap now() {
        return {obelisk_opcount_hmul(), obelisk_opcount_relin(),
                obelisk_opcount_galois(), obelisk_opcount_hconj()};
    }
};
// (b − a) − (bts1 − bts0)·nbts, divided by `calls`.
void print_ops(const char* tag, const OpSnap& a, const OpSnap& b, double calls,
               const OpSnap* bts0 = nullptr, const OpSnap* bts1 = nullptr, double nbts = 0) {
    auto d = [&](unsigned long long OpSnap::*f) {
        double v = static_cast<double>(b.*f - a.*f);
        if (bts0 && bts1) v -= nbts * static_cast<double>((*bts1).*f - (*bts0).*f);
        return v / calls;
    };
    std::cout << "  [" << tag << "] ops per call: hmul " << d(&OpSnap::hmul)
              << "  relin " << d(&OpSnap::relin)
              << "  rot " << d(&OpSnap::galois) - d(&OpSnap::hconj)
              << "  conj " << d(&OpSnap::hconj) << "\n";
}

double env_double(const char* name, double dflt) {
    if (const char* e = std::getenv(name)) if (*e) return std::atof(e);
    return dflt;
}

constexpr std::size_t kB = 256, kS = 128;

std::vector<double> load3(const std::string& path, std::size_t& H) {
    auto a = io::load_npy_f64(path);
    if (a.shape.size() != 3 || a.shape[0] != kB || a.shape[1] != kS)
        throw std::runtime_error(path + ": expected [256,128,H]");
    H = a.shape[2];
    return a.data;
}

int compare(const std::vector<double>& he, const std::vector<double>& ref,
            const std::vector<double>& mask, std::size_t H, const char* tag) {
    double dot = 0, nh = 0, nr = 0, maxe = 0, sume = 0, maxr = 0;
    std::size_t n = 0, nonfinite = 0;
    for (std::size_t b = 0; b < kB; ++b)
        for (std::size_t s = 0; s < kS; ++s) {
            if (mask[b * kS + s] == 0.0) continue;
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t i = (b * kS + s) * H + h;
                if (!std::isfinite(he[i])) { ++nonfinite; continue; }
                dot += he[i] * ref[i]; nh += he[i] * he[i]; nr += ref[i] * ref[i];
                const double e = std::abs(he[i] - ref[i]);
                maxe = std::max(maxe, e); sume += e; ++n;
                maxr = std::max(maxr, std::abs(ref[i]));
            }
        }
    const double cos = dot / std::sqrt(nh * nr);
    std::cout << std::scientific << std::setprecision(4)
              << "  [" << tag << "] real-token entries " << n << "  nonfinite " << nonfinite << "\n"
              << "  [" << tag << "] cos(HE, plaintext) = " << std::fixed << std::setprecision(8) << cos << "\n"
              << std::scientific << std::setprecision(4)
              << "  [" << tag << "] mean|e| = " << sume / n << "  max|e| = " << maxe
              << "  max|ref| = " << maxr << std::defaultfloat << "\n";
    const bool pass = nonfinite == 0 && cos >= 0.9999;
    std::cout << "[" << tag << "] " << (pass ? "PASS" : "FAIL") << " (gate: finite && cos >= 0.9999)\n";
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string m1 = argc > 1 ? argv[1] : "";
    if ((argc != 5 && argc != 6) ||
        (m1 != "--ln" && m1 != "--gelu" && m1 != "--moai-gelu" && m1 != "--moai-softmax")) {
        std::cerr << "usage: inh_block_check --ln|--gelu|--moai-gelu|--moai-softmax "
                     "<in.npy> <ref.npy> <mask.npy> [out.npy]\n";
        return 2;
    }
    const std::string mode = argv[1];
    std::size_t H = 0, Hr = 0;
    std::vector<double> x = load3(argv[2], H);
    std::vector<double> ref = load3(argv[3], Hr);
    auto m = io::load_npy_f64(argv[4]);
    if (Hr != H || m.data.size() != kB * kS) { std::cerr << "shape mismatch\n"; return 2; }

    CkksContext ctx(CkksParams::default_preset(), CkksContext::Role::client);
    (void)ctx.relin_key();
    const double canonical = ctx.params().scale;

    if (mode == "--gelu" || mode == "--moai-gelu")
        for (double& v : x) v /= 64.0;   // the FC1 fold: the block receives s = x/64
    const double sm_in_scale = env_double("OBELISK_INH_CHECK_SM_IN_SCALE", 1.0 / 32.0);
    const std::size_t sm_layer = static_cast<std::size_t>(env_double("OBELISK_INH_CHECK_LAYER", 0.0));
    if (mode == "--moai-softmax") {
        if (H != kS) { std::cerr << "--moai-softmax: expected [256,128,128] scores\n"; return 2; }
        for (double& v : x) v *= sm_in_scale;   // the folded_12L W_Q·W_K fold
    }
    // Bootstrap engine only for the softmax (its row-sum bootstrap).
    std::unique_ptr<Bts> bts;
    OpSnap bts0{}, bts1{};
    double bts_secs = 0.0;
    if (mode == "--moai-softmax") {
        bts = std::make_unique<Bts>(ctx, BtsParams::default_preset());
        // One standalone bootstrap: its op counts are subtracted from the block's.
        std::vector<double> probe(kB * kS, 0.5);
        Tensor pc = encrypt_tensor(ctx, probe, kB, kS, 1);
        primitives::modswitch_inplace(ctx, pc[0], 1);
        pc[0].set_scale(canonical);
        cudaDeviceSynchronize();
        const auto tb = std::chrono::steady_clock::now();
        bts0 = OpSnap::now();
        PhantomCiphertext r = bts->apply(pc[0]);
        bts1 = OpSnap::now();
        cudaDeviceSynchronize();
        bts_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
        std::cout << "  standalone bootstrap: " << bts_secs << " s, output L=" << r.coeff_modulus_size() << "\n";
    }
    Tensor ct = encrypt_tensor(ctx, x, kB, kS, H);
    std::cout << "  encrypted " << H << " ct at L=" << ct[0].coeff_modulus_size() << "\n";
    for (auto& c : ct) c.set_scale(canonical);

    const auto t0 = std::chrono::steady_clock::now();
    const OpSnap s0 = OpSnap::now();
    Tensor out;
    if (mode == "--moai-gelu") {
        for (auto& c : ct) primitives::modswitch_inplace(ctx, c, 9);
        std::cout << "  moai_gelu input L=" << ct[0].coeff_modulus_size() << "\n";
        out = blocks::moai_gelu::gelu(ctx, ct, 1.0 / 64.0, 1.0);
    } else if (mode == "--moai-softmax") {
        for (auto& c : ct) primitives::modswitch_inplace(ctx, c, 13);
        std::cout << "  moai_softmax input L=" << ct[0].coeff_modulus_size() << ", layer " << sm_layer
                  << " (c = " << blocks::moai_softmax::minus_index(sm_layer) << "), in_scale "
                  << sm_in_scale << ", bootstrap prescale 1/" << blocks::moai_softmax::bts_prescale() << "\n";
        std::vector<double> km(kB * kS);   // key mask, slot sk·batch + b
        for (std::size_t b = 0; b < kB; ++b)
            for (std::size_t s = 0; s < kS; ++s) km[s * kB + b] = m.data[b * kS + s];
        std::vector<Tensor> in(1);
        in[0] = std::move(ct);
        std::vector<Tensor> o = blocks::moai_softmax::softmax(ctx, *bts, std::move(in), kB, kS,
                                                              sm_layer, sm_in_scale, 3, &km);
        out = std::move(o[0]);
    } else if (mode == "--ln") {
        // A bootstrap returns L=21; above it sit the 51-bit boot primes, which
        // the canonical 2^46 scale does not match.
        for (auto& c : ct) primitives::modswitch_inplace(ctx, c, 21);
        out = blocks::moai_ln::layernorm(ctx, std::move(ct), 1e-12, 1.0);
    } else {
        for (auto& c : ct) primitives::modswitch_inplace(ctx, c, 13);
        out = blocks::gelu(ctx, ct);
    }
    cudaDeviceSynchronize();
    const OpSnap s1 = OpSnap::now();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  " << mode.substr(2) << " done in " << secs << " s, output L="
              << out[0].coeff_modulus_size() << "\n";
    if (mode == "--moai-gelu")
        print_ops("moai_gelu", s0, s1, static_cast<double>(H));                 // per ciphertext
    if (mode == "--moai-softmax") {
        print_ops("moai_softmax", s0, s1, 1.0, &bts0, &bts1, 1.0);             // per head, BTS excluded
        std::cout << "  moai_softmax without its bootstrap: " << secs - bts_secs << " s (one head)\n";
    }

    std::vector<double> he = decrypt_tensor(ctx, out, kB, kS);
    if (argc == 6) io::save_npy_f64(argv[5], he, {kB, kS, H});
    return compare(he, ref, m.data, H, mode.substr(2).c_str());
}

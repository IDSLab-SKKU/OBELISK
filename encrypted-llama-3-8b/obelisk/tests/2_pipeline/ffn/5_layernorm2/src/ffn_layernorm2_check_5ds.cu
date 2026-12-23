// Stage gate: pipeline::ffn_layernorm2 — 5-dataset chain validation (affine mode).
//   <ds>/12_ffn_residual/ResFFN.ctbin (L=2) → LN2 (γ,β applied) → vs LN2_out.npy.
#include "ffn_layernorm2_check.cuh"

#include "bts.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "ffn_layernorm2.cuh"
#include "npy.cuh"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk {
namespace {
constexpr std::size_t kBatch = 256, kSeq = 128, kHidden = 768;
constexpr std::array<const char*, 5> kDatasets = {"sst2", "qnli", "rte", "mrpc", "benign"};
std::string in_path(const std::string& d)  { return "obelisk/server/data/" + d + "/12_ffn_residual/ResFFN.ctbin"; }
std::string out_dir(const std::string& d)  { return "obelisk/server/data/" + d + "/13_ffn_layernorm2"; }
std::string ref_path(const std::string& d) { return "reference/data/" + d + "/layer0/results/LN2_out.npy"; }
double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot=0,nx=0,ny=0; for (std::size_t i=0;i<x.size();++i){dot+=x[i]*y[i];nx+=x[i]*x[i];ny+=y[i]*y[i];}
    return dot/(std::sqrt(nx)*std::sqrt(ny)); }
double meanerr(const std::vector<double>& x, const std::vector<double>& y){double s=0;for(std::size_t i=0;i<x.size();++i)s+=std::abs(x[i]-y[i]);return s/x.size();}
double maxerr(const std::vector<double>& x, const std::vector<double>& y){double m=0;for(std::size_t i=0;i<x.size();++i)m=std::max(m,std::abs(x[i]-y[i]));return m;}
}  // namespace

bool run_ffn_layernorm2_check_5ds() {
    std::cout << "[ffn-layernorm2-5ds] chain: ResFFN.ctbin(L=2) → LN2(affine) → vs LN2_out.npy\n"
              << "[ffn-layernorm2-5ds] constructing CkksContext + Bts (~8 s) ...\n";
    CkksContext ctx(CkksParams::default_preset());
    Bts bts(ctx, BtsParams::default_preset());
    std::vector<double> gamma = io::load_npy_f64_1d("reference/data/bert_base/layer0/weights/LN2_gamma.npy");
    std::vector<double> beta  = io::load_npy_f64_1d("reference/data/bert_base/layer0/weights/LN2_beta.npy");
    if (gamma.size()!=kHidden || beta.size()!=kHidden) { std::cerr << "[ffn-layernorm2-5ds] FAIL — γ/β size\n"; return false; }

    constexpr double kCos = 0.999, kMean = 5e-2, kMax = 0.6;
    bool all_pass = true;
    std::cout << "\n  ┌─────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    for (const char* dsc : kDatasets) {
        const std::string ds = dsc;
        std::vector<double> ref; Tensor ct_in;
        try {
            std::size_t b,s,h; ref = io::load_npy_f64_3d(ref_path(ds), b, s, h);
            if (b!=kBatch||s!=kSeq||h!=kHidden) throw std::runtime_error("LN2_out.npy shape");
            ct_in = io::load_tensor(in_path(ds), ctx);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-layernorm2-5ds/" << ds << "] FAIL — load: " << e.what() << "\n"; all_pass=false; continue;
        }
        Tensor out;
        try {
            out = pipeline::ffn_layernorm2(ctx, bts, ct_in, gamma, beta, 1e-12, /*fuse_affine=*/true);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-layernorm2-5ds/" << ds << "] FAIL — stage: " << e.what() << "\n"; all_pass=false; continue;
        }
        const std::size_t L_out = out[0].coeff_modulus_size();
        std::vector<double> he = decrypt_tensor(ctx, out, kBatch, kSeq);
        const double c=cosine(ref,he), me=meanerr(ref,he), mx=maxerr(ref,he);
        const bool pass=(c>=kCos)&&(me<=kMean)&&(mx<=kMax)&&std::isfinite(c)&&std::isfinite(mx);
        all_pass &= pass;
        std::cout << "  │ " << std::left << std::setw(7) << ds << " │ " << std::right << std::scientific << std::setprecision(6)
                  << c << " │ " << me << " │ " << mx << " │ " << (pass?"PASS":"FAIL") << " │  (L=" << L_out << ")\n";
        if (pass) {
            try { std::filesystem::create_directories(out_dir(ds));
                  io::save_tensor(out_dir(ds) + "/LN2_out.ctbin", out); }
            catch (const std::exception& e) { std::cerr << "  WARN save: " << e.what() << "\n"; }
        }
    }
    std::cout << "  └─────────┴──────────────┴──────────────┴──────────────┴──────┘\n"
              << "[ffn-layernorm2-5ds] gates: cosine ≥ " << kCos << "  mean|e| ≤ " << kMean << "  max|e| ≤ " << kMax << "\n"
              << "[ffn-layernorm2-5ds] " << (all_pass?"PASS":"FAIL") << "\n";
    return all_pass;
}
}  // namespace obelisk

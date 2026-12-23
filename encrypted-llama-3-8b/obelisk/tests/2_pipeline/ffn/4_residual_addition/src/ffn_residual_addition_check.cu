// Stage gate: pipeline::ffn_residual_addition — 5-dataset chain validation.
//   ResFFN = X + Y_outer,  X = LN1 (skip),  Y_outer' = Y_outer + b_outer (FC2 bias fold).
#include "ffn_residual_addition_check.cuh"

#include "bias_add.cuh"
#include "ckks_context.cuh"
#include "ckks_params.cuh"
#include "codec.cuh"
#include "ct_io.cuh"
#include "ffn_residual_addition.cuh"
#include "npy.cuh"

#include <array>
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

std::string yo_path(const std::string& d)  { return "obelisk/server/data/" + d + "/11_ffn_final/Y_outer.ctbin"; }
std::string ln1_path(const std::string& d) { return "obelisk/server/data/" + d + "/8_layernorm1/LN1.ctbin"; }
std::string out_dir(const std::string& d)  { return "obelisk/server/data/" + d + "/12_ffn_residual"; }
std::string ref_path(const std::string& d) { return "reference/data/" + d + "/layer0/results/ResFFN.npy"; }

double cosine(const std::vector<double>& x, const std::vector<double>& y) {
    double dot = 0, nx = 0, ny = 0;
    for (std::size_t i = 0; i < x.size(); ++i) { dot += x[i]*y[i]; nx += x[i]*x[i]; ny += y[i]*y[i]; }
    return dot / (std::sqrt(nx)*std::sqrt(ny));
}
double meanerr(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0; for (std::size_t i = 0; i < x.size(); ++i) s += std::abs(x[i]-y[i]); return s/x.size();
}
double maxerr(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0; for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::abs(x[i]-y[i])); return m;
}
}  // namespace

bool run_ffn_residual_addition_check_5ds() {
    std::cout << "[ffn-residual-5ds] chain: Y_outer.ctbin(L=2)+b_outer + LN1.ctbin(skip) → ResFFN, vs ResFFN.npy\n";
    CkksContext ctx(CkksParams::default_preset());
    std::vector<double> b_outer = io::load_npy_f64_1d("reference/data/bert_base/layer0/weights/b_outer.npy");
    if (b_outer.size() != kHidden) { std::cerr << "[ffn-residual-5ds] FAIL — b_outer size\n"; return false; }

    constexpr double kCos = 0.999, kMean = 5e-2, kMax = 2.0;  // chained: accumulated cascade noise
    bool all_pass = true;
    std::cout << "\n  ┌─────────┬──────────────┬──────────────┬──────────────┬──────┐\n"
              << "  │ dataset │   cosine     │  mean |e|    │  max  |e|    │ gate │\n"
              << "  ├─────────┼──────────────┼──────────────┼──────────────┼──────┤\n";
    for (const char* dsc : kDatasets) {
        const std::string ds = dsc;
        std::vector<double> ref;
        Tensor y_outer, ln1;
        try {
            std::size_t b,s,h; ref = io::load_npy_f64_3d(ref_path(ds), b, s, h);
            if (b!=kBatch||s!=kSeq||h!=kHidden) throw std::runtime_error("ResFFN.npy shape");
            y_outer = io::load_tensor(yo_path(ds), ctx);
            ln1     = io::load_tensor(ln1_path(ds), ctx);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-residual-5ds/" << ds << "] FAIL — load: " << e.what() << "\n"; all_pass=false; continue;
        }
        // fold FC2 bias into Y_outer, then ResFFN = LN1 + Y_outer'
        blocks::bias_add_inplace(ctx, y_outer, b_outer);
        Tensor res;
        try {
            res = pipeline::ffn_residual_addition(ctx, std::move(ln1), y_outer);
        } catch (const std::exception& e) {
            std::cerr << "[ffn-residual-5ds/" << ds << "] FAIL — stage: " << e.what() << "\n"; all_pass=false; continue;
        }
        const std::size_t L_out = res[0].coeff_modulus_size();
        std::vector<double> he = decrypt_tensor(ctx, res, kBatch, kSeq);
        const double c = cosine(ref, he), me = meanerr(ref, he), mx = maxerr(ref, he);
        const bool pass = (c>=kCos)&&(me<=kMean)&&(mx<=kMax)&&std::isfinite(c)&&std::isfinite(mx);
        all_pass &= pass;
        std::cout << "  │ " << std::left << std::setw(7) << ds << " │ " << std::right << std::scientific << std::setprecision(6)
                  << c << " │ " << me << " │ " << mx << " │ " << (pass?"PASS":"FAIL") << " │  (L=" << L_out << ")\n";
        if (pass) {
            try { std::filesystem::create_directories(out_dir(ds));
                  io::save_tensor(out_dir(ds) + "/ResFFN.ctbin", res); }
            catch (const std::exception& e) { std::cerr << "  WARN save: " << e.what() << "\n"; }
        }
    }
    std::cout << "  └─────────┴──────────────┴──────────────┴──────────────┴──────┘\n"
              << "[ffn-residual-5ds] gates: cosine ≥ " << kCos << "  mean|e| ≤ " << kMean << "  max|e| ≤ " << kMax << "\n"
              << "[ffn-residual-5ds] " << (all_pass?"PASS":"FAIL") << "\n";
    return all_pass;
}
}  // namespace obelisk

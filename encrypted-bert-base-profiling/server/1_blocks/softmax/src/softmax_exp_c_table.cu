// Per-(layer, head) softmax exp_c calibration table — shared impl.
// See include/softmax_exp_c_table.cuh for rationale.

#include "softmax_exp_c_table.cuh"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace obelisk::blocks {

namespace {
constexpr std::size_t kNumLayers = 12;
constexpr std::size_t kNumHeads  = 12;
constexpr std::size_t kTableSize = kNumLayers * kNumHeads;  // 144

// Process-global table. `g_have_table` gates whether any table is installed;
// when false the accessor always returns the caller's fallback (back-compat).
std::array<double, kTableSize> g_table{};
bool                           g_have_table = false;
}  // namespace

void set_softmax_exp_c_table(const double* table) {
    if (table == nullptr) {
        g_have_table = false;
        return;
    }
    for (std::size_t i = 0; i < kTableSize; ++i) g_table[i] = table[i];
    // SM2FIX (env-gated, default OFF): OBELISK_SM2_EXPC_L2_SCALE = 12 comma-separated per-head factors for
    // layer 2's row, Σmax_deployed / Σmax_refit measured on training data, so each head's largest scaled
    // row-sum lands where the deployed table put it (run.sh SM2FIX=1).
    if (const char* e = std::getenv("OBELISK_SM2_EXPC_L2_SCALE"); e != nullptr && *e != '\0') {
        const std::string s(e);
        std::size_t pos = 0, h = 0;
        while (h < kNumHeads && pos <= s.size()) {
            const std::size_t q = s.find(',', pos);
            g_table[2 * kNumHeads + h] *= std::stod(s.substr(pos, q == std::string::npos ? std::string::npos : q - pos));
            ++h;
            if (q == std::string::npos) break;
            pos = q + 1;
        }
        if (h != kNumHeads) throw std::runtime_error("OBELISK_SM2_EXPC_L2_SCALE: need 12 comma-separated factors");
    }
    g_have_table = true;
}

double softmax_exp_c_for(std::size_t layer_id, std::size_t head_id,
                         double fallback) {
    if (!g_have_table) return fallback;
    if (layer_id >= kNumLayers || head_id >= kNumHeads) return fallback;
    const double v = g_table[layer_id * kNumHeads + head_id];
    return (v > 0.0) ? v : fallback;
}

}  // namespace obelisk::blocks

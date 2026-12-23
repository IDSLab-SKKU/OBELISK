// Per-(layer, head) softmax exp_c calibration table — shared impl.
// See include/softmax_exp_c_table.cuh for rationale.

#include "softmax_exp_c_table.cuh"

#include <array>
#include <cstddef>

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

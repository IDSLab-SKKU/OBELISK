// Per-(layer, head) exp_c calibration table for causal_softmax — impl.
// See include/causal_softmax_exp_c_table.cuh for the rationale.

#include "causal_softmax_exp_c_table.cuh"

#include <cstddef>
#include <vector>

namespace obelisk::blocks::causal_softmax {

namespace {
// Process-global table. `g_have_table` gates whether a table is installed; when
// false the accessor always returns the caller's fallback (back-compat).
std::vector<double> g_table;       // row-major [n_layers][n_heads]
std::size_t         g_n_layers = 0;
std::size_t         g_n_heads  = 0;
bool                g_have_table = false;
}  // namespace

void set_causal_exp_c_table(const double* table,
                            std::size_t n_layers,
                            std::size_t n_heads) {
    if (table == nullptr || n_layers == 0 || n_heads == 0) {
        g_table.clear();
        g_n_layers = 0;
        g_n_heads  = 0;
        g_have_table = false;
        return;
    }
    g_n_layers = n_layers;
    g_n_heads  = n_heads;
    g_table.assign(table, table + n_layers * n_heads);
    g_have_table = true;
}

double causal_exp_c_for(std::size_t layer_id, std::size_t head_id,
                        double fallback) {
    if (!g_have_table) return fallback;
    if (layer_id >= g_n_layers || head_id >= g_n_heads) return fallback;
    const double v = g_table[layer_id * g_n_heads + head_id];
    return (v > 0.0) ? v : fallback;
}

namespace {
std::vector<CausalRx> g_rx;        // row-major [n_layers][n_heads]
std::size_t           g_rx_layers = 0;
std::size_t           g_rx_heads  = 0;
}  // namespace

void set_causal_rx_table(const int* ref, const double* off, const double* mono,
                         std::size_t n_mono, const double* kappa,
                         std::size_t n_layers, std::size_t n_heads) {
    g_rx.clear(); g_rx_layers = 0; g_rx_heads = 0;
    if (ref == nullptr || off == nullptr || mono == nullptr || kappa == nullptr ||
        n_layers == 0 || n_heads == 0 || n_mono == 0)
        return;
    g_rx.resize(n_layers * n_heads);
    for (std::size_t i = 0; i < n_layers * n_heads; ++i) {
        g_rx[i].ref = ref[i];
        g_rx[i].off = off[i];
        g_rx[i].kappa = kappa[i];
        g_rx[i].mono.assign(mono + i * n_mono, mono + (i + 1) * n_mono);
    }
    g_rx_layers = n_layers; g_rx_heads = n_heads;
}

const CausalRx* causal_rx_for(std::size_t layer_id, std::size_t head_id) {
    if (g_rx.empty() || layer_id >= g_rx_layers || head_id >= g_rx_heads) return nullptr;
    return &g_rx[layer_id * g_rx_heads + head_id];
}

}  // namespace obelisk::blocks::causal_softmax

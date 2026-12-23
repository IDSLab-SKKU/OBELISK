#pragma once

// Per-(layer, head) exp_c calibration table for the causal_softmax block
// (LLaMA-3 decoder). Sibling of BERT's softmax_exp_c_table.cuh, but SHAPE-
// PARAMETERIZED: [n_layers × n_heads] (LLaMA-3-8B: 32×32) instead of the BERT
// hardcoded 12×12. Same accessor semantics: a table entry > 0 wins, else the
// caller's global fallback.
//
// Why exp_c: the first he_inv (1/σ'') is only
// well-conditioned when the masked row-sum σ'' lands in he_inv's window
// (~[3e-5, 0.1]). exp_c range-centers each head's σ'' into that window. It is
// folded into the causal mask plaintext together with the length factor
// k(sq)=C/len(sq), so it is LEVEL-FREE (rides the mask's one existing rescale)
// and cancels EXACTLY in the softmax output (per-row uniform factor). v1 fills
// the layer-0 row only; missing rows fall back to the global value.

#include <cstddef>
#include <vector>

namespace obelisk::blocks::causal_softmax {

// Install a process-global per-(layer, head) exp_c table.
//   `table`     : pointer to n_layers*n_heads doubles, ROW-MAJOR [layer][head]
//                 (table[layer*n_heads + head]). Copied internally, so the
//                 caller's storage need not outlive the call.
//   n_layers,
//   n_heads     : table shape. Entries beyond this shape fall back.
//   nullptr     : clears any installed table (reverts to the global fallback).
void set_causal_exp_c_table(const double* table,
                            std::size_t n_layers,
                            std::size_t n_heads);

// Look up the calibrated exp_c for (layer_id, head_id). Returns the table entry
// when a table is installed AND that entry is > 0; otherwise returns `fallback`.
// Out-of-range indices also fall back. This is the ONLY way the block reads the
// table.
double causal_exp_c_for(std::size_t layer_id, std::size_t head_id,
                        double fallback);

// ─── Per-(layer, head) shifted-softmax prescription ──────────
// Installed by the LLaMA harness from OBELISK_LLAMA_RX_DIR (export_llama_rx_he.py).
// When an entry exists for (layer, head) the block
//   - subtracts score ciphertext 0 (the query's own key) from every score
//     ciphertext when ref == 1 (the BOS key was already subtracted from K),
//   - adds `off` (= -mid/half; W_q already carries 1/half) before the polynomial,
//   - evaluates `mono` (monomial in u, low to high) instead of kExpCoeffs,
//   - uses `kappa` as the whole causal-mask value (no C/len factor).
struct CausalRx {
    int                 ref = 0;
    double              off = 0.0;
    double              kappa = 0.0;
    std::vector<double> mono;
};

// Arrays are row-major [layer][head] (mono: [layer][head][n_mono]). nullptr clears.
void set_causal_rx_table(const int* ref, const double* off, const double* mono,
                         std::size_t n_mono, const double* kappa,
                         std::size_t n_layers, std::size_t n_heads);

// The entry for (layer_id, head_id), or nullptr when no table is installed.
const CausalRx* causal_rx_for(std::size_t layer_id, std::size_t head_id);

}  // namespace obelisk::blocks::causal_softmax

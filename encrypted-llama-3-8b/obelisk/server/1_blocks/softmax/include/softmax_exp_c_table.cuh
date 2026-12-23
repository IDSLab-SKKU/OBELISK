#pragma once

// Per-(layer, head) softmax exp_c calibration table — shared by both softmax
// blocks (softmax_l13 = sm1, softmax2_l13 = sm2).
//
// Why: the softmax he_inv (1/Σ) diverges when a head's row-sum Σ exceeds its
// ceiling (~0.1). A single global exp_c (sm1=0.45, sm2=256) cannot center every
// head's Σ in he_inv's ~3.5-decade window across all layers/heads, so QNLI/RTE/
// MRPC diverged at L1→L2. exp_c is softmax-scale-invariant (it cancels in
// update_inv_D and only repositions Σ for the FIRST he_inv) and is folded into
// the padding mask, so it is LEVEL-FREE (no extra BTS / rescale).
//
// The table is computed offline (reference/pytorch_refs/obelisk/
// calibrate_softmax_exp_c.py) so each head's Σmax lands at 0.7·ceiling, and
// loaded by the bert driver before each cascade step (see bert_check.cu). When
// no table is set the accessor falls back to the global sm1_exp_c()/sm2_exp_c()
// so back-compat (e.g. SST-2 single-block tests) is preserved exactly.

#include <cstddef>

namespace obelisk::blocks {

// Install a process-global per-(layer, head) exp_c table.
//   `table`: pointer to 12*12 = 144 doubles, ROW-MAJOR [layer][head]
//            (i.e. table[layer*12 + head]). The caller owns the storage; the
//            table is copied internally so the pointer need not outlive the call.
//   nullptr: clears any installed table (reverts to global fallback).
void set_softmax_exp_c_table(const double* table);

// Look up the calibrated exp_c for (layer_id, head_id). Returns the table entry
// when a table is installed AND that entry is > 0; otherwise returns `fallback`
// (the per-block global sm1_exp_c()/sm2_exp_c()). Out-of-range indices also fall
// back. This is the ONLY way the blocks read the table.
double softmax_exp_c_for(std::size_t layer_id, std::size_t head_id,
                         double fallback);

}  // namespace obelisk::blocks

#pragma once

// Accuracy gate for the 1_blocks/silu polynomial SiLU block.
//
// Loads the LLaMA-3-8B layer-0 FFN gate-projection fixture
// (results/gate.npy, [S=128, INTER=14336]), applies the 1/8 prescale test-side
// (the caller's W_gate fold — s = gate/8, zero HE cost), broadcasts each gate
// column over the packing batch, encrypts at a modest level, runs blocks::silu
// on the columns in chunks (peak-bounded; 14336 cts at once would OOM), and
// compares the decrypt against silu(gate) = gate/(1+exp(-gate)) recomputed
// elementwise in C++ (float64 reference op).
//
// The chunk loop aggregates cosine + max|err| over ALL 14336 columns for
// honest full-tensor coverage while keeping peak well under 40 GiB.
//
// Gate: all finite AND aggregate cosine >= 0.9999 AND max|err| <= 1e-2
// AND L_out == L_in - kSiluLevelCost (= 5).

namespace obelisk {

bool run_silu_check();

}  // namespace obelisk

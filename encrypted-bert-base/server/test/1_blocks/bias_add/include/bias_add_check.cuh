#pragma once

namespace obelisk {

// Encrypt Y_V (V projection no-bias output), run blocks::bias_add with b_V,
// decrypt and compare slot-wise against V.npy (= Y_V + b_V broadcast).
// Returns true on PASS (cosine / mean / max within the gate).
bool run_bias_add_check();

}  // namespace obelisk

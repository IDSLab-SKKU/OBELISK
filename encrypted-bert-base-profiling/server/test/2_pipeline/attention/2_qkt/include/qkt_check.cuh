#pragma once

namespace obelisk {

// Encrypt Q, K, mod-switch to L=13, run pipeline::qkt, decrypt and
// compare slot-wise against reference/data/bert_base/layer0/QKT_antidiag.npy.
// Returns true on PASS (per-head + aggregate cosine/mean/max within gate).
bool run_qkt_check();

}  // namespace obelisk

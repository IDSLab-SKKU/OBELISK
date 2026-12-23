#pragma once

namespace obelisk {

// A/B comparison of the production bert_ln_l16 vs the experimental
// bert_ln_l16_drain (drain-before-square design), run on BOTH the
// LN1 (ResAttn→LN1_out) and LN2 (ResFFN→LN2_out) fixtures at input L=16.
//
// For each variant × dataset reports: cosine / mean|err| / max|err| accuracy
// gate, wall-clock latency, and peak GPU memory (polled). Prints a side-by-side
// table. Returns true if the drain variant PASSES the same gate as baseline on
// every dataset.
bool run_ln_drain_ab_check();

}  // namespace obelisk

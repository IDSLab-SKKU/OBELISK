#pragma once
// Gate for blocks::bert_ln2_wide — WIDE-range LN2 on REAL high-variance L9 data.
//   run_bert_ln2_wide_highvar_check() — encrypts the layer-9 LN2 input
//     (per-token var up to ~1358), runs bert_ln2_wide, asserts output is
//     all-finite (NO NaN/inf — the "no divergence" check) and cos ≥ 0.999 vs the
//     plaintext wide reference. Optionally contrasts with the NARROW
//     bert_ln2_l2 (which NaNs on the same input) when OBELISK_LN2_NARROW_AB=1.
//     Trigger: --ln2-wide-highvar
namespace obelisk {
bool run_bert_ln2_wide_highvar_check();
}  // namespace obelisk

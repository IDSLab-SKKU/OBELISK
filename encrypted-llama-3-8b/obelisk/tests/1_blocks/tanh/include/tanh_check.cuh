#pragma once

// Accuracy gate for `1_blocks/tanh`.
//
// Deterministic t-grid on [-1, 1], encrypted, run through blocks::tanh_block,
// decrypted, and compared to:
//   PRIMARY (gated)   — the SAME polynomial evaluated in double precision
//                        (long-double Horner over the loaded coeffs).
//                        Isolates pure HE evaluation noise from the
//                        poly's tanh-fit quality.
//   INFORMATIONAL     — std::tanh(W_win * t) (not gated — the poly's
//                        tanh-fit quality is gated elsewhere, at the
//                        logit level).
//
// PASS = primary gate (max|e| <= 5e-3 AND cosine >= 0.9999) AND output-level
// assertion (L_out == L_in − cost).
//
// Loads reference/data/rte/tanh_{window,coeffs}.npy (Task 1 calibration
// artifacts). If either is missing, prints a SKIP pointing at
// calibrate_tanh_window.py --task rte and returns false.
//
// Triggered from tests/main.cu via `--tanh`.

namespace obelisk {

bool run_tanh_check();

}  // namespace obelisk

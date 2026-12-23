#pragma once

// Hand-runnable accuracy gate for pipeline::self_output_projection.
//
// Loads AttnOut.npy + W_O.npy, encrypts AttnOut, mod-switches to L=15 (the
// SelfOutput pipeline entry level), runs self_output_projection, decrypts,
// compares against Y_O.npy.
//
// Returns true on PASS, false on FAIL. Prints metrics to stdout.

namespace obelisk {

bool run_self_output_projection_check();

// 5-dataset chain validation. For each ds in {sst2, qnli, rte, mrpc, benign}:
//   load AttnOut.ctbin (sm_v output at L=2)
//   load reference/data/<ds>/W_O.npy
//   run pipeline::self_output_projection  → output at L=1
//   compare against reference/data/<ds>/Y_O.npy   (= AttnOut @ W_O, no bias)
//   on PASS save server/data/<ds>/5_self_output/Y_O.ctbin for the next stage
//   (residual add → BTS → LayerNorm).
bool run_self_output_projection_check_5ds();

}  // namespace obelisk

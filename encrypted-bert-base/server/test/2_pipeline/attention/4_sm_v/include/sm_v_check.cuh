#pragma once

namespace obelisk {

// Encrypt Probs_antidiag (true PyTorch softmax) at L=2 and V at L=13 →
// mod-switch V down to L=2 → run pipeline::sm_v → decrypt and
// compare slot-wise against reference/data/bert_base/layer0/AttnOut.npy.
// Returns true on PASS (per-head + aggregate cosine/mean/max within gate).
bool run_sm_v_check();

// 5ds chain validation: loops over {sst2, qnli, rte, mrpc, benign}, loads
// Probs_h{00..11}.ctbin (softmax output) + Y_V.ctbin (qkv output), applies
// HE bias_add(b_V) → V, modswitches V down to Probs level, runs sm_v, and
// compares against reference/data/<ds>/AttnOut.npy. On PASS, saves
// AttnOut.ctbin → obelisk/server/data/<ds>/4_sm_v/ for the next pipeline stage.
bool run_sm_v_check_5ds();

}  // namespace obelisk

#pragma once

namespace obelisk {

// End-to-end accuracy gate for pipeline::single_layer (= BERT encoder
// layer 0). Encrypts bert_embed.npy, runs the full chain
//   qkv_projection → qkt → softmax → sm_v → BTS×768
//   → self_output_projection → +residual → LN1
//   → ffn_intermediate → gelu → ffn_final → +residual → LN2
// and compares decrypt(out) against LN2_out.npy.
//
// Returns true on PASS:
//   cosine ≥ 0.9999, mean|err| ≤ 5e-2, max|err| ≤ 0.5  (Phase 1 milestone).
// On FAIL, dumps per-stage intermediate decrypts vs the matching fixture
// (Q, K, V, AttnOut, O, ResAttn, LN1_out, ...) to pinpoint the broken stage.
bool run_single_layer_check();

// Same end-to-end single_layer, run over the 5 GLUE datasets
// (sst2/qnli/rte/mrpc/benign). Each ds loads its own
// reference/data/<ds>/bert_embed.npy (input) + LN2_out.npy (reference), with
// the universal bert-base layer-0 weights from the same dir. ctx + Bts are
// built once and reused across the loop. ~12 min/ds → ~1 h total.
// Returns true only if all 5 pass the gate.
bool run_single_layer_check_5ds();

}  // namespace obelisk

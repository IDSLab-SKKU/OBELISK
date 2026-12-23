#pragma once

namespace obelisk {

// Encrypt ResFFN.npy, modswitch to L=2 (BERT LN2 spec input level), run
// blocks::bert_ln2, decrypt and compare against LN2_out.npy.
// Returns true on PASS.
bool run_bert_ln2_check();

}  // namespace obelisk

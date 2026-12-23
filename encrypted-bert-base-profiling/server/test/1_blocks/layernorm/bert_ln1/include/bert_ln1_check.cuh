#pragma once

namespace obelisk {

// Encrypt ResAttn.npy, modswitch to L=14 (BERT LN1 spec input level), run
// blocks::bert_ln1, decrypt and compare against LN1_out.npy.
// Returns true on PASS.
bool run_bert_ln1_check();

}  // namespace obelisk

#pragma once

// Round-trip check for the col-wise packing codec:
// load BERT embedding fixture → encrypt_tensor → decrypt_tensor → compare.
// PASS if decrypted tensor matches original within CKKS noise.
//
// Triggered from tests/main.cu via `--input-pipeline`.

namespace obelisk {

bool run_input_pipeline_check();

}  // namespace obelisk

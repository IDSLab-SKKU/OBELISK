#pragma once

// Client-side "encrypt once" tool.
//
// For each dataset in {sst2, qnli, rte, mrpc, benign} this:
//   1. loads/persists the client secret key (sk_path; generate on first run,
//      load on every later run — see EncryptInputsOptions::sk_path)
//   2. loads client/data/dataset/bert-base/<ds>/bert_embed.npy
//      (plaintext X [256,128,768] f64, produced by the client generators)
//   3. encrypts via encrypt_tensor (768 ct, fresh L=30)
//   4. mod-switches to the QKV pipeline's entry level
//   5. writes client/data/dataset/bert-base/<ds>/X.ctbin via ct_io::save_tensor
//
// Subsequent server-side stages load the .ctbin directly with
// ct_io::load_tensor — no re-encryption needed. To decrypt outputs (or derive
// evaluation keys in the current test harness) they load the SAME sk file.
//
// Returns true iff every dataset was written successfully (or already up-to-
// date when skip-existing is on).

#include <string>
#include <vector>

namespace obelisk {

struct EncryptInputsOptions {
    // Existing X.ctbin is overwritten if true. Default: skip when present.
    bool force = false;
    // Subset of datasets to process. Empty = all five.
    std::vector<std::string> datasets;
    // Secret-key file. First run generates + saves here; later runs load it so
    // every ctbin (old and new) stays decryptable under the same key, and
    // single-process test harnesses (client role) can load_secret_key() the same file.
    // Empty = default "client/data/keys/sk.bin".
    std::string sk_path;
};

bool run_encrypt_inputs(const EncryptInputsOptions& opts = {});

// Sanity check: encrypt a small Tensor → save → load → decrypt → compare
// against the original plain values. Catches Phantom serialization bugs
// (wrong parms_id, byte-order, NTT state, etc.) before the production tool
// writes a 56 GiB pile to disk.
bool run_ct_io_roundtrip_check();

// Stronger sanity check: tests whether ct_io save/load preserves the
// ciphertext state needed for downstream ct·ct multiplication, not just
// decryption. Encrypts two ct at L=3, computes ct·ct in memory, then
// save→load one of them and computes ct·ct again with the loaded copy.
// If decoded results disagree, ct_io is dropping some state needed for
// ct·ct (NTT form, polynomial alignment, etc.).
bool run_ct_io_ctct_roundtrip_check();

}  // namespace obelisk

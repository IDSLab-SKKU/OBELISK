#pragma once

// Phantom ciphertext serialization for OBELISK client/server data hand-off.
//
// Why this exists: Phantom-fhe does NOT expose a ciphertext save/load API
// (no equivalent of SEAL's Ciphertext::save). OBELISK persists ct on disk
// so the client encrypts inputs once into  obelisk/client/data/<ds>/  and
// the server pipeline reads them back without re-encrypting; per-stage HE
// outputs land in  obelisk/server/data/<ds>/<stage>/  to chain into the
// next stage.
//
// Format (single Tensor per file):
//   magic[8]      "OBELCT01"
//   version       uint32  (=1)
//   ct_count      uint32  (= cts.size())
//   -- per ct, ct_count times --
//     chain_index           uint64
//     size                  uint64    // = ct.size()        (typically 2)
//     coeff_modulus_size    uint64    // = L
//     poly_modulus_degree   uint64    // = N
//     scale                 double
//     noise_scale_deg       uint64
//     correction_factor     uint64    // CKKS: always 1; included for forward-compat
//     is_ntt_form           uint8
//     is_asymmetric         uint8
//     reserved              uint8[6]  // pad to 64-byte per-ct header
//   -- payload --
//     data[size*L*N]        uint64  little-endian
//
// Load allocates each ct at the saved chain_index and size from the context
// (PhantomCiphertext::resize) and writes the saved scalar fields (scale /
// ntt_form / noise_scale_deg) and payload over it. No key is involved, so a
// server-role process loads ciphertexts as well as a client does.
// correction_factor and is_asymmetric keep their defaults (CKKS-symmetric ⇒
// always {1, false} — checked against the saved header).

#include "ckks_context.cuh"
#include "codec.cuh"

#include <string>

namespace obelisk::io {

// Persist a 768-ct Tensor (or any Tensor — same code) to `path`. Creates
// parent directories. Overwrites existing file. All ct in `cts` must share
// chain_index (enforced by the file format being a single Tensor, but each
// ct is still written with its own header so heterogeneous Tensors are
// representable).
void save_tensor(const std::string& path, const Tensor& cts);

// Inverse of save_tensor. Returns a Tensor of the saved length. `ctx` must
// have the parameters that produced the saved cts (same N and modulus chain);
// any role.
Tensor load_tensor(const std::string& path, CkksContext& ctx);

// A saved Tensor file held in host memory (read once, no GPU work), so that a
// later load_tensor(file, ctx) does no disk I/O: only the host-to-device copy.
// Used by --bert-step under OBELISK_STEP_PRELOAD=1 to keep disk reads out of the
// layer timer (README.md). Same parser and result as load_tensor(path, ctx).
struct HostTensorFile {
    std::string path;    // for error messages
    std::string bytes;   // the whole file
};
HostTensorFile read_tensor_file(const std::string& path);
Tensor load_tensor(const HostTensorFile& file, CkksContext& ctx);

// Where a paired bootstrap loop (BTS#1, LN2) keeps its outputs, both off by
// default. In one memory pool, each pair's two long-lived outputs land between
// the next bootstrap's short-lived buffers, and the freed space fragments.
//   OBELISK_BTS_OUTPUT_POOL=1  each output is copied into a separate device
//       pool as soon as it is produced (the default-pool copy is freed), so the
//       default pool holds only short-lived buffers and the output pool fills
//       back to back. No host traffic; restore() has nothing to do.
//   OBELISK_BTS_HOST_STAGE=1   each output is copied to host memory and freed
//       on the GPU; restore() rebuilds them all, back to back, after the loop.
// The output pool wins if both are set. The bytes are copied exactly.
class BtsOutputStage {
public:
    static bool enabled();
    static bool device_pool();
    explicit BtsOutputStage(std::size_t n);
    // Copies v[i] to host and frees the GPU copy.
    void stage(Tensor& v, std::size_t i);
    // Rebuilds every staged entry of v on the GPU and releases the host copies.
    void restore(Tensor& v);
private:
    struct HostCt {
        std::vector<std::uint64_t> payload;
        double      scale = 0;
        std::size_t noise_deg = 0, chain_index = 0, size = 0, coeff_modulus_size = 0;
        bool        ntt = false;
    };
    std::vector<HostCt> host_;
    PhantomCiphertext   tmpl_;      // a GPU copy of the first staged entry (shape donor)
    bool                have_tmpl_ = false;
};

}  // namespace obelisk::io

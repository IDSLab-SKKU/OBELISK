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
// Load reconstructs each ct via the "template" trick: encrypt_symmetric of
// a zero plaintext → mod_switch to the saved chain_index. This produces a
// ct whose private parms_id_ matches what every downstream op expects
// (Phantom checks parms_id equality in HE ops). The template's data buffer
// + scalar fields (scale / ntt_form / noise_scale_deg) are then overwritten
// with the saved values. correction_factor and is_asymmetric carry through
// from the template (CKKS-symmetric ⇒ always {1, false} — same as save-side).

#include "ckks_context.cuh"
#include "codec.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace obelisk::io {

// Persist a 768-ct Tensor (or any Tensor — same code) to `path`. Creates
// parent directories. Overwrites existing file. All ct in `cts` must share
// chain_index (enforced by the file format being a single Tensor, but each
// ct is still written with its own header so heterogeneous Tensors are
// representable).
void save_tensor(const std::string& path, const Tensor& cts);

// Inverse of save_tensor. Returns a Tensor of the saved length. `ctx` must
// be the same CKKS context that produced the saved cts (same N, modulus
// chain, secret key for parms_id derivation).
Tensor load_tensor(const std::string& path, CkksContext& ctx);

// Host staging (memory, not files): copy every ciphertext's payload to host and
// free the GPU copy, then rebuild one or all later. The bytes are copied exactly,
// so a staged-and-rebuilt Tensor equals the original. Used by the LLaMA decoder
// to keep long-lived tensors off the 96 GB card (OBELISK_DECODER_R1_HOST,
// _R2_HOST, _BTS_HOST_STAGE; all default off).
struct HostTensor {
    std::vector<std::vector<std::uint64_t>> payload;
    std::vector<double>      scale;
    std::vector<std::size_t> noise_deg, chain_index, size, coeff_modulus_size;
    std::vector<char>        ntt;
    PhantomCiphertext        tmpl;      // one GPU ciphertext of entry 0's shape
    bool empty() const { return payload.empty(); }
};
// Copies T to host and clears T (T.size() becomes 0).
HostTensor tensor_to_host(Tensor& T);
// Rebuilds entry i on the GPU and releases its host payload.
PhantomCiphertext ct_from_host(HostTensor& H, std::size_t i, CkksContext& ctx);
// Rebuilds every entry and releases the host copy.
Tensor tensor_from_host(HostTensor& H, CkksContext& ctx);

}  // namespace obelisk::io

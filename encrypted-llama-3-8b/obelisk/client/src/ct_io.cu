#include "ct_io.cuh"

#include "phantom.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk::io {

namespace {

constexpr char     kMagic[8]   = {'O','B','E','L','C','T','0','1'};
constexpr std::uint32_t kVersion   = 1;
constexpr std::size_t   kCtHeader  = 64;  // bytes, padded — see header layout

struct CtHeader {
    std::uint64_t chain_index;
    std::uint64_t size;
    std::uint64_t coeff_modulus_size;
    std::uint64_t poly_modulus_degree;
    double        scale;
    std::uint64_t noise_scale_deg;
    std::uint64_t correction_factor;
    std::uint8_t  is_ntt_form;
    std::uint8_t  is_asymmetric;
    std::uint8_t  reserved[6];
};
static_assert(sizeof(CtHeader) == kCtHeader,
              "CtHeader must be exactly 64 bytes (alignment/packing mismatch)");

void write_bytes(std::ostream& os, const void* p, std::size_t n) {
    os.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    if (!os) throw std::runtime_error("ct_io: write failed");
}
void read_bytes(std::istream& is, void* p, std::size_t n) {
    is.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
    if (!is) throw std::runtime_error("ct_io: read failed (truncated file?)");
}

// Build a zero-template ct at the target chain_index. Used by load_tensor
// to obtain a valid parms_id_ (private, no public setter) before the saved
// scalar fields + data buffer overwrite the template.
PhantomCiphertext make_template_ct(CkksContext& ctx, std::size_t chain_index) {
    const std::size_t slot_count = ctx.params().sparse_slots;
    std::vector<double> zeros(slot_count, 0.0);

    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), zeros, ctx.params().scale, pt);

    PhantomCiphertext ct;
    ctx.secret_key().encrypt_symmetric(ctx.context(), pt, ct);

    if (ct.chain_index() != chain_index) {
        mod_switch_to_inplace(ctx.context(), ct, chain_index);
    }
    return ct;
}

}  // namespace

void save_tensor(const std::string& path, const Tensor& cts) {
    if (cts.empty()) {
        throw std::runtime_error("save_tensor: empty Tensor");
    }
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("save_tensor: cannot open " + path);

    // File header
    write_bytes(f, kMagic, sizeof(kMagic));
    const std::uint32_t version = kVersion;
    const std::uint32_t count   = static_cast<std::uint32_t>(cts.size());
    write_bytes(f, &version, sizeof(version));
    write_bytes(f, &count,   sizeof(count));

    // Per-ct: header + data. Use a reusable host scratch buffer.
    std::vector<std::uint64_t> host_buf;
    for (std::size_t i = 0; i < cts.size(); ++i) {
        const auto& ct = cts[i];

        CtHeader h{};
        h.chain_index         = ct.chain_index();
        h.size                = ct.size();
        h.coeff_modulus_size  = ct.coeff_modulus_size();
        h.poly_modulus_degree = ct.poly_modulus_degree();
        h.scale               = ct.scale();
        h.noise_scale_deg     = ct.GetNoiseScaleDeg();
        h.correction_factor   = ct.correction_factor();
        h.is_ntt_form         = ct.is_ntt_form() ? 1 : 0;
        h.is_asymmetric       = ct.is_asymmetric() ? 1 : 0;
        write_bytes(f, &h, sizeof(h));

        const std::size_t n_u64 = h.size * h.coeff_modulus_size * h.poly_modulus_degree;
        host_buf.resize(n_u64);
        // CRITICAL: sync — phantom's CKKS ops launch async kernels on a
        // non-blocking custom stream (cudaStreamCreateWithFlags(...,
        // cudaStreamNonBlocking)). cudaMemcpy on the legacy default stream
        // does NOT wait for those. Without this sync we silently read a
        // partially-written buffer, e.g. after multiply_int_scalar_inplace.
        cudaDeviceSynchronize();
        const cudaError_t err = cudaMemcpy(host_buf.data(), ct.data(),
                                           n_u64 * sizeof(std::uint64_t),
                                           cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("save_tensor: cudaMemcpy D2H failed at ct ")
                                     + std::to_string(i) + ": "
                                     + cudaGetErrorString(err));
        }
        write_bytes(f, host_buf.data(), n_u64 * sizeof(std::uint64_t));
    }
}

Tensor load_tensor(const std::string& path, CkksContext& ctx) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("load_tensor: cannot open " + path);

    char magic[8];
    read_bytes(f, magic, sizeof(magic));
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error("load_tensor: bad magic in " + path);
    }
    std::uint32_t version = 0, count = 0;
    read_bytes(f, &version, sizeof(version));
    read_bytes(f, &count,   sizeof(count));
    if (version != kVersion) {
        std::ostringstream os;
        os << "load_tensor: unsupported version " << version
           << " (expected " << kVersion << ") in " << path;
        throw std::runtime_error(os.str());
    }
    if (count == 0) throw std::runtime_error("load_tensor: ct_count=0 in " + path);

    Tensor cts;
    cts.reserve(count);

    // Pre-build one template ct at the first ct's chain_index. All ct in the
    // file are expected to share the same chain_index (we only ever save
    // homogeneous Tensors). If a later ct has a different chain_index, we'll
    // rebuild lazily.
    std::size_t   template_chain = SIZE_MAX;
    PhantomCiphertext template_ct;

    std::vector<std::uint64_t> host_buf;

    for (std::uint32_t i = 0; i < count; ++i) {
        CtHeader h;
        read_bytes(f, &h, sizeof(h));

        if (template_chain != h.chain_index) {
            template_ct    = make_template_ct(ctx, h.chain_index);
            template_chain = h.chain_index;
        }

        PhantomCiphertext ct = template_ct;  // copy — donates parms_id_ + GPU buf

        // Reshape buffer if needed (handles size != template's size of 2).
        if (ct.size() != h.size
            || ct.coeff_modulus_size() != h.coeff_modulus_size
            || ct.poly_modulus_degree() != h.poly_modulus_degree) {
            ct.resize(ctx.context(), h.chain_index, h.size,
                      phantom::util::global_variables::default_stream->get_stream());
        }

        // Sanity: after resize the dims must match the saved ct.
        if (ct.coeff_modulus_size() != h.coeff_modulus_size
            || ct.poly_modulus_degree() != h.poly_modulus_degree) {
            std::ostringstream os;
            os << "load_tensor: ct[" << i << "] dim mismatch after resize — "
               << "got [" << ct.size() << ", " << ct.coeff_modulus_size()
               << ", " << ct.poly_modulus_degree() << "], saved ["
               << h.size << ", " << h.coeff_modulus_size << ", "
               << h.poly_modulus_degree << "] in " << path;
            throw std::runtime_error(os.str());
        }

        // Overwrite scalar fields via public setters (parms_id_ stays correct
        // from the template).
        ct.set_scale(h.scale);
        ct.SetNoiseScaleDeg(h.noise_scale_deg);
        ct.set_ntt_form(h.is_ntt_form != 0);
        // correction_factor / is_asymmetric: no public setter. Template's
        // defaults (1, false) match what every CKKS-symmetric encrypt path
        // produces, so an assert is enough here.
        if (h.correction_factor != 1) {
            throw std::runtime_error("load_tensor: correction_factor != 1 — "
                                     "only CKKS (factor=1) supported");
        }
        if (h.is_asymmetric != 0) {
            throw std::runtime_error("load_tensor: is_asymmetric=true — "
                                     "OBELISK only saves symmetric ct");
        }

        // Read payload → cudaMemcpy H2D.
        // CRITICAL: sync to ensure any in-flight kernels on phantom's
        // non-blocking custom stream (from make_template_ct's encrypt /
        // modswitch) complete BEFORE we overwrite the polynomial buffer.
        // Otherwise those kernels race with the H2D copy and partially
        // overwrite the saved bytes (typically clobbers ~half the buffer
        // depending on launch/completion timing).
        cudaDeviceSynchronize();

        const std::size_t n_u64 = h.size * h.coeff_modulus_size * h.poly_modulus_degree;
        host_buf.resize(n_u64);
        read_bytes(f, host_buf.data(), n_u64 * sizeof(std::uint64_t));
        const cudaError_t err = cudaMemcpy(ct.data(), host_buf.data(),
                                           n_u64 * sizeof(std::uint64_t),
                                           cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("load_tensor: cudaMemcpy H2D failed at ct ")
                                     + std::to_string(i) + ": "
                                     + cudaGetErrorString(err));
        }

        cts.push_back(std::move(ct));
    }
    return cts;
}

HostTensor tensor_to_host(Tensor& T) {
    HostTensor H;
    if (T.empty()) return H;
    H.tmpl = T[0];
    const std::size_t n = T.size();
    H.payload.resize(n); H.scale.resize(n); H.noise_deg.resize(n); H.chain_index.resize(n);
    H.size.resize(n); H.coeff_modulus_size.resize(n); H.ntt.resize(n);
    cudaDeviceSynchronize();   // phantom kernels run on a non-blocking stream (see save_tensor)
    for (std::size_t i = 0; i < n; ++i) {
        const auto& ct = T[i];
        if (ct.correction_factor() != 1 || ct.is_asymmetric())
            throw std::runtime_error("tensor_to_host: only symmetric CKKS ciphertexts");
        H.scale[i] = ct.scale(); H.noise_deg[i] = ct.GetNoiseScaleDeg();
        H.chain_index[i] = ct.chain_index(); H.size[i] = ct.size();
        H.coeff_modulus_size[i] = ct.coeff_modulus_size(); H.ntt[i] = ct.is_ntt_form() ? 1 : 0;
        const std::size_t n_u64 = ct.size() * ct.coeff_modulus_size() * ct.poly_modulus_degree();
        H.payload[i].resize(n_u64);
        const cudaError_t err = cudaMemcpy(H.payload[i].data(), ct.data(),
                                           n_u64 * sizeof(std::uint64_t), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("tensor_to_host: D2H failed: ") + cudaGetErrorString(err));
    }
    T.clear(); T.shrink_to_fit();
    return H;
}

PhantomCiphertext ct_from_host(HostTensor& H, std::size_t i, CkksContext& ctx) {
    if (i >= H.payload.size() || H.payload[i].empty())
        throw std::runtime_error("ct_from_host: entry " + std::to_string(i) + " missing");
    PhantomCiphertext ct = (H.tmpl.chain_index() == H.chain_index[i] && H.tmpl.size() == H.size[i])
                               ? H.tmpl : make_template_ct(ctx, H.chain_index[i]);
    if (ct.size() != H.size[i] || ct.coeff_modulus_size() != H.coeff_modulus_size[i])
        ct.resize(ctx.context(), H.chain_index[i], H.size[i],
                  phantom::util::global_variables::default_stream->get_stream());
    if (ct.coeff_modulus_size() != H.coeff_modulus_size[i])
        throw std::runtime_error("ct_from_host: dim mismatch at entry " + std::to_string(i));
    cudaDeviceSynchronize();   // the template copy must land before the payload (see load_tensor)
    const cudaError_t err = cudaMemcpy(ct.data(), H.payload[i].data(),
                                       H.payload[i].size() * sizeof(std::uint64_t),
                                       cudaMemcpyHostToDevice);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("ct_from_host: H2D failed: ") + cudaGetErrorString(err));
    // A pageable H2D cudaMemcpy may return before its DMA lands, and phantom's kernels
    // and copies run on a non-blocking stream that is not ordered after it (the next
    // use, pack_pair's `ib = b`, is such a copy). Wait for the payload here.
    cudaDeviceSynchronize();
    ct.set_scale(H.scale[i]);
    ct.SetNoiseScaleDeg(H.noise_deg[i]);
    ct.set_ntt_form(H.ntt[i] != 0);
    std::vector<std::uint64_t>().swap(H.payload[i]);
    return ct;
}

Tensor tensor_from_host(HostTensor& H, CkksContext& ctx) {
    Tensor T(H.payload.size());
    for (std::size_t i = 0; i < T.size(); ++i) T[i] = ct_from_host(H, i, ctx);
    H = HostTensor{};
    return T;
}

}  // namespace obelisk::io

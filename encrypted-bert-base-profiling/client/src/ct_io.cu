#include "ct_io.cuh"

#include "phantom.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <streambuf>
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

// An uninitialized ciphertext buffer of `size` polynomials at `chain_index`.
// phantom never sets a ciphertext's parms_id (every ciphertext carries
// parms_id_zero, so the parms_id checks in HE ops compare equal), and resize()
// sets the chain index and dimensions from the context; the saved scalar
// fields and payload are written over it. No key is involved.
PhantomCiphertext make_empty_ct(CkksContext& ctx, std::size_t chain_index, std::size_t size) {
    PhantomCiphertext ct;
    ct.resize(ctx.context(), chain_index, size,
              phantom::util::global_variables::default_stream->get_stream());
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

namespace {
// The parser behind both load_tensor overloads; `path` only labels errors.
Tensor load_tensor_from(std::istream& f, const std::string& path, CkksContext& ctx) {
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

    std::vector<std::uint64_t> host_buf;

    for (std::uint32_t i = 0; i < count; ++i) {
        CtHeader h;
        read_bytes(f, &h, sizeof(h));

        PhantomCiphertext ct = make_empty_ct(ctx, h.chain_index, h.size);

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

        // Overwrite scalar fields via public setters.
        ct.set_scale(h.scale);
        ct.SetNoiseScaleDeg(h.noise_scale_deg);
        ct.set_ntt_form(h.is_ntt_form != 0);
        // correction_factor / is_asymmetric: no public setter. The defaults
        // (1, false) match what every CKKS-symmetric encrypt path produces,
        // so an assert is enough here.
        if (h.correction_factor != 1) {
            throw std::runtime_error("load_tensor: correction_factor != 1 — "
                                     "only CKKS (factor=1) supported");
        }
        if (h.is_asymmetric != 0) {
            throw std::runtime_error("load_tensor: is_asymmetric=true — "
                                     "OBELISK only saves symmetric ct");
        }

        // Read payload → cudaMemcpy H2D.
        // CRITICAL: sync so the stream-ordered allocation of the buffer (on
        // phantom's non-blocking custom stream) has completed BEFORE the
        // legacy-stream copy writes into it.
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

// Read-only view of a byte buffer as a stream (no copy of the buffer).
struct ByteViewBuf : std::streambuf {
    ByteViewBuf(const char* b, std::size_t n) {
        char* p = const_cast<char*>(b);
        setg(p, p, p + n);
    }
};
}  // namespace

Tensor load_tensor(const std::string& path, CkksContext& ctx) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("load_tensor: cannot open " + path);
    return load_tensor_from(f, path, ctx);
}

HostTensorFile read_tensor_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("read_tensor_file: cannot open " + path);
    HostTensorFile out;
    out.path = path;
    const std::streamoff n = f.tellg();
    if (n <= 0) throw std::runtime_error("read_tensor_file: empty " + path);
    out.bytes.resize(static_cast<std::size_t>(n));
    f.seekg(0);
    read_bytes(f, out.bytes.data(), out.bytes.size());
    return out;
}

Tensor load_tensor(const HostTensorFile& file, CkksContext& ctx) {
    ByteViewBuf buf(file.bytes.data(), file.bytes.size());
    std::istream is(&buf);
    return load_tensor_from(is, file.path, ctx);
}

namespace {
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::string(v) != "0";
}

// The bootstrap output pool (OBELISK_BTS_OUTPUT_POOL=1): one per process,
// release threshold 0 so freed outputs return to the device at the next
// synchronization, registered for the combined live high-water.
cudaMemPool_t bts_output_pool() {
    static cudaMemPool_t pool = [] {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaMemPoolProps props = {};
        props.allocType     = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id   = dev;
        cudaMemPool_t p = nullptr;
        if (cudaMemPoolCreate(&p, &props) != cudaSuccess)
            throw std::runtime_error("OBELISK_BTS_OUTPUT_POOL: cudaMemPoolCreate failed");
        std::uint64_t threshold = 0;
        cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &threshold);
        phantom::util::tracked_extra_pool() = p;
        return p;
    }();
    return pool;
}
}  // namespace

bool BtsOutputStage::device_pool() {
    static const bool on = env_on("OBELISK_BTS_OUTPUT_POOL");
    return on;
}

bool BtsOutputStage::enabled() {
    static const bool on = device_pool() || env_on("OBELISK_BTS_HOST_STAGE");
    return on;
}

BtsOutputStage::BtsOutputStage(std::size_t n) : host_(n) {}

void BtsOutputStage::stage(Tensor& v, std::size_t i) {
    if (device_pool()) {
        cudaMemPool_t& route = phantom::util::alloc_pool_override();
        const cudaMemPool_t prev = route;
        route = bts_output_pool();
        PhantomCiphertext moved = v.at(i);   // the copy is allocated in the output pool
        route = prev;
        v.at(i) = std::move(moved);          // frees the default-pool copy
        return;
    }
    PhantomCiphertext& ct = v.at(i);
    if (ct.correction_factor() != 1 || ct.is_asymmetric())
        throw std::runtime_error("BtsOutputStage: only symmetric CKKS ciphertexts");
    if (!have_tmpl_) { tmpl_ = ct; have_tmpl_ = true; }
    if (ct.chain_index() != tmpl_.chain_index() || ct.size() != tmpl_.size())
        throw std::runtime_error("BtsOutputStage: entries must share one shape");
    HostCt& h = host_.at(i);
    h.scale = ct.scale(); h.noise_deg = ct.GetNoiseScaleDeg();
    h.chain_index = ct.chain_index(); h.size = ct.size();
    h.coeff_modulus_size = ct.coeff_modulus_size(); h.ntt = ct.is_ntt_form();
    const std::size_t n_u64 = ct.size() * ct.coeff_modulus_size() * ct.poly_modulus_degree();
    h.payload.resize(n_u64);
    cudaDeviceSynchronize();   // phantom kernels run on a non-blocking stream (see save_tensor)
    const cudaError_t err = cudaMemcpy(h.payload.data(), ct.data(),
                                       n_u64 * sizeof(std::uint64_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("BtsOutputStage: D2H failed: ") + cudaGetErrorString(err));
    ct = PhantomCiphertext();
}

void BtsOutputStage::restore(Tensor& v) {
    if (device_pool()) return;   // the outputs never left the GPU
    for (std::size_t i = 0; i < host_.size(); ++i) {
        HostCt& h = host_[i];
        if (h.payload.empty()) continue;
        PhantomCiphertext ct = tmpl_;   // donates parms_id and a GPU buffer of the right size
        // The template copy must land before the payload, and a pageable H2D
        // cudaMemcpy may return before its DMA lands while phantom's next kernel
        // runs on a non-blocking stream: synchronize on both sides.
        cudaDeviceSynchronize();
        const cudaError_t err = cudaMemcpy(ct.data(), h.payload.data(),
                                           h.payload.size() * sizeof(std::uint64_t),
                                           cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("BtsOutputStage: H2D failed: ") + cudaGetErrorString(err));
        cudaDeviceSynchronize();
        ct.set_scale(h.scale);
        ct.SetNoiseScaleDeg(h.noise_deg);
        ct.set_ntt_form(h.ntt);
        v.at(i) = std::move(ct);
        std::vector<std::uint64_t>().swap(h.payload);
    }
    tmpl_ = PhantomCiphertext();
    have_tmpl_ = false;
}

}  // namespace obelisk::io

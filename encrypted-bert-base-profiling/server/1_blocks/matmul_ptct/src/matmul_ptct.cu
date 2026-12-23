// matmul_ptct — fused-slice CUDA kernel for Y = X · W (Pt × Ct matmul).
//
// Design notes:
//   - W is pre-reduced to RNS form on the host (broadcast-scalar shortcut:
//     a constant plaintext's NTT-form buffer is just `round(w·Δ) mod q_p`
//     broadcast over the slot axis, so the iFFT and NTT inside CKKS encode
//     are analytically identity and skipped).
//   - One CUDA kernel covers the full (h_in × h_out) matmul. Each thread owns
//     one (prime, coefficient) location, streams every input ct's slice through
//     registers, and scatters into PANEL_OUT output accumulators per launch.
//   - No intermediate PhantomPlaintext / partial PhantomCiphertext objects;
//     no phantom `multiply_plain` / `add_inplace` round-trips through HBM.
//
// Math equivalence to a textbook (encode + multiply_plain + add) recipe:
//   For broadcast plaintext [c, c, ..., c] at scale Δ, encode produces an
//   NTT-form RNS buffer of `round(c·Δ) mod q_p` broadcast over all N coefficients.
//   phantom's NTT-domain `multiply_plain` is then a per-coefficient scalar
//   multiply by that same value. Output scale = X.scale × Δ. A single
//   `rescale_to_next_inplace` settles the scale back to ~X.scale.
//   ⇒ This kernel is bit-equivalent to the textbook recipe (down to the
//      RNS integer state of every output ct), at a fraction of the launches
//      and HBM traffic.

#include "matmul_ptct.cuh"

#include "uintmodmath.cuh"      // multiply_and_barrett_reduce_uint64
#include "gputype.h"            // DModulus
#include "phantom.h"            // encode / multiply_plain / add_inplace (VANILLA path)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk::blocks {

namespace {

// Compile-time panel for output ciphertexts. Each thread allocates 2 ×
// PANEL_OUT uint64 accumulators in registers; 16 gives 32 uint64s = 64 regs,
// well within H200's per-thread budget (255 max). 768 % 16 == 0 so the panel
// tiles evenly over BERT-hidden = 768.
constexpr int PANEL_OUT = 16;

// Coefficients per thread block. 128 threads × 8-byte loads gives 1 KB of
// HBM transactions per block per input ct, well-coalesced.
constexpr int BLOCK_N = 128;

// One CUDA block handles one (prime p, coef-tile, output-panel) coordinate.
// Inside: stream all H_in inputs through registers, accumulate into the
// PANEL_OUT outputs of this panel, then write back.
__global__ void matmul_ptct_kernel(
        const uint64_t* const* __restrict__ ct_X_ptrs,   // [H_in], each → uint64_t[2*L*N]
        uint64_t*       const* __restrict__ ct_Y_ptrs,   // [H_out], each → uint64_t[2*L*N]
        const uint64_t* __restrict__         W_rns,      // [H_in * H_out * L]
        const DModulus*  __restrict__        moduli,     // [L]
        int H_in, int H_out, int L, int N,
        int panel_start) {                               // offset into the panel axis
    const int p          = blockIdx.x;
    const int coef       = blockIdx.y * BLOCK_N + threadIdx.x;
    const int panel      = blockIdx.z + panel_start;     // global panel index
    if (coef >= N) return;

    const uint64_t q             = moduli[p].value();
    const uint64_t* barrett_mu   = moduli[p].const_ratio();

    const int h_out_start  = panel * PANEL_OUT;
    const int panel_size   = (h_out_start + PANEL_OUT <= H_out)
                             ? PANEL_OUT
                             : (H_out - h_out_start);

    const int slice_offset = static_cast<int>(p) * N + coef;
    const int poly_stride  = L * N;

    // Accumulators in registers — one (c_0, c_1) pair per output in panel.
    uint64_t acc_c0[PANEL_OUT] = {};
    uint64_t acc_c1[PANEL_OUT] = {};

    for (int h_in = 0; h_in < H_in; ++h_in) {
        const uint64_t* x_ptr = ct_X_ptrs[h_in];
        const uint64_t x0     = x_ptr[slice_offset];                  // c_0
        const uint64_t x1     = x_ptr[poly_stride + slice_offset];    // c_1

        const uint64_t* w_row = W_rns + (h_in * H_out + h_out_start) * L;
        #pragma unroll
        for (int k = 0; k < PANEL_OUT; ++k) {
            if (k >= panel_size) break;
            const uint64_t w = w_row[k * L + p];

            // r0 = (x0 * w) mod q;  r1 = (x1 * w) mod q
            const uint64_t r0 = phantom::arith::multiply_and_barrett_reduce_uint64(
                                    x0, w, q, barrett_mu);
            const uint64_t r1 = phantom::arith::multiply_and_barrett_reduce_uint64(
                                    x1, w, q, barrett_mu);

            uint64_t s0 = acc_c0[k] + r0;
            uint64_t s1 = acc_c1[k] + r1;
            if (s0 >= q) s0 -= q;
            if (s1 >= q) s1 -= q;
            acc_c0[k] = s0;
            acc_c1[k] = s1;
        }
    }

    // Write back the PANEL_OUT slices for this (prime, coef) coordinate.
    #pragma unroll
    for (int k = 0; k < PANEL_OUT; ++k) {
        if (k >= panel_size) break;
        uint64_t* y_ptr = ct_Y_ptrs[h_out_start + k];
        y_ptr[slice_offset]                = acc_c0[k];
        y_ptr[poly_stride + slice_offset]  = acc_c1[k];
    }
}

// Pre-reduce W on the host: W_rns[h_in, h_out, p] = round(W * scale) mod q_p,
// with the standard two's-complement-style negative handling so the kernel can
// treat every multiplicand as a positive value in [0, q_p).
std::vector<uint64_t> build_W_rns_host(const std::vector<double>& W,
                                       std::size_t H_in,
                                       std::size_t H_out,
                                       double scale,
                                       const std::vector<uint64_t>& q_host) {
    const std::size_t L = q_host.size();
    std::vector<uint64_t> out(H_in * H_out * L);

    for (std::size_t h_in = 0; h_in < H_in; ++h_in) {
        for (std::size_t h_out = 0; h_out < H_out; ++h_out) {
            const double scaled = W[h_in * H_out + h_out] * scale;
            const long long r   = static_cast<long long>(std::llround(scaled));
            const bool neg      = (r < 0);
            const std::uint64_t r_abs = neg
                ? static_cast<std::uint64_t>(-r)
                : static_cast<std::uint64_t>(r);

            for (std::size_t p = 0; p < L; ++p) {
                const std::uint64_t q  = q_host[p];
                std::uint64_t v        = r_abs % q;
                if (neg && v != 0) v = q - v;
                out[(h_in * H_out + h_out) * L + p] = v;
            }
        }
    }
    return out;
}

void cuda_check(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("matmul_ptct CUDA error: ")
                                 + msg + ": " + cudaGetErrorString(e));
    }
}

// GPU equivalent of build_W_rns_host: one thread per (h_in, h_out) reduces the
// resident plain weight to its per-prime RNS residues. Bit-identical to the
// host path (same round → magnitude → mod q_p → negative wrap), but reads the
// VRAM-resident weight directly so there is no host build and no W_rns H2D.
// Layout matches the matmul kernel's reads: W_rns[(h_in·H_out + h_out)·L + p].
__global__ void build_W_rns_kernel(const double*   __restrict__ W,      // [H_in·H_out]
                                   std::uint64_t*  __restrict__ W_rns,  // [H_in·H_out·L]
                                   const DModulus* __restrict__ moduli, // [L]
                                   int H_in, int H_out, int L, double scale) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(H_in) * H_out;
    if (idx >= total) return;

    const double      scaled = W[idx] * scale;
    const long long   r      = llround(scaled);
    const bool        neg    = (r < 0);
    const std::uint64_t r_abs = neg ? static_cast<std::uint64_t>(-r)
                                    : static_cast<std::uint64_t>(r);
    std::uint64_t* row = W_rns + idx * L;
    for (int p = 0; p < L; ++p) {
        const std::uint64_t q = moduli[p].value();
        std::uint64_t v = r_abs % q;
        if (neg && v != 0) v = q - v;
        row[p] = v;
    }
}

// Steps 3-7 shared by both matmul_ptct overloads: given d_W_rns already on the
// device, allocate the output, run the fused matmul kernel, free scratch
// (including d_W_rns), and settle the scale. Bit-identical to the original
// inlined host path — just factored so the dev overload can reuse it.
Tensor launch_matmul(CkksContext& ctx, const Tensor& input,
                     std::uint64_t* d_W_rns,
                     std::size_t H_in, std::size_t hidden_out,
                     std::size_t L, std::size_t N,
                     double X_scale, double W_scale, std::size_t n_streams) {
    Tensor Y(hidden_out);
    for (auto& y : Y) y = input[0];   // deep copy of buffer + metadata

    auto stream = phantom::util::global_variables::default_stream->get_stream();

    std::vector<const uint64_t*> ct_X_ptrs_host(H_in);
    for (std::size_t i = 0; i < H_in; ++i) ct_X_ptrs_host[i] = input[i].data();
    std::vector<uint64_t*> ct_Y_ptrs_host(hidden_out);
    for (std::size_t i = 0; i < hidden_out; ++i) ct_Y_ptrs_host[i] = Y[i].data();

    const uint64_t** d_ct_X_ptrs = nullptr;
    uint64_t**       d_ct_Y_ptrs = nullptr;
    cuda_check(cudaMallocAsync(&d_ct_X_ptrs, H_in * sizeof(const uint64_t*), stream),
               "alloc ct_X_ptrs");
    cuda_check(cudaMallocAsync(&d_ct_Y_ptrs, hidden_out * sizeof(uint64_t*), stream),
               "alloc ct_Y_ptrs");
    cuda_check(cudaMemcpyAsync(d_ct_X_ptrs, ct_X_ptrs_host.data(),
                               H_in * sizeof(const uint64_t*),
                               cudaMemcpyHostToDevice, stream), "memcpy ct_X_ptrs");
    cuda_check(cudaMemcpyAsync(d_ct_Y_ptrs, ct_Y_ptrs_host.data(),
                               hidden_out * sizeof(uint64_t*),
                               cudaMemcpyHostToDevice, stream), "memcpy ct_Y_ptrs");

    const DModulus* d_moduli = ctx.context().gpu_rns_tables().modulus();
    const int n_panels   = (static_cast<int>(hidden_out) + PANEL_OUT - 1) / PANEL_OUT;
    const int coef_tiles = (static_cast<int>(N) + BLOCK_N - 1) / BLOCK_N;
    const dim3 block(BLOCK_N);

    std::vector<phantom::util::cuda_stream_wrapper> kernel_streams;
    if (n_streams > 1) {
        kernel_streams.resize(n_streams);
        cudaEvent_t upload_done;
        cudaEventCreateWithFlags(&upload_done, cudaEventDisableTiming);
        cudaEventRecord(upload_done, stream);
        for (auto& ks : kernel_streams) {
            cudaStreamWaitEvent(ks.get_stream(), upload_done, 0);
        }
        cudaEventDestroy(upload_done);
    }

    const int panels_per_stream = (n_panels + static_cast<int>(n_streams) - 1) /
                                  static_cast<int>(n_streams);
    for (std::size_t s = 0; s < n_streams; ++s) {
        const int start = static_cast<int>(s) * panels_per_stream;
        const int end   = std::min(start + panels_per_stream, n_panels);
        if (end <= start) break;
        const dim3 grid(static_cast<unsigned>(L),
                        static_cast<unsigned>(coef_tiles),
                        static_cast<unsigned>(end - start));
        const cudaStream_t s_stream = (n_streams > 1)
            ? kernel_streams[s].get_stream() : stream;
        matmul_ptct_kernel<<<grid, block, 0, s_stream>>>(
            d_ct_X_ptrs, d_ct_Y_ptrs, d_W_rns, d_moduli,
            static_cast<int>(H_in), static_cast<int>(hidden_out),
            static_cast<int>(L), static_cast<int>(N), start);
        cuda_check(cudaGetLastError(), "kernel launch");
    }

    if (n_streams > 1) {
        for (auto& ks : kernel_streams) {
            cudaEvent_t done;
            cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
            cudaEventRecord(done, ks.get_stream());
            cudaStreamWaitEvent(stream, done, 0);
            cudaEventDestroy(done);
        }
    }

    cuda_check(cudaFreeAsync(d_ct_X_ptrs, stream), "free ct_X_ptrs");
    cuda_check(cudaFreeAsync(d_ct_Y_ptrs, stream), "free ct_Y_ptrs");
    cuda_check(cudaFreeAsync(d_W_rns, stream),     "free W_rns");

    for (auto& y : Y) {
        y.set_scale(X_scale * W_scale);
        rescale_to_next_inplace(ctx.context(), y);
    }
    return Y;
}

// ─── VANILLA textbook Pt×Ct matmul (env-gated ablation baseline) ────────────
//
// Faithful "textbook" recipe with NONE of the OBELISK optimizations:
//   - no broadcast-scalar shortcut: each scalar weight W[h_in,h_out] is turned
//     into a real CKKS plaintext via phantom's full `encode` (iFFT + RNS
//     decompose + NTT), materializing the N·L plaintext buffer in HBM;
//   - no register-fused slice streaming: every partial product is a separate
//     `multiply_plain` producing a fresh ciphertext, accumulated with
//     `add_inplace` — i.e. the weight-plaintext set and partial cts round-trip
//     through HBM exactly as a naive implementation would.
//
// This is what `matmul_ptct` would cost without the slice-fusion + broadcast
// encoding. It is mathematically equivalent (same encode → multiply → add), so
// it must match the plaintext reference to the same accuracy as FULL.
//
// Memory note: caching all H_in·H_out weight plaintexts is infeasible at BERT
// FC1 shape (768·3072 plaintexts × ~N·L·8 B ≈ tens of TiB), so the weight
// plaintext is encoded ON-THE-FLY per (h_in, h_out) and freed immediately —
// the most memory-frugal faithful textbook form. Peak is still far above FULL
// because each multiply_plain allocates a fresh partial ciphertext.
Tensor matmul_ptct_vanilla(CkksContext& ctx,
                           const Tensor& input,
                           const std::vector<double>& W,
                           std::size_t hidden_out) {
    const std::size_t H_in = input.size();
    const auto& pctx       = ctx.context();
    const std::size_t chain_index = input[0].chain_index();
    const double      X_scale     = input[0].scale();
    const double      W_scale     = ctx.params().scale;
    const std::size_t slot_count  = ctx.encoder().slot_count();

    Tensor Y(hidden_out);
    for (std::size_t h_out = 0; h_out < hidden_out; ++h_out) {
        PhantomCiphertext acc;
        bool acc_init = false;
        for (std::size_t h_in = 0; h_in < H_in; ++h_in) {
            const double w = W[h_in * hidden_out + h_out];

            // Full CKKS encode of the broadcast scalar (iFFT + decompose + NTT),
            // materializing the N·L plaintext buffer. No broadcast shortcut.
            std::vector<double> vals(slot_count, w);
            PhantomPlaintext pt;
            ctx.encoder().encode(pctx, vals, W_scale, pt, chain_index);

            // Fresh partial ciphertext per term (HBM round-trip).
            PhantomCiphertext partial = multiply_plain(pctx, input[h_in], pt);
            if (!acc_init) {
                acc = std::move(partial);
                acc_init = true;
            } else {
                add_inplace(pctx, acc, partial);
            }
        }
        acc.set_scale(X_scale * W_scale);
        rescale_to_next_inplace(pctx, acc);
        Y[h_out] = std::move(acc);
    }
    return Y;
}

bool vanilla_enabled() {
    const char* e = std::getenv("OBELISK_MATMUL_VANILLA");
    return e && std::string(e) != "0" && std::string(e) != "";
}

}  // namespace

Tensor matmul_ptct(CkksContext& ctx,
                   const Tensor& input,
                   const std::vector<double>& W,
                   std::size_t hidden_out,
                   std::size_t n_streams) {
    const std::size_t H_in = input.size();
    if (H_in == 0) throw std::runtime_error("matmul_ptct: empty input");
    if (n_streams == 0) {
        throw std::runtime_error("matmul_ptct: n_streams must be > 0");
    }
    if (W.size() != H_in * hidden_out) {
        throw std::runtime_error(
            "matmul_ptct: W.size()=" + std::to_string(W.size()) +
            " != H_in*H_out=" + std::to_string(H_in * hidden_out));
    }

    // Ablation: OBELISK_MATMUL_VANILLA=1 routes to the textbook baseline
    // (full encode + multiply_plain + add_inplace). Default OFF → FULL kernel.
    if (vanilla_enabled()) {
        return matmul_ptct_vanilla(ctx, input, W, hidden_out);
    }

    // 1. Pull chain-level parameters from input.
    const std::size_t chain_idx = input[0].chain_index();
    const double      X_scale   = input[0].scale();
    auto&             ctx_data  = ctx.context().get_context_data(chain_idx);
    auto&             parms     = ctx_data.parms();
    const auto&       coeff_mod = parms.coeff_modulus();
    const std::size_t L         = coeff_mod.size();
    const std::size_t N         = parms.poly_modulus_degree();
    const double      W_scale   = ctx.params().scale;   // standard CKKS Δ

    // Sanity-check: all inputs must share level + scale (block contract).
    for (std::size_t i = 1; i < H_in; ++i) {
        if (input[i].chain_index() != chain_idx) {
            throw std::runtime_error("matmul_ptct: input ct chain mismatch");
        }
    }

    // 2. Build W_rns on host (broadcast-scalar pre-reduction), upload, run.
    std::vector<uint64_t> q_host(L);
    for (std::size_t p = 0; p < L; ++p) q_host[p] = coeff_mod[p].value();
    std::vector<uint64_t> W_rns_host =
        build_W_rns_host(W, H_in, hidden_out, W_scale, q_host);

    auto stream = phantom::util::global_variables::default_stream->get_stream();
    uint64_t* d_W_rns = nullptr;
    cuda_check(cudaMallocAsync(&d_W_rns, W_rns_host.size() * sizeof(uint64_t), stream),
               "alloc W_rns");
    cuda_check(cudaMemcpyAsync(d_W_rns, W_rns_host.data(),
                               W_rns_host.size() * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, stream), "memcpy W_rns");

    // 3-7. Output alloc + fused matmul + rescale (frees d_W_rns).
    return launch_matmul(ctx, input, d_W_rns, H_in, hidden_out, L, N,
                         X_scale, W_scale, n_streams);
}

// ─── DevWeight (VRAM-resident plain weight) ─────────────────────────────────
DevWeight::DevWeight(const std::vector<double>& W,
                     std::size_t H_in_, std::size_t H_out_)
    : H_in(H_in_), H_out(H_out_) {
    if (W.size() != H_in_ * H_out_) {
        throw std::runtime_error(
            "DevWeight: W.size()=" + std::to_string(W.size()) +
            " != H_in*H_out=" + std::to_string(H_in_ * H_out_));
    }
    // Persistent (plain cudaMalloc, NOT the async ct pool): resident across all
    // inferences, never trimmed, doesn't inflate the ct working-set high-water.
    cuda_check(cudaMalloc(&d_ptr, W.size() * sizeof(double)), "DevWeight alloc");
    cuda_check(cudaMemcpy(d_ptr, W.data(), W.size() * sizeof(double),
                          cudaMemcpyHostToDevice), "DevWeight upload");
}

DevWeight::~DevWeight() {
    if (d_ptr) cudaFree(d_ptr);
}

DevWeight::DevWeight(DevWeight&& o) noexcept
    : d_ptr(o.d_ptr), H_in(o.H_in), H_out(o.H_out) {
    o.d_ptr = nullptr; o.H_in = 0; o.H_out = 0;
}

DevWeight& DevWeight::operator=(DevWeight&& o) noexcept {
    if (this != &o) {
        if (d_ptr) cudaFree(d_ptr);
        d_ptr = o.d_ptr; H_in = o.H_in; H_out = o.H_out;
        o.d_ptr = nullptr; o.H_in = 0; o.H_out = 0;
    }
    return *this;
}

Tensor matmul_ptct(CkksContext& ctx,
                   const Tensor& input,
                   const DevWeight& W,
                   std::size_t hidden_out,
                   std::size_t n_streams) {
    const std::size_t H_in = input.size();
    if (H_in == 0) throw std::runtime_error("matmul_ptct(dev): empty input");
    if (n_streams == 0) throw std::runtime_error("matmul_ptct(dev): n_streams must be > 0");
    if (W.empty()) throw std::runtime_error("matmul_ptct(dev): empty DevWeight");
    if (W.H_in != H_in || W.H_out != hidden_out) {
        throw std::runtime_error(
            "matmul_ptct(dev): DevWeight shape [" + std::to_string(W.H_in) + "x" +
            std::to_string(W.H_out) + "] != [" + std::to_string(H_in) + "x" +
            std::to_string(hidden_out) + "]");
    }

    // Ablation: OBELISK_MATMUL_VANILLA=1 → textbook baseline. The resident
    // DevWeight is copied back to host so the vanilla recipe (which re-encodes
    // each scalar) can run; this only happens in the ablation path.
    if (vanilla_enabled()) {
        std::vector<double> W_host(H_in * hidden_out);
        cuda_check(cudaMemcpy(W_host.data(), W.d_ptr,
                              W_host.size() * sizeof(double),
                              cudaMemcpyDeviceToHost), "DevWeight D2H (vanilla)");
        return matmul_ptct_vanilla(ctx, input, W_host, hidden_out);
    }

    // 1. Chain-level parameters from input (same as host path).
    const std::size_t chain_idx = input[0].chain_index();
    const double      X_scale   = input[0].scale();
    auto&             ctx_data  = ctx.context().get_context_data(chain_idx);
    auto&             parms     = ctx_data.parms();
    const std::size_t L         = parms.coeff_modulus().size();
    const std::size_t N         = parms.poly_modulus_degree();
    const double      W_scale   = ctx.params().scale;
    for (std::size_t i = 1; i < H_in; ++i) {
        if (input[i].chain_index() != chain_idx) {
            throw std::runtime_error("matmul_ptct(dev): input ct chain mismatch");
        }
    }

    // 2. Build W_rns ON THE GPU from the resident plain weight (no host build,
    //    no W_rns H2D). Output buffer lives in the async ct pool, freed by
    //    launch_matmul after the matmul kernel consumes it.
    auto stream = phantom::util::global_variables::default_stream->get_stream();
    uint64_t* d_W_rns = nullptr;
    const std::size_t n_rns = H_in * hidden_out * L;
    cuda_check(cudaMallocAsync(&d_W_rns, n_rns * sizeof(uint64_t), stream),
               "alloc W_rns(dev)");
    const DModulus* d_moduli = ctx.context().gpu_rns_tables().modulus();
    {
        const long long total = static_cast<long long>(H_in) * hidden_out;
        const int threads = 256;
        const int blocks  = static_cast<int>((total + threads - 1) / threads);
        build_W_rns_kernel<<<blocks, threads, 0, stream>>>(
            W.d_ptr, d_W_rns, d_moduli,
            static_cast<int>(H_in), static_cast<int>(hidden_out),
            static_cast<int>(L), W_scale);
        cuda_check(cudaGetLastError(), "build_W_rns_kernel launch");
    }

    // 3-7. Same launcher as the host path.
    return launch_matmul(ctx, input, d_W_rns, H_in, hidden_out, L, N,
                         X_scale, W_scale, n_streams);
}

// ─── Accumulate-in-place (bounded transient) ────────────────────────────────
// Same math as the DevWeight matmul above, but the output is produced in small
// BLK-ct blocks and folded into `acc` immediately, so the full hidden_out-ct
// partial is never allocated. Byte-identical to matmul_ptct(dev) + per-ct add:
// the full W_rns is built once, then the SAME matmul kernel runs per block into
// a small scratch (rescaled identically to launch_matmul), which is moved
// (init) or add_inplace'd (accumulate) into acc at the GLOBAL output indices.
void matmul_ptct_accumulate(CkksContext&     ctx,
                            const Tensor&    input,
                            const DevWeight& W,
                            std::size_t      hidden_out,
                            Tensor&          acc,
                            bool             init) {
    // Output-block size: a small multiple of PANEL_OUT (=16). Default = PANEL_OUT
    // (one panel) minimizes the co-resident transient (only BLK output ct beside
    // acc). Easy to tune upward if per-block launch overhead ever dominates.
    constexpr std::size_t BLK = PANEL_OUT;   // 16

    const std::size_t H_in = input.size();
    if (H_in == 0) throw std::runtime_error("matmul_ptct_accumulate: empty input");
    if (W.empty()) throw std::runtime_error("matmul_ptct_accumulate: empty DevWeight");
    if (W.H_in != H_in || W.H_out != hidden_out) {
        throw std::runtime_error(
            "matmul_ptct_accumulate: DevWeight shape [" + std::to_string(W.H_in) +
            "x" + std::to_string(W.H_out) + "] != [" + std::to_string(H_in) + "x" +
            std::to_string(hidden_out) + "]");
    }

    // 1. Chain-level parameters from input (identical to matmul_ptct(dev)).
    const std::size_t chain_idx = input[0].chain_index();
    const double      X_scale   = input[0].scale();
    auto&             ctx_data  = ctx.context().get_context_data(chain_idx);
    auto&             parms     = ctx_data.parms();
    const std::size_t L         = parms.coeff_modulus().size();
    const std::size_t N         = parms.poly_modulus_degree();
    const double      W_scale   = ctx.params().scale;
    for (std::size_t i = 1; i < H_in; ++i) {
        if (input[i].chain_index() != chain_idx) {
            throw std::runtime_error("matmul_ptct_accumulate: input ct chain mismatch");
        }
    }

    if (init) {
        acc.clear();
        acc.resize(hidden_out);          // filled per block below
    } else if (acc.size() != hidden_out) {
        throw std::runtime_error(
            "matmul_ptct_accumulate: acc.size()=" + std::to_string(acc.size()) +
            " != hidden_out=" + std::to_string(hidden_out) + " (accumulate mode)");
    }

    // Ablation: OBELISK_MATMUL_VANILLA=1 → the textbook recipe here too (per-head
    // W_O and FC2 under OBELISK_FUSED_ACC_IN_PLACE): every weight scalar is fully
    // encoded, multiplied and added (matmul_ptct_vanilla), and the full-width
    // result is then moved into acc (init) or added into it, as matmul_ptct
    // followed by an add would do. Default OFF → the blocked fused kernel below.
    if (vanilla_enabled()) {
        std::vector<double> W_host(H_in * hidden_out);
        cuda_check(cudaMemcpy(W_host.data(), W.d_ptr, W_host.size() * sizeof(double),
                              cudaMemcpyDeviceToHost), "DevWeight D2H (vanilla acc)");
        Tensor Y = matmul_ptct_vanilla(ctx, input, W_host, hidden_out);
        if (init) {
            acc = std::move(Y);
        } else {
            for (std::size_t j = 0; j < hidden_out; ++j)
                add_inplace(ctx.context(), acc[j], Y[j]);
        }
        return;
    }

    auto stream = phantom::util::global_variables::default_stream->get_stream();

    // 2. Build the FULL W_rns ON THE GPU once (same kernel as matmul_ptct(dev)).
    uint64_t* d_W_rns = nullptr;
    const std::size_t n_rns = H_in * hidden_out * L;
    cuda_check(cudaMallocAsync(&d_W_rns, n_rns * sizeof(uint64_t), stream),
               "alloc W_rns(acc)");
    const DModulus* d_moduli = ctx.context().gpu_rns_tables().modulus();
    {
        const long long total = static_cast<long long>(H_in) * hidden_out;
        const int threads = 256;
        const int blocks  = static_cast<int>((total + threads - 1) / threads);
        build_W_rns_kernel<<<blocks, threads, 0, stream>>>(
            W.d_ptr, d_W_rns, d_moduli,
            static_cast<int>(H_in), static_cast<int>(hidden_out),
            static_cast<int>(L), W_scale);
        cuda_check(cudaGetLastError(), "build_W_rns_kernel launch (acc)");
    }

    // 3. Input pointer array — fixed for every block.
    std::vector<const uint64_t*> ct_X_ptrs_host(H_in);
    for (std::size_t i = 0; i < H_in; ++i) ct_X_ptrs_host[i] = input[i].data();
    const uint64_t** d_ct_X_ptrs = nullptr;
    cuda_check(cudaMallocAsync(&d_ct_X_ptrs, H_in * sizeof(const uint64_t*), stream),
               "alloc ct_X_ptrs(acc)");
    cuda_check(cudaMemcpyAsync(d_ct_X_ptrs, ct_X_ptrs_host.data(),
                               H_in * sizeof(const uint64_t*),
                               cudaMemcpyHostToDevice, stream), "memcpy ct_X_ptrs(acc)");

    // 4. GLOBAL-indexed output pointer array. The kernel writes
    //    ct_Y_ptrs[panel·PANEL_OUT + k] (a global output index), so this must be
    //    a hidden_out-sized array; per block we repoint ONLY the block's slice at
    //    the scratch buffers (the rest is stale but never dereferenced that block).
    uint64_t** d_ct_Y_ptrs = nullptr;
    cuda_check(cudaMallocAsync(&d_ct_Y_ptrs, hidden_out * sizeof(uint64_t*), stream),
               "alloc ct_Y_ptrs(acc)");

    const int coef_tiles = (static_cast<int>(N) + BLOCK_N - 1) / BLOCK_N;
    const dim3 block(BLOCK_N);

    for (std::size_t blk_start = 0; blk_start < hidden_out; blk_start += BLK) {
        const std::size_t blk_end = std::min(blk_start + BLK, hidden_out);
        const std::size_t blk_ct  = blk_end - blk_start;

        // Fresh scratch: blk_ct output ct at level L. Copy input[0] for a
        // correctly-sized 2·L·N buffer + chain_index; the kernel overwrites every
        // coefficient (so the copied contents are irrelevant, only the shape is).
        Tensor scratch(blk_ct);
        for (std::size_t j = 0; j < blk_ct; ++j) scratch[j] = input[0];

        // Repoint the global Y-ptr slice [blk_start, blk_end) at the scratch cts.
        std::vector<uint64_t*> ct_Y_ptrs_host(blk_ct);
        for (std::size_t j = 0; j < blk_ct; ++j) ct_Y_ptrs_host[j] = scratch[j].data();
        cuda_check(cudaMemcpyAsync(d_ct_Y_ptrs + blk_start, ct_Y_ptrs_host.data(),
                                   blk_ct * sizeof(uint64_t*),
                                   cudaMemcpyHostToDevice, stream),
                   "memcpy ct_Y_ptrs(acc)");

        // Run only this block's panels (panel_start = blk_start/PANEL_OUT; BLK is a
        // multiple of PANEL_OUT ⇒ blk_start is panel-aligned). The kernel scatters
        // into the global indices [blk_start, blk_end) → the scratch buffers.
        const int panel_start  = static_cast<int>(blk_start / PANEL_OUT);
        const int n_panels_blk = static_cast<int>((blk_ct + PANEL_OUT - 1) / PANEL_OUT);
        const dim3 grid(static_cast<unsigned>(L),
                        static_cast<unsigned>(coef_tiles),
                        static_cast<unsigned>(n_panels_blk));
        matmul_ptct_kernel<<<grid, block, 0, stream>>>(
            d_ct_X_ptrs, d_ct_Y_ptrs, d_W_rns, d_moduli,
            static_cast<int>(H_in), static_cast<int>(hidden_out),
            static_cast<int>(L), static_cast<int>(N), panel_start);
        cuda_check(cudaGetLastError(), "matmul_ptct_kernel launch (acc)");

        // Settle each block ct's scale — IDENTICAL to launch_matmul's rescale.
        for (std::size_t j = 0; j < blk_ct; ++j) {
            scratch[j].set_scale(X_scale * W_scale);
            rescale_to_next_inplace(ctx.context(), scratch[j]);
        }

        // Fold into acc at the global output indices.
        if (init) {
            for (std::size_t j = 0; j < blk_ct; ++j)
                acc[blk_start + j] = std::move(scratch[j]);
        } else {
            for (std::size_t j = 0; j < blk_ct; ++j)
                add_inplace(ctx.context(), acc[blk_start + j], scratch[j]);
        }
        // scratch freed at scope end → transient bounded to BLK output ct.
    }

    cuda_check(cudaFreeAsync(d_ct_X_ptrs, stream), "free ct_X_ptrs(acc)");
    cuda_check(cudaFreeAsync(d_ct_Y_ptrs, stream), "free ct_Y_ptrs(acc)");
    cuda_check(cudaFreeAsync(d_W_rns, stream),     "free W_rns(acc)");
}

}  // namespace obelisk::blocks

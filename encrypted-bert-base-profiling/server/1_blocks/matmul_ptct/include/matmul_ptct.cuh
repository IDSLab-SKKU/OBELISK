#pragma once

// Block: matmul_ptct — Y = X · W (plain weight × ciphertext input).
//
// Column-packed Pt × Ct matmul: output ct for hidden dim h_out is a linear
// combination of input ct's, with no rotations needed. The implementation is
// a slice-fused CUDA kernel that
//   - pre-reduces W to RNS uint64 on the host (broadcast-scalar shortcut —
//     a constant plaintext's NTT-form is a per-prime broadcast, so encode's
//     iFFT and NTT are analytically identity and skipped), and
//   - collapses the (h_in × h_out) accumulation into one launch where each
//     thread keeps the panel's output accumulators in registers, scattering
//     a streamed input slice across PANEL_OUT outputs at once.
// Bit-identical to a textbook (encode + multiply_plain + add_inplace) recipe.

#include "ckks_context.cuh"
#include "codec.cuh"     // Tensor = std::vector<PhantomCiphertext>
#include "phantom.h"

#include <cstddef>
#include <vector>

namespace obelisk::blocks {

// Y = X · W with col-wise packing.
//   input      : `hidden_in` ciphertexts (= input.size()), all at the same chain
//                index and scale.
//   W          : flat row-major `[hidden_in × hidden_out]` plain matrix.
//   hidden_out : number of output columns.
//   n_streams  : split the output-panel axis across this many CUDA streams.
//                Default 1. Empirically > 1 does not speed this up at BERT
//                shape because one launch already oversubscribes the SMs; the
//                option is kept for callers with smaller H_out where panels
//                might not saturate.
//
// Returns: `hidden_out` ciphertexts, level = input level − 1, scale = input.scale
// (one multiply consumed; rescale_to_next_inplace called at the end).
//
// No bias handling — that's a separate concern (broadcast-add upstream).
// No multi-head logic — generic linear projection.
Tensor matmul_ptct(CkksContext& ctx,
                   const Tensor& input,
                   const std::vector<double>& W,
                   std::size_t hidden_out,
                   std::size_t n_streams = 1);

// ─── Resident plain-weight variant (VRAM-resident, no per-call H2D) ──────────
//
// DevWeight holds a folded plain weight matrix resident in device memory
// (`H_in × H_out` doubles, level-independent). Built ONCE — typically at model
// init from a Python-prefolded fixture — and reused across every inference.
// The matmul overload below derives the RNS form `round(W·Δ) mod q_p` ON THE
// GPU per call (cheap, independent of N) instead of building it on the host and
// copying ~H_in·H_out·L uint64 over PCIe each time. Persistent (plain
// `cudaMalloc`, NOT the async ct pool) so it neither gets trimmed nor competes
// with the ciphertext working set's high-water mark.
struct DevWeight {
    double*     d_ptr = nullptr;   // device buffer, row-major [H_in × H_out]
    std::size_t H_in  = 0;
    std::size_t H_out = 0;

    DevWeight() = default;
    // Uploads `W` (row-major [H_in × H_out], already folded) to device memory.
    DevWeight(const std::vector<double>& W, std::size_t H_in, std::size_t H_out);
    ~DevWeight();
    DevWeight(DevWeight&&) noexcept;
    DevWeight& operator=(DevWeight&&) noexcept;
    DevWeight(const DevWeight&)            = delete;
    DevWeight& operator=(const DevWeight&) = delete;

    bool empty() const { return d_ptr == nullptr; }
};

// Y = X · W using a VRAM-resident DevWeight. Identical contract / output
// (level −1, rescaled) to the host-vector overload above — bit-equivalent W_rns,
// just built on-device. No CPU build, no W_rns H2D.
Tensor matmul_ptct(CkksContext& ctx,
                   const Tensor& input,
                   const DevWeight& W,
                   std::size_t hidden_out,
                   std::size_t n_streams = 1);

// ─── Accumulate-in-place (bounded transient) ────────────────────────────────
//
// Computes `input · W` (SAME math + level/scale contract as the DevWeight
// matmul above) but instead of materializing a fresh `hidden_out`-ct partial
// and returning it, it processes the output in small BLOCKS and folds each
// block into `acc` immediately — so the full-width partial is NEVER resident
// (transient bounded to one output block). Byte-identical to
// `matmul_ptct(ctx, input, W, hidden_out)` followed by a per-ct add into `acc`:
//   - the full W_rns is built ONCE on the GPU (same build_W_rns kernel), then
//     the existing matmul kernel is run per block into a small scratch, rescaled
//     to L−1 with scale = X.scale·W.scale (identical to the matmul rescale);
//   - init == true  (first accumulation): `acc` is sized to hidden_out and the
//     blocks are MOVED into it → acc == matmul_ptct(...) output (level L−1);
//   - init == false (subsequent): each block ct is add_inplace'd into
//     acc[global output index].
// OBELISK_MATMUL_VANILLA=1 routes this to the textbook recipe as well (full
// encode + multiply_plain + add per weight, then move/add into acc).
// On return `acc` is hidden_out ct at level L−1, same scale/level as a
// matmul_ptct(...) result. Requires `acc` empty (or any state — it is resized)
// when init, and acc.size() == hidden_out when not init.
void matmul_ptct_accumulate(CkksContext&     ctx,
                            const Tensor&    input,
                            const DevWeight& W,
                            std::size_t      hidden_out,
                            Tensor&          acc,
                            bool             init);

}  // namespace obelisk::blocks

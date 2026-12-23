// 2_pipeline/ffn_llama — SwiGLU feed-forward, K-chunk streaming (LLaMA, Phase-3).
//
// K-chunk assembly of the validated Phase-3 leaves (matmul_ptct DevWeight +
// silu block) plus one ct·ct gate multiply. The loop IS the memory lever
// (carried over from 3_models/bert/fused_layer.cu): gate/up/h chunk state exists
// only inside one iteration, so the FFN working set is per-chunk, not per-inter.
// Chunking is a pure re-association of the W_down sum ⇒ bit-level algorithm-
// identical for any K dividing inter (only CKKS add-rounding order shifts).

#include "ffn_llama.cuh"

#include "leveled_arith.cuh"          // primitives::multiply_aligned (ct·ct gate)
#include "matmul_ptct.cuh"            // blocks::matmul_ptct (DevWeight overload)
#include "silu.cuh"                   // blocks::silu, blocks::kSiluLevelCost
#include "phantom.h"                  // add_inplace, mod_switch_to_next_inplace

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace obelisk::pipeline {

namespace {

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_FFN_LLAMA_TRACE");
    return v && *v && std::string(v) != "0";
}

// Running high-water mark across the pipeline's stage_mem samples (for the
// harness's "peak memory" report — the true peak is inside the chunk body).
double g_peak_gib = 0.0;

void stage_mem(const char* tag, bool trace) {
    std::size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    const double used = (t - f) / (1024.0 * 1024.0 * 1024.0);
    if (used > g_peak_gib) g_peak_gib = used;
    if (trace)
        std::cout << "  [ffn-llama-mem] " << tag << " used=" << std::fixed
                  << std::setprecision(2) << used << " GiB\n"
                  << std::defaultfloat << std::flush;
}

// Modswitch a Tensor down to `target_L` limbs (no-op if already ≤). Exact.
void park_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    for (auto& ct : cts)
        while (ct.coeff_modulus_size() > target_L)
            mod_switch_to_next_inplace(ctx.context(), ct);
}

// C2 #27: reclaim reserved-but-free async-pool blocks. Per-chunk trim keeps the
// 112-chunk FFN loop from stranding matmul scratch reservation in the pool high-
// water. Default ON (OBELISK_DECODER_POOL_TRIM=0 to disable). Numerically inert.
bool pool_trim_on() {
    const char* v = std::getenv("OBELISK_DECODER_POOL_TRIM");
    return !v || (*v && std::string(v) != "0");
}
// Per-chunk trim is separately gateable (default ON). Set OBELISK_FFN_CHUNK_TRIM=0
// to skip the 112 per-chunk sync+trim calls for a clean latency measurement — the
// decoder's single pre-FFN trim already reclaims the entry high-water, and the
// chunk loop reuses its cudaFreeAsync'd scratch within the pool, so dropping the
// per-chunk trim does not grow the FFN footprint (just removes profiling overhead).
bool chunk_trim_on() {
    const char* v = std::getenv("OBELISK_FFN_CHUNK_TRIM");
    return !v || (*v && std::string(v) != "0");
}
void pool_trim() {
    cudaDeviceSynchronize();
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, 0);
    cudaMemPoolTrimTo(pool, 0);
}

// C2 #22 (ACC_IN_PLACE): fold h_k·W_down straight into `acc` in bounded output
// blocks (blocks::matmul_ptct_accumulate) instead of materializing a fresh full
// `hidden`-ct partial and adding it — eliminates the full-width low-level partial
// that co-resides with the accumulator. Byte-identical (same on-GPU W_rns, same
// per-d k-order sum). Default ON for the memory-tight decoder path; set
// OBELISK_DECODER_ACC_IN_PLACE=0 to revert to the materialize-then-add path.
bool acc_in_place_on() {
    const char* v = std::getenv("OBELISK_DECODER_ACC_IN_PLACE");
    return !v || (*v && std::string(v) != "0");
}

}  // namespace

double ffn_llama_last_peak_gib() { return g_peak_gib; }

std::size_t ffn_llama_chunk_k(std::size_t inter) {
    std::size_t k = 128;
    if (const char* e = std::getenv("OBELISK_FFN_CHUNK_K")) {
        const long v = std::atol(e);
        if (v >= 1) k = static_cast<std::size_t>(v);
    }
    if (k == 0 || k > inter || inter % k != 0) k = inter;  // divisor, else no-chunk
    return k;
}

Tensor ffn_llama(CkksContext&                                 ctx,
                 Tensor                                       input,
                 const FfnLlamaWeights&                       w,
                 std::size_t                                  hidden,
                 std::size_t                                  inter,
                 std::size_t                                  chunk_k,
                 std::size_t                                  drain_target_L,
                 const std::vector<char>*                     capture_chunk_mask,
                 std::vector<std::pair<std::size_t, Tensor>>* captured_swiglu) {
    if (input.size() != hidden)
        throw std::runtime_error("ffn_llama: input.size() != hidden");
    if (chunk_k == 0 || chunk_k > inter || inter % chunk_k != 0)
        throw std::runtime_error("ffn_llama: chunk_k must be a nonzero divisor of inter");
    const std::size_t n_chunks = inter / chunk_k;
    if (w.W_gate.size() != n_chunks || w.W_up.size() != n_chunks ||
        w.W_down.size() != n_chunks)
        throw std::runtime_error(
            "ffn_llama: weight-chunk count != inter/chunk_k — rebuild weights for "
            "this OBELISK_FFN_CHUNK_K");
    if (input[0].coeff_modulus_size() < blocks::silu_level_cost() + 2)
        throw std::runtime_error("ffn_llama: input level too low for gate matmul + silu");

    const bool            trace     = trace_enabled();
    const double          canonical = ctx.params().scale;
    const auto&           pctx      = ctx.context();
    const PhantomRelinKey& relin    = ctx.relin_key();

    if (trace) {
        std::cout << "  [ffn-llama] hidden=" << hidden << " inter=" << inter
                  << " chunk_k=" << chunk_k << " (" << n_chunks << " chunks)"
                  << "  input L=" << input[0].coeff_modulus_size()
                  << "  drain→L" << drain_target_L << "\n";
    }
    g_peak_gib = 0.0;
    stage_mem("entry (input resident)", trace);

    auto t0 = std::chrono::steady_clock::now();

    // ffn_out accumulator: `hidden` column-packed ct at low level (~L2). The
    // W_down sum reassociates over chunks, so per-chunk add is exact.
    Tensor acc;   // empty until the first chunk's W_down

    for (std::size_t k = 0; k < n_chunks; ++k) {
        // 1. gate_k = X · W_gate[k]  (holds s = gate/8: the 1/8 prescale is folded
        //    into W_gate, mirroring the silu block's input contract).   D → D-1
        Tensor gate_k = blocks::matmul_ptct(ctx, input, w.W_gate[k], chunk_k);

        // 2. silu(s) = silu(gate).                                       D-1 → D-6
        gate_k = blocks::silu(ctx, gate_k);

        // 3. up_k = X · W_up[k].                                         D → D-1
        Tensor up_k = blocks::matmul_ptct(ctx, input, w.W_up[k], chunk_k);

        // 4. h_k = gate_k ⊙ up_k  (ct·ct: align to the deeper level, relin,
        //    rescale, snap canonical). Element-wise in the intermediate column.
        Tensor h_k(chunk_k);
        for (std::size_t j = 0; j < chunk_k; ++j)
            h_k[j] = primitives::multiply_aligned(pctx, relin, gate_k[j], up_k[j],
                                                  canonical);
        gate_k.clear(); gate_k.shrink_to_fit();
        up_k.clear();   up_k.shrink_to_fit();

        // Optional swiglu cross-check capture (COPY of h_k BEFORE the drain, so
        // the compare sees the full-precision swiglu = silu(gate)⊙up).
        if (capture_chunk_mask && captured_swiglu &&
            k < capture_chunk_mask->size() && (*capture_chunk_mask)[k]) {
            Tensor copy = h_k;   // deep copy (h_k continues into the drain/W_down)
            captured_swiglu->emplace_back(k, std::move(copy));
        }

        // 5. Drain h_k → drain_target_L (exact — burns the silu slack so the
        //    accumulator sits LOW; nothing downstream needs the dropped levels).
        park_tensor_to_L(ctx, h_k, drain_target_L);

        // 6. h_k · W_down[k]  (→ drain_target_L - 1), accumulate over chunks.
        if (acc_in_place_on()) {
            // Fold straight into `acc` in bounded output blocks — the full
            // `hidden`-ct partial is never resident (byte-identical to the
            // materialize-then-add path below).
            blocks::matmul_ptct_accumulate(ctx, h_k, w.W_down[k], hidden,
                                           acc, /*init=*/acc.empty());
            h_k.clear(); h_k.shrink_to_fit();
        } else {
            Tensor part_k = blocks::matmul_ptct(ctx, h_k, w.W_down[k], hidden);
            h_k.clear(); h_k.shrink_to_fit();
            if (acc.empty()) {
                acc = std::move(part_k);
            } else {
                for (std::size_t d = 0; d < hidden; ++d)
                    add_inplace(pctx, acc[d], part_k[d]);
                part_k.clear(); part_k.shrink_to_fit();
            }
        }

        if (k == 0) stage_mem("chunk0 (input + acc + chunk working set)", trace);

        // Reclaim this chunk's matmul/silu scratch so the pool high-water stays
        // flat across all n_chunks instead of ratcheting toward the card ceiling.
        if (pool_trim_on() && chunk_trim_on()) pool_trim();
    }

    input.clear(); input.shrink_to_fit();
    stage_mem("exit (ffn_out only)", trace);

    if (trace) {
        const double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "  [ffn-llama] ffn_out L=" << acc[0].coeff_modulus_size()
                  << "  peak=" << std::fixed << std::setprecision(2) << g_peak_gib
                  << " GiB  total=" << std::setprecision(1) << sec << " s\n"
                  << std::defaultfloat;
    }
    return acc;
}

}  // namespace obelisk::pipeline

// 3_models/bert/fused_layer — per-head fused BERT encoder layer (increment 1).
//
// Attention is computed ONE HEAD at a time: project the head's Q/K/V (head_dim
// ct each, from the pre-sliced per-head weights), QK^T, softmax, ×V, write the
// head's head_dim outputs into the concat accumulator, then free — so full Q/K
// and the full 1536-ct QK^T score tensor are never simultaneously resident.
// The post-attention tail (W_O → residual → BTS#1 → LN1) and the FFN reuse the
// existing validated blocks (mirrors attention_full + single_layer EXACTLY, so
// the numerics are identical — only the peak memory changes).
//
// V-LEVEL NOTE (matches attention_full): V is projected at the FULL Q/K level
// then modswitch-PARKED down to the softmax output level. Projecting V directly
// at a low level (matmul on a drained X) is NOT bit-identical (broke cos→0.58 in
// attention_full); modswitch-park IS exact.

#include "fused_layer.cuh"

#include "bias_add.cuh"              // blocks::bias_add_inplace
#include "bert_ln_l16.cuh"          // blocks::bert_ln_l16::bert_ln_dual (LN1 dual)
#include "bert_ln2_l2.cuh"          // blocks::bert_ln2_l2::bert_ln_l2_dual (LN2 narrow dual)
#include "bert_ln2_wide.cuh"        // blocks::bert_ln2_wide::bert_ln_wide_dual (LN2 wide dual)
#include "ln_common.cuh"            // blocks::ln_common::set_ln2_layer (per-layer LN2 uscale table)
#include "npy.cuh"                  // io::save_npy_f64 (OBELISK_FUSED_STAGE_DUMP)
#include "bts_attn.cuh"             // pipeline::bts_attn
#include "encode_scalar.cuh"        // primitives::encode_scalar (BTS1 prescale fold)
#include "ffn_final.cuh"            // pipeline::ffn_final
#include "ffn_gelu.cuh"             // pipeline::ffn_gelu
#include "ffn_intermediate.cuh"     // pipeline::ffn_intermediate
#include "ffn_layernorm2.cuh"       // pipeline::ffn_layernorm2
#include "ffn_residual_addition.cuh"// pipeline::ffn_residual_addition
#include "layernorm1.cuh"          // pipeline::layernorm1
#include "matmul_ptct.cuh"          // blocks::matmul_ptct (DevWeight overload)
#include "modswitch.cuh"           // primitives::modswitch_inplace
#include "phantom.h"               // mod_switch_to_next_inplace, multiply_plain_inplace, rescale_to_next_inplace
#include "qkt.cuh"                 // pipeline::qkt
#include "residual_addition.cuh"    // pipeline::residual_addition
#include "self_output_projection.cuh"// pipeline::self_output_projection
#include "sm_v.cuh"                // pipeline::sm_v
#include "softmax2_l13.cuh"        // blocks::softmax2_l13::softmax (sm2, layer 2)
#include "softmax_l13.cuh"         // blocks::softmax_l13::softmax  (sm1)

#include <cstddef>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <chrono>
#include <iomanip>
#include <iostream>

#include <cuda_runtime.h>
#include <nvml.h>      // per-PROCESS GPU memory (OBELISK-only, immune to other procs)
#include <unistd.h>    // getpid

namespace obelisk::models::bert {

namespace {
// OBELISK-only GPU memory (bytes) for THIS process across all NVML devices, via
// NVML. Unlike the device-wide cudaMemGetInfo (total − free), this excludes every
// OTHER process's allocation, so a co-resident job (whose footprint fluctuates)
// never contaminates the peak. Returns 0 on any NVML error or if usedGpuMemory is
// unavailable, in which case the caller falls back to the device-wide reading.
unsigned long long process_gpu_mem_bytes() {
    static const bool init_ok = [] { return nvmlInit_v2() == NVML_SUCCESS; }();
    if (!init_ok) return 0;
    const unsigned int me = static_cast<unsigned int>(getpid());
    unsigned int ndev = 0;
    if (nvmlDeviceGetCount_v2(&ndev) != NVML_SUCCESS) return 0;
    for (unsigned int d = 0; d < ndev; ++d) {
        nvmlDevice_t dev;
        if (nvmlDeviceGetHandleByIndex_v2(d, &dev) != NVML_SUCCESS) continue;
        unsigned int count = 0;
        nvmlDeviceGetComputeRunningProcesses_v3(dev, &count, nullptr);  // query size
        if (count == 0) continue;
        std::vector<nvmlProcessInfo_t> procs(count);
        if (nvmlDeviceGetComputeRunningProcesses_v3(dev, &count, procs.data()) != NVML_SUCCESS)
            continue;
        for (unsigned int i = 0; i < count; ++i)
            if (procs[i].pid == me &&
                procs[i].usedGpuMemory != static_cast<unsigned long long>(-1))
                return procs[i].usedGpuMemory;
    }
    return 0;
}
}  // namespace

// qkt / sm_v / self_output_projection / residual_addition / bts_attn /
// layernorm1 / ffn_* all live in obelisk::pipeline — bring them into scope.
using namespace obelisk::pipeline;

namespace {

constexpr std::size_t kLevelEntry  = 15;   // input X
constexpr std::size_t kLevelPreLN2 = 2;    // ResFFN + LN2 input level

// Softmax output level (= V park level). Matches attention_full's smv_target_L.
std::size_t smv_target_L() {
    if (const char* e = std::getenv("OBELISK_SOFTMAX_TARGET_L")) {
        long v = std::atol(e); if (v >= 1) return static_cast<std::size_t>(v);
    }
    return 3;
}

// OBELISK_BTS1_PRESCALE (matches attention_full / bert_model). 1.0 = no-op.
double attn_read_prescale() {
    static const double val = [] {
        const char* e = std::getenv("OBELISK_BTS1_PRESCALE");
        if (!e) return 1.0;
        const double v = std::atof(e);
        return (v > 0.0) ? v : 1.0;
    }();
    return val;
}

void modswitch_tensor_to_L(CkksContext& ctx, Tensor& cts, std::size_t target_L) {
    for (auto& ct : cts) obelisk::primitives::modswitch_inplace(ctx, ct, target_L);
}

// Stage dump (decrypt-only, default OFF; diagnosis). With
// OBELISK_FUSED_STAGE_DUMP=<dir> and OBELISK_FUSED_STAGE_CH="180,308", decrypts those
// channels at a named stage and writes <dir>/L<layer>_<stage>_ch<h>.npy (32768 slots,
// slot = sq·batch + b), so a stage can be compared with its plaintext offline.
void stage_dump(CkksContext& ctx, const Tensor& t, std::size_t layer_id, const char* stage) {
    static const char* dir = std::getenv("OBELISK_FUSED_STAGE_DUMP");
    if (!dir || !*dir) return;
    static std::vector<std::size_t> ch = [] {
        std::vector<std::size_t> v;
        if (const char* e = std::getenv("OBELISK_FUSED_STAGE_CH")) {
            std::string s(e);
            std::size_t pos = 0;
            while (pos < s.size()) {
                std::size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                if (c > pos) v.push_back(static_cast<std::size_t>(std::stoul(s.substr(pos, c - pos))));
                pos = c + 1;
            }
        }
        return v;
    }();
    for (std::size_t h : ch) {
        if (h >= t.size()) continue;
        PhantomPlaintext pt;
        ctx.secret_key().decrypt(ctx.context(), t[h], pt);
        std::vector<double> v;
        ctx.encoder().decode(ctx.context(), pt, v);
        const std::string path = std::string(dir) + "/L" + std::to_string(layer_id) + "_" +
                                 stage + "_ch" + std::to_string(h) + ".npy";
        io::save_npy_f64(path, v, {v.size()});
    }
}

bool trace_enabled() {
    const char* v = std::getenv("OBELISK_SINGLE_LAYER_TRACE");
    return v && *v && std::string(v) != "0";
}
// Per-stage GPU high-water probe (driver-level used = total − free), to locate
// the binding peak across attention / BTS#1 / LN1 / FFN / LN2.
void stage_mem(const char* tag) {
    // OBELISK_DETPEAK=1 → DETERMINISTIC per-stage peak via CUDA mempool high-water
    // marks (ReservedMemHigh/UsedMemHigh catch every spike since the last read,
    // no sampling gap; no trim asymmetry). Each call reports the peak of the
    // interval since the previous call, then resets the high-water. We report the
    // live footprint (nonpool + pool UsedMemHigh) as the peak = the 24 GiB-fit
    // metric: a constrained card trims reclaimable reservation, so only the live
    // allocation binds (an RTX 4090 completes the same config at 23.7 GiB).
    // dev_used (=nonpool + ReservedMemCurrent) and stage_peak (+ReservedMemHigh)
    // BOTH include reclaimable reservation that a roomy card never releases, so
    // they inflate (nvidia-smi shows it) and are logged but are NOT the peak.
    // Layer peak = max over stages of the live footprint (per-op scans overstate,
    // catching within-op transients a constrained card trims).
    static const bool detpeak = [] {
        const char* v = std::getenv("OBELISK_DETPEAK");
        return v && *v && std::string(v) != "0";
    }();
    if (detpeak) {
        cudaDeviceSynchronize();
        cudaMemPool_t pool;
        cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long uh = 0, rh = 0, uc = 0, rc = 0;
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &uh);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &rh);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &uc);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &rc);
        std::size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        const double G = 1024.0 * 1024.0 * 1024.0;
        const double dev_all = (t - f) / G;               // device-wide (all processes)
        // OBELISK-only total from NVML (this PID). Falls back to device-wide if
        // NVML is unavailable. This is what makes `nonpool`/`live` immune to a
        // co-resident process whose footprint fluctuates.
        const unsigned long long perpid_b = process_gpu_mem_bytes();
        const double perpid     = perpid_b / G;
        const double obk_total  = perpid_b > 0 ? perpid : dev_all;   // OBELISK-only if NVML ok
        const double nonpool    = obk_total - rc / G;     // OBELISK keys+context (pool-external)
        const double stage_peak = nonpool + rh / G;       // deterministic OBELISK peak this interval
        const double live = nonpool + uh / G;   // fit metric: OBELISK live, excl. reclaimable reservation
        std::cout << "  [detpeak] " << tag
                  << " peak=" << std::fixed << std::setprecision(3) << live << " (live,OBELISK-only)"
                  << " perpid=" << perpid << (perpid_b > 0 ? "(nvml)" : "(nvml N/A)")
                  << " dev_all=" << dev_all << "(all procs)"
                  << " stage_peak=" << stage_peak << "(reserved,reclaimable)"
                  << " used_high=" << uh / G
                  << " res_high=" << rh / G
                  << " res_cur=" << rc / G << " used_cur=" << uc / G
                  << " nonpool=" << nonpool << " GiB\n"
                  << std::defaultfloat << std::flush;
        unsigned long long zero = 0;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero);
        return;
    }
    // OBELISK_STAGE_MEM_TRIM=1 → sync + release reserved-but-free pool blocks
    // before reading, so `used` reflects LIVE footprint (not the retained
    // high-water of the biggest prior transient). Distinguishes reclaimable pool
    // reservation from genuine live memory.
    static const bool trim = [] {
        const char* v = std::getenv("OBELISK_STAGE_MEM_TRIM");
        return v && *v && std::string(v) != "0";
    }();
    if (trim) {
        cudaDeviceSynchronize();
        cudaMemPool_t pool;
        cudaDeviceGetDefaultMemPool(&pool, 0);
        cudaMemPoolTrimTo(pool, 0);
    }
    std::size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    std::cout << "  [fused-mem] " << tag << " used=" << std::fixed
              << std::setprecision(2)
              << (t - f) / (1024.0 * 1024.0 * 1024.0) << " GiB"
              << (trim ? "  (trimmed/live)" : "") << "\n"
              << std::defaultfloat << std::flush;
}
// OBELISK_FUSED_ATTN_ONLY=1 → return right after the per-head attention loop
// (skip self_output / BTS#1 / FFN). Fast (~2 min) latency probe of attention.
bool fused_attn_only() {
    const char* v = std::getenv("OBELISK_FUSED_ATTN_ONLY");
    return v && *v && std::string(v) != "0";
}
// OBELISK_FUSED_WO_PERHEAD=1 → fold the output projection INTO the head loop as
// a partial sum (attn_out = Σ_g out_g · W_O[rows g]) instead of the deployed
// concat-then-project tail. The cross-head accumulator then lives at L1 (W_O
// output) rather than attn_concat at L2 (sm_v output); measures whether that
// lowers the attention-region peak. Requires hw.Wo populated.
bool wo_perhead() {
    // DEFAULT ON (deployed config): fold W_O into the head loop as an L1
    // accumulator — no full-width L2 concat. =0 reverts to concat-then-project.
    const char* v = std::getenv("OBELISK_FUSED_WO_PERHEAD");
    if (v == nullptr) return true;
    return std::string(v) != "0";
}
// OBELISK_FUSED_ACC_IN_PLACE=1 → compute the FFN-chunk FC2 and the per-head W_O
// projections directly into their running accumulator in small output blocks
// (blocks::matmul_ptct_accumulate) instead of materializing a fresh full 768-ct
// partial and then adding it. Eliminates the ~1.5 GiB full-width partial
// transient that co-resides with the accumulator; byte-identical result.
bool acc_in_place() {
    // DEFAULT ON (deployed config). =0 reverts to full-width partial + add.
    const char* v = std::getenv("OBELISK_FUSED_ACC_IN_PLACE");
    if (v == nullptr) return true;
    return std::string(v) != "0";
}
// V-projection deferral (DEFAULT ON): project V AFTER softmax instead of early
// alongside Q/K then modswitch-park. V is still projected from X (level 15) and
// snapped to the softmax output level, so the result is bit-identical. Only the
// peak timing moves. V no longer co-resides with Q and K at the QK^T peak, which
// shaves ~0.3 GiB off the attention working set at no latency cost. Set
// OBELISK_FUSED_V_LATE=0 to revert to early-V for A/B measurement.
bool v_late() {
    const char* v = std::getenv("OBELISK_FUSED_V_LATE");
    if (v == nullptr) return true;   // default ON: strict win, bit-exact
    return std::string(v) != "0";    // =0 reverts to early-V
}
// OBELISK_FUSED_FFN_PEAK_ONLY=1 → return right after the first FFN chunk's
// stage_mem (FFN-chunk0 = the FFN peak). Skips the remaining chunks + LN2 so a
// chunk-K memory sweep costs ~1 chunk instead of the full FFN. cos gate FAILS
// by design (partial accumulator). Measurement-only.
bool ffn_peak_only() {
    const char* v = std::getenv("OBELISK_FUSED_FFN_PEAK_ONLY");
    return v && *v && std::string(v) != "0";
}
// OBELISK_FUSED_STOP_AFTER_WO=1 → return y_o (the attention output = W_O·ctx+b_O)
// right after the output projection, before residual/BTS#1/FFN. Lets an attention-
// only A/B (SM*V-loop vs W_O-in-loop) be measured against Y_O.npy. Unlike
// ATTN_ONLY (returns pre-W_O), this returns the FULL attention output.
bool stop_after_wo() {
    const char* v = std::getenv("OBELISK_FUSED_STOP_AFTER_WO");
    return v && *v && std::string(v) != "0";
}
// OBELISK_FUSED_PHASE_TIMING=1 → also break attention down into qkv/qkt/softmax/
// sm_v. This inserts a per-phase cudaDeviceSynchronize (kills cross-phase
// overlap → pessimistic), so it is OFF by default; attention-total alone (two
// syncs) stays overlap-faithful for the N sweep.
bool phase_timing_enabled() {
    const char* v = std::getenv("OBELISK_FUSED_PHASE_TIMING");
    return v && *v && std::string(v) != "0";
}
// LN2 variant selector (matches single_layer_chain): layers 2-10 use the
// wide-range LN2 (high variance), 0/1/11 use narrow.
bool is_hard_ln2(std::size_t layer_id) { return layer_id >= 2 && layer_id <= 10; }

// ── OBELISK Table-3 per-op profiler (measurement-only; OBELISK_TABLE3=1). ────
// Device-synced per-op latency + LIVE peak (nonpool + pool UsedMemHigh, the 24
// GiB-fit metric matching stage_mem) + HMUL/HROT deltas, accumulated per named op
// across the attention head-loop (×12) and FFN chunk-loop. dev_used(+reserved)
// logged as reference. Disabled → begin()/end()/dump() no-ops (deploy byte-id).
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hmul();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_galois();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_hconj();
extern "C" __attribute__((visibility("default"))) unsigned long long obelisk_opcount_relin();

struct T3Prof {
    struct Row { double piece = 0, total = 0, peak = 0, peakhi = 0;
                 unsigned long long hmul = 0, hrot = 0, relin = 0, hconj = 0; int n = 0; };
    std::vector<std::pair<std::string, Row>> rows;
    bool enabled = false;
    std::chrono::steady_clock::time_point t0;
    unsigned long long h0 = 0, g0 = 0, c0 = 0, r0 = 0;
    T3Prof() {
        const char* v = std::getenv("OBELISK_TABLE3");
        enabled = v && *v && std::string(v) != "0";
    }
    Row& row_for(const std::string& name) {
        for (auto& kv : rows) if (kv.first == name) return kv.second;
        rows.emplace_back(name, Row{});
        return rows.back().second;
    }
    void begin() {
        if (!enabled) return;
        cudaDeviceSynchronize();
        cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long zero = 0;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero);
        h0 = obelisk_opcount_hmul(); g0 = obelisk_opcount_galois(); c0 = obelisk_opcount_hconj();
        r0 = obelisk_opcount_relin();
        t0 = std::chrono::steady_clock::now();
    }
    void end(const std::string& name) {
        if (!enabled) return;
        cudaDeviceSynchronize();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const unsigned long long dh = obelisk_opcount_hmul()   - h0;
        const unsigned long long dg = obelisk_opcount_galois() - g0;
        const unsigned long long dc = obelisk_opcount_hconj()  - c0;
        const unsigned long long dr = obelisk_opcount_relin()  - r0;
        cudaMemPool_t pool; cudaDeviceGetDefaultMemPool(&pool, 0);
        unsigned long long uh = 0, rc = 0;
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,        &uh);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &rc);
        std::size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
        const double G = 1024.0 * 1024.0 * 1024.0;
        const double dev_all = (t - f) / G;                 // device-wide (all procs)
        // OBELISK-only total via NVML (this PID) so a co-resident process never
        // contaminates the live peak; fall back to device-wide if NVML N/A.
        const unsigned long long perpid_b = process_gpu_mem_bytes();
        const double obk_total = perpid_b > 0 ? perpid_b / G : dev_all;
        const double nonpool  = obk_total - rc / G;
        const double live     = nonpool + uh / G;          // LIVE peak (fit metric), OBELISK-only
        Row& r = row_for(name);
        if (r.n == 0) r.piece = dt;
        r.total += dt; r.hmul += dh; r.hrot += dg; r.relin += dr; r.hconj += dc;
        if (live > r.peak)         r.peak   = live;
        if (obk_total > r.peakhi)  r.peakhi = obk_total;   // OBELISK reserved (incl. reclaimable)
        r.n += 1;
    }
    void dump(std::size_t layer_id) {
        if (!enabled) return;
        std::cout << "\n[table3] layer " << layer_id
                  << "  per-op (device-synced; peak=live=nonpool+UsedMemHigh; "
                     "dev_used=+reserved(inflated); HROT=galois-hconj; KEYSW=galois+relin)\n";
        std::cout << "[table3] " << std::left << std::setw(12) << "op"
                  << std::right << std::setw(5) << "n"
                  << std::setw(9) << "piece" << std::setw(9) << "total"
                  << std::setw(10) << "live" << std::setw(10) << "dev_used"
                  << std::setw(11) << "HMUL" << std::setw(11) << "HROT"
                  << std::setw(11) << "KEYSW" << std::setw(11) << "relin" << "\n";
        for (auto& kv : rows) {
            const Row& r = kv.second;
            std::cout << "[table3] " << std::left << std::setw(12) << kv.first
                      << std::right << std::setw(5) << r.n
                      << std::fixed << std::setprecision(2)
                      << std::setw(9) << r.piece << std::setw(9) << r.total
                      << std::setw(10) << r.peak << std::setw(10) << r.peakhi
                      << std::setw(11) << r.hmul << std::setw(11) << (r.hrot - r.hconj)
                      << std::setw(11) << (r.hrot + r.relin) << std::setw(11) << r.relin
                      << std::defaultfloat << "\n";
        }
        std::cout << std::flush;
    }
};

}  // namespace

std::size_t fused_heads_per_iter(std::size_t num_heads) {
    std::size_t n = 1;
    if (const char* e = std::getenv("OBELISK_FUSED_HEADS_PER_ITER")) {
        const long v = std::atol(e);
        if (v >= 1 && static_cast<std::size_t>(v) <= num_heads &&
            num_heads % static_cast<std::size_t>(v) == 0)
            n = static_cast<std::size_t>(v);
    }
    return n;
}

std::size_t fused_ffn_chunk_k(std::size_t h_inter) {
    std::size_t k = 128;
    if (const char* e = std::getenv("OBELISK_FFN_CHUNK_K")) {
        const long v = std::atol(e);
        if (v >= 1) k = static_cast<std::size_t>(v);
    }
    if (k == 0 || k > h_inter || h_inter % k != 0) k = h_inter;  // divisor, else no-chunk
    return k;
}

Tensor fused_layer(CkksContext&                         ctx,
                   Bts&                                 bts,
                   Tensor                               input,
                   const pipeline::SingleLayerWeights&  w,
                   const FusedAttnHeadWeights&          hw,
                   const FusedFfnChunkWeights&          fw,
                   const AttentionConfig&               cfg,
                   std::size_t                          batch,
                   std::size_t                          seq_len,
                   std::size_t                          layer_id) {
    // SINGLE-PATH SHIM — the per-head fused layer has exactly ONE implementation:
    // fused_layer_chain below. This wrapper only adapts the standalone contract
    // (one input tensor X in, affine-complete layer output out) onto the chain's
    // LnDual contract, so single-shot harnesses (fused_layer_check) exercise the
    // SAME code the cascade deploys. History: the two bodies used to be separate
    // copies and DRIFTED (V-late existed only here; ATTN_HEAD_TRIM / FFN_REDERIVE
    // only in the chain) — do not resurrect a second body.
    const std::size_t H = cfg.hidden();
    if (input.size() != H)
        throw std::runtime_error("fused_layer: input.size() != cfg.hidden()");
    if (batch * seq_len != ctx.params().sparse_slots)
        throw std::runtime_error("fused_layer: batch·seq_len != sparse_slots");

    // Chain input: n = X (QKV source), a = X drained to the residual level —
    // built ct-by-ct so only ONE full-level copy is transient at a time (the
    // same streaming idiom the retired body used for ln1_skip).
    blocks::LnDual in;
    in.a.resize(H);
    for (std::size_t h = 0; h < H; ++h) {
        in.a[h] = input[h];                                    // deep copy
        obelisk::primitives::modswitch_inplace(ctx, in.a[h], kLevelPreLN2);
    }
    in.n = std::move(input);

    blocks::LnDual out = fused_layer_chain(ctx, bts, std::move(in), w, hw, fw,
                                           cfg, batch, seq_len, layer_id,
                                           /*key_mask=*/nullptr,
                                           /*load_in_a=*/nullptr);

    // Measurement-only early returns (ATTN_ONLY / STOP_AFTER_WO / FFN_PEAK_ONLY)
    // deliver their payload in .n with .a empty. The normal path returns the
    // affine-complete LN2 output — that is the chain's .a (= γ·n+β); the
    // chain's .n is the affine-FOLDED next-layer QKV operand.
    return out.a.empty() ? std::move(out.n) : std::move(out.a);
}

// ───────────────────────────── CASCADE VARIANT ──────────────────────────────
blocks::LnDual fused_layer_chain(CkksContext&                         ctx,
                                 Bts&                                 bts,
                                 blocks::LnDual                       in,
                                 const pipeline::SingleLayerWeights&  w,
                                 const FusedAttnHeadWeights&          hw,
                                 const FusedFfnChunkWeights&          fw,
                                 const AttentionConfig&               cfg,
                                 std::size_t                          batch,
                                 std::size_t                          seq_len,
                                 std::size_t                          layer_id,
                                 const std::vector<double>*           key_mask,
                                 std::function<Tensor()>              load_in_a,
                                 const std::vector<double>*           prev_ln2_gamma,
                                 const std::vector<double>*           prev_ln2_beta,
                                 bool                                 need_out_a) {
    const std::size_t H  = cfg.hidden();
    const std::size_t NH = cfg.num_heads;
    const std::size_t HD = cfg.head_dim;
    // Deferred residual operand: when load_in_a is set, in.a is obtained at §3
    // (post-attention), NOT held through the attention bootstrap peak.
    const bool defer_a = static_cast<bool>(load_in_a);
    // Attention residual RE-DERIVE (env OBELISK_ATTN_REDERIVE, DEFAULT ON): instead
    // of loading/holding the dual in.a, hold in.n through the attention PiP
    // accumulation and derive in.a = (γ_prevLN2/P)·in.n + (β_prevLN2/P) at the
    // residual (mirrors the FFN re-derive at §7). Needs the producing layer's LN2
    // γ,β — so it self-disables (guard below) where they are not supplied: layer 0
    // (embedding input, no producing LN2) and the ct-checkpoint cascade (in.a comes
    // via load_in_a). =0 reverts to the dual/held-in.a path for A/B.
    static const bool attn_rederive_env = [] {
        const char* v = std::getenv("OBELISK_ATTN_REDERIVE");
        return v == nullptr || std::string(v) != "0";   // DEFAULT ON (matches FFN)
    }();
    const bool attn_rederive = attn_rederive_env &&
                               prev_ln2_gamma != nullptr && prev_ln2_beta != nullptr;
    if (in.n.size() != H || (!defer_a && !attn_rederive && in.a.size() != H))
        throw std::runtime_error("fused_layer_chain: in.n/in.a size != hidden");
    if (batch * seq_len != ctx.params().sparse_slots)
        throw std::runtime_error("fused_layer_chain: batch·seq_len != sparse_slots");

    ctx.set_galois_key_ref(bts.galois_keys());
    (void)ctx.relin_key();

    const bool trace = trace_enabled();

    // ── 0. align states ──────────────────────────────────────────────────
    //   in.n → L=15 (QKV projection input, needs the full level).
    //   in.a → L=2 NOW (lean): in.a is ONLY the attention-residual operand,
    //   added at L=1 after a (≥L2) prescale. Draining it to L=2 at entry keeps
    //   the cascade input at in.n(11 GiB)+in.a(1.5 GiB) instead of 2×11. Exact
    //   (modswitch drops limbs; residual value preserved).
    modswitch_tensor_to_L(ctx, in.n, kLevelEntry);
    // re-derive → in.a is derived from in.n at §3 (in.a arrives empty); deferred →
    // obtained at §3; else drain the carried in.a to L=2 now.
    if (!defer_a && !attn_rederive) modswitch_tensor_to_L(ctx, in.a, kLevelPreLN2);
    if (trace) stage_mem("chain: entry (in.n@L15 resident)");  // baseline + reset detpeak high-water
    T3Prof t3;   // per-op profiler (OBELISK_TABLE3=1; else no-op)

    const std::size_t N          = fused_heads_per_iter(NH);
    const std::size_t num_groups = NH / N;
    const std::size_t group_w    = N * HD;
    if (hw.Wq.size() != num_groups)
        throw std::runtime_error("fused_layer_chain: head-weight count != num_heads/N");
    const AttentionConfig cfg_grp{N, HD};
    const AttentionConfig cfg_one{1, HD};
    const std::size_t smv_L     = smv_target_L();
    const bool        use_sm2   = (layer_id == 2);
    const double      canonical = ctx.params().scale;
    const bool        vlate     = v_late();   // OBELISK_FUSED_V_LATE (default ON): project V after softmax

    // Output-projection placement (ported from fused_layer): deployed path fills
    // attn_concat (768 ct @ L2) and projects once; the WO_PERHEAD variant folds
    // W_O into the head loop as an L1 accumulator (no full-width L2 concat).
    const bool wo_ph  = wo_perhead();
    const bool acc_ip = acc_in_place();
    if (wo_ph && hw.Wo.size() != num_groups)
        throw std::runtime_error(
            "fused_layer_chain: OBELISK_FUSED_WO_PERHEAD set but hw.Wo not populated "
            "(expected " + std::to_string(num_groups) + " group slices)");

    // ── 1. PER-HEAD attention, projecting from in.n → attn_concat (@ L=2) ──
    // Measurement aids (ported from the retired standalone body):
    // OBELISK_FUSED_PHASE_TIMING=1 (with trace) → per-phase qkv/qkt/softmax/sm_v
    // split; inserts device syncs, so keep OFF for clean latency numbers.
    const bool phase_timing = trace && phase_timing_enabled();
    auto tmark = [] { cudaDeviceSynchronize();
                      return std::chrono::steady_clock::now(); };
    auto secs  = [](std::chrono::steady_clock::time_point a,
                    std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const auto t_attn0 = trace ? tmark() : std::chrono::steady_clock::time_point{};
    double t_qkv = 0.0, t_qkt = 0.0, t_sm = 0.0, t_smv = 0.0;
    std::chrono::steady_clock::time_point p0, p1, p2, p3, p4;

    Tensor attn_concat(wo_ph ? 0 : H);   // deployed buffer (unused in WO_PERHEAD)
    Tensor attn_acc;                     // WO_PERHEAD accumulator (empty until g=0)
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t base_h = g * N;
        t3.begin();
        if (phase_timing) p0 = tmark();
        Tensor Q_g = blocks::matmul_ptct(ctx, in.n, hw.Wq[g], group_w);
        blocks::bias_add_inplace(ctx, Q_g, hw.bq[g]);
        Tensor K_g = blocks::matmul_ptct(ctx, in.n, hw.Wk[g], group_w);
        blocks::bias_add_inplace(ctx, K_g, hw.bk[g]);
        // V projection + park to the softmax output level (exact — qkt/softmax
        // never touch V). vlate defers it past softmax so V does NOT co-reside
        // with Q/K at the QK^T peak (~0.3 GiB, bit-exact). vlate=0 → early V.
        Tensor V_g;
        auto project_and_park_V = [&] {
            V_g = blocks::matmul_ptct(ctx, in.n, hw.Wv[g], group_w);
            blocks::bias_add_inplace(ctx, V_g, hw.bv[g]);
            for (auto& ct : V_g)
                while (ct.coeff_modulus_size() > smv_L)
                    mod_switch_to_next_inplace(ctx.context(), ct);
        };
        if (!vlate) project_and_park_V();
        t3.end("Q/K/V");   // (V here only when !vlate; vlate → V in SM*V below)
        if (phase_timing) p1 = tmark();

        t3.begin();
        std::vector<Tensor> logits = qkt(ctx, std::move(Q_g), std::move(K_g),
                                         cfg_grp, batch, seq_len, /*n_streams=*/1);
        t3.end("QK^T");    // vlate: V NOT resident here → this is the peak-relief op
        Q_g.clear(); Q_g.shrink_to_fit();
        if (phase_timing) p2 = tmark();

        bts_census_tag("softmax-pBTS");   // boot census (OBELISK_BOOT_CENSUS=1); inert otherwise
        t3.begin();
        std::vector<Tensor> probs(N);
        for (std::size_t i = 0; i < N; ++i) {
            std::vector<Tensor> one_in(1);
            one_in[0] = std::move(logits[i]);
            std::vector<Tensor> one_out = use_sm2
                ? blocks::softmax2_l13::softmax(ctx, bts, std::move(one_in), cfg_one,
                      batch, seq_len, layer_id, true, smv_L, base_h + i, 13.0, 6, key_mask)
                : blocks::softmax_l13::softmax(ctx, bts, std::move(one_in), cfg_one,
                      batch, seq_len, layer_id, true, smv_L, base_h + i, 13.0, 6, key_mask);
            probs[i] = std::move(one_out[0]);
        }
        t3.end("softmax");
        if (phase_timing) p3 = tmark();

        t3.begin();
        if (vlate) project_and_park_V();   // deferred: V never resident at the QK^T/softmax peak

        for (auto& row : probs) for (auto& ct : row) ct.set_scale(canonical);
        for (auto& ct : V_g) ct.set_scale(canonical);
        {
            const std::size_t Lt = probs[0][0].coeff_modulus_size();
            while (V_g[0].coeff_modulus_size() > Lt)
                for (auto& ct : V_g) mod_switch_to_next_inplace(ctx.context(), ct);
        }
        Tensor out_g = sm_v(ctx, std::move(probs), std::move(V_g), cfg_grp, batch, seq_len);
        t3.end("SM*V");    // vlate: includes the deferred V projection
        if (phase_timing) { p4 = tmark();
            t_qkv += secs(p0, p1); t_qkt += secs(p1, p2);
            t_sm  += secs(p2, p3); t_smv += secs(p3, p4); }
        t3.begin();
        if (wo_ph) {
            // Fold this group's W_O row block into the persistent L1 accumulator
            // (out_g @ L2 → H ct @ L1), freeing out_g immediately (no L2 concat).
            if (acc_ip) {
                blocks::matmul_ptct_accumulate(ctx, out_g, hw.Wo[g], H,
                                               attn_acc, /*init=*/g == 0);
                out_g.clear(); out_g.shrink_to_fit();
            } else {
                Tensor partial = blocks::matmul_ptct(ctx, out_g, hw.Wo[g], H);
                out_g.clear(); out_g.shrink_to_fit();
                if (attn_acc.empty()) attn_acc = std::move(partial);
                else {
                    for (std::size_t d = 0; d < H; ++d)
                        add_inplace(ctx.context(), attn_acc[d], partial[d]);
                    partial.clear(); partial.shrink_to_fit();
                }
            }
        } else {
            for (std::size_t d = 0; d < group_w; ++d)
                attn_concat[base_h * HD + d] = std::move(out_g[d]);
        }
        t3.end("W_O");
        // OBELISK_ATTN_HEAD_TRIM=1 → release this group's softmax/QKT/BTS transients
        // so the per-head working set does not accumulate into the pool high-water.
        // (The attention-loop peak is retained pool churn, not live memory — same
        // mechanism the FFN CHUNK_TRIM addresses; without it the loop high-water is
        // set by the biggest single-head transient × allocator retention.)
        static const bool attn_trim = [] {   // DEFAULT ON (deployed); =0 disables
            const char* v = std::getenv("OBELISK_ATTN_HEAD_TRIM");
            return v == nullptr || std::string(v) != "0";
        }();
        if (attn_trim) {
            cudaDeviceSynchronize();
            cudaMemPool_t pool;
            cudaDeviceGetDefaultMemPool(&pool, 0);
            cudaMemPoolTrimTo(pool, 0);
        }
    }
    // Under attn_rederive, in.n must survive to §3 (the residual re-derives in.a
    // from it). QKV has consumed it, but the derivation is its last use.
    if (!attn_rederive) { in.n.clear(); in.n.shrink_to_fit(); }   // in.n consumed by QKV
    if (trace) {
        std::cout << std::fixed << std::setprecision(2)
                  << "\n  [fused-attn] N=" << N << " heads/iter, " << num_groups
                  << " groups → attention total = " << secs(t_attn0, tmark()) << " s\n";
        if (phase_timing)
            std::cout << "    qkv+bias=" << t_qkv << "  qkt=" << t_qkt
                      << "  softmax=" << t_sm << "  (up-to-softmax="
                      << (t_qkv + t_qkt + t_sm) << ")  sm_v=" << t_smv << " s\n";
        std::cout << std::flush;
        stage_mem("chain: after-attention-loop");
    }
    if (fused_attn_only()) {
        // Measurement-only early return: attention output pre-W_O (or the W_O
        // accumulator under WO_PERHEAD), delivered in .n; cos gate FAILS by design.
        if (trace)
            std::cout << "  [fused-attn] OBELISK_FUSED_ATTN_ONLY=1 → early return "
                         "(skip W_O/BTS#1/FFN; cos gate will FAIL by design)\n"
                      << std::flush;
        blocks::LnDual early;
        early.n = wo_ph ? std::move(attn_acc) : std::move(attn_concat);
        return early;
    }

    // ── 2. self_output (W_O) + bias ──
    // WO_PERHEAD: attn_acc IS Y_O pre-bias (add b_O once, level/scale preserving).
    // Deployed: project the full L2 concat once.
    Tensor y_o;
    if (wo_ph) {
        y_o = std::move(attn_acc);
        blocks::bias_add_inplace(ctx, y_o, w.b_O);
    } else {
        y_o = self_output_projection(ctx, attn_concat, w.W_O, w.b_O, H);
        attn_concat.clear(); attn_concat.shrink_to_fit();
    }
    if (trace) stage_mem(wo_ph ? "chain: after-W_O (per-head)" : "chain: after-W_O");
    if (stop_after_wo()) {
        // Measurement-only: return the full attention output Y_O (pre-residual)
        // in .n — compare vs Y_O.npy. cos gate FAILS by design.
        if (trace)
            std::cout << "  [fused] OBELISK_FUSED_STOP_AFTER_WO=1 → return y_o "
                         "(attention output, pre-residual; compare vs Y_O.npy)\n"
                      << std::flush;
        blocks::LnDual early;
        early.n = std::move(y_o);
        return early;
    }

    // ── 3. ResAttn = Y_O + in.a ──
    if (attn_rederive) {
        // Re-derive in.a = (γ_prevLN2/P)·in.n + (β_prevLN2/P) from the held in.n,
        // now that the attention PiP accumulation has consumed it. in.n @ L15 →
        // L=2, ×(γ/P) rescale → L=1, +(β/P). The 1/P BTS#1 prescale folds into the
        // per-h γ,β (no separate PMUL). Byte-equivalent to the dual+prescaled in.a
        // (a = u·(γ·r)+β = γ·(u·r)+β = γ·n+β). No dual .a is produced or stored.
        const std::size_t L_res1 = y_o[0].coeff_modulus_size() + 1;   // typ. L=2
        const double P = attn_read_prescale();
        const auto& pctx = ctx.context();
        in.a = std::move(in.n);   // in.n becomes in.a (its last use)
        for (std::size_t h = 0; h < H; ++h) {
            while (in.a[h].coeff_modulus_size() > L_res1)
                mod_switch_to_next_inplace(pctx, in.a[h]);
            PhantomPlaintext gpt = primitives::encode_scalar(
                ctx, (*prev_ln2_gamma)[h] / P, in.a[h].chain_index(), canonical);
            multiply_plain_inplace(pctx, in.a[h], gpt);
            rescale_to_next_inplace(pctx, in.a[h]);   // → L=1 (residual level)
            in.a[h].set_scale(canonical);
            PhantomPlaintext bpt = primitives::encode_scalar(
                ctx, (*prev_ln2_beta)[h] / P, in.a[h].chain_index(), canonical);
            add_plain_inplace(pctx, in.a[h], bpt);
        }
    } else {
        // Deferred: obtain in.a HERE (post-attention loop; in.n already freed) so
        // it never co-resides on the attention softmax-bootstrap peak. The load
        // lands post-attention with ample room; value identical to entry-load.
        if (defer_a) {
            in.a = load_in_a();
            modswitch_tensor_to_L(ctx, in.a, kLevelPreLN2);
        }
        const double prescale = attn_read_prescale();
        if (prescale != 1.0) {
            const double inv_P = 1.0 / prescale;
            const auto& pctx = ctx.context();
            for (auto& ct : in.a) {
                PhantomPlaintext pt = primitives::encode_scalar(
                    ctx, inv_P, ct.chain_index(), canonical);
                multiply_plain_inplace(pctx, ct, pt);
                rescale_to_next_inplace(pctx, ct);
                ct.set_scale(canonical);
            }
        }
    }
    Tensor res_attn = residual_addition(ctx, std::move(in.a), y_o);
    y_o.clear(); y_o.shrink_to_fit();

    // ── 4. BTS#1 → LN1 DUAL (n1 @ L=15, a1 @ L=14) ──
    bts_census_tag("BTS#1-full");
    t3.begin();
    pipeline::set_bts1_layer(layer_id);   // row of OBELISK_BTS1_DC_TABLE (inert if unset)
    res_attn = bts_attn(ctx, bts, std::move(res_attn));
    t3.end("BTS#1");
    stage_dump(ctx, res_attn, layer_id, "res_attn");
    if (trace) stage_mem("chain: after-BTS#1");
    // n1 → FFN input (L=14), a1 → residual (L=2): drain IN the LN output loop so
    // the dual outputs never co-reside at full level (cascade peak −~10 GiB).
    // OBELISK_FFN_REDERIVE=1 (DEFAULT ON) → the FFN residual re-derives a1 = γ1·n1+β1
    // from n1, so LN1 need not emit its affine a at all: need_a=false skips the per-h
    // γ·r mult + β add and the 768-ct a tensor that would only be discarded below.
    // =0 keeps the legacy LN1-emitted a1_skip carried through the FFN.
    static const bool ffn_rederive = [] {
        const char* v = std::getenv("OBELISK_FFN_REDERIVE");
        return v == nullptr || std::string(v) != "0";
    }();
    bts_census_tag("LN1-pBTS");
    t3.begin();
    blocks::LnDual ln1 = blocks::bert_ln_l16::bert_ln_dual(
        ctx, bts, std::move(res_attn), w.LN1_gamma, w.LN1_beta, w.eps,
        /*need_n=*/true, /*out_n_target_L=*/14, /*out_a_target_L=*/kLevelPreLN2,
        /*need_a=*/!ffn_rederive);
    t3.end("LN1");
    if (trace) stage_mem("chain: after-LN1(dual)");

    // ── 5. n1 → L=14 (FFN input), a1 → L=2 (residual operand) ──
    // With ffn_rederive ON, LN1 emitted no a (need_a=false above); the residual
    // re-derives a1 = γ1·n1+β1 from the held n1 (= u·(γ·r)+β = γ·(u·r)+β = γ·n1+β,
    // byte-equivalent). =0 carries the LN1-emitted a1_skip through the FFN instead.
    Tensor n1 = std::move(ln1.n);
    stage_dump(ctx, n1, layer_id, "n1");
    modswitch_tensor_to_L(ctx, n1, /*L=*/14);
    Tensor a1_skip;
    if (!ffn_rederive) {
        a1_skip = std::move(ln1.a);
        modswitch_tensor_to_L(ctx, a1_skip, kLevelPreLN2);
    } else {
        ln1.a.clear(); ln1.a.shrink_to_fit();   // re-derived from n1 at the residual
    }

    // ── 6. K-chunk FFN consuming n1 (folded W_inter) ──
    const std::size_t H_inter    = w.W_inter.H_out;
    const std::size_t K          = fused_ffn_chunk_k(H_inter);
    const std::size_t num_chunks = H_inter / K;
    if (fw.W1.size() != num_chunks)
        throw std::runtime_error("fused_layer_chain: ffn-chunk count != H_inter/K");
    static const bool chunk_trim = [] {   // DEFAULT ON (deployed); =0 disables
        const char* v = std::getenv("OBELISK_FFN_CHUNK_TRIM");
        return v == nullptr || std::string(v) != "0";
    }();
    // Release the LN1/BTS#1/n1-drain working churn BEFORE the FFN loop so chunk0's
    // high-water starts from the genuine {n1 + keys} state, not the carried LN1 peak
    // (the FFN-chunk0 stage_mem — the layer peak in the cascade — is set by this).
    if (chunk_trim) {
        cudaDeviceSynchronize();
        cudaMemPool_t pool;
        cudaDeviceGetDefaultMemPool(&pool, 0);
        cudaMemPoolTrimTo(pool, 0);
    }
    Tensor accumulator;
    for (std::size_t g = 0; g < num_chunks; ++g) {
        t3.begin();
        Tensor chunk = ffn_intermediate(ctx, n1, fw.W1[g], K);
        t3.end("FC1");
        t3.begin();
        chunk = ffn_gelu(ctx, std::move(chunk), fw.b1[g]);
        t3.end("GELU");
        t3.begin();
        if (acc_ip) {
            // Accumulate-in-place: FC2 output folded straight into accumulator in
            // small output blocks — the full 768-ct L2 partial is never resident.
            blocks::matmul_ptct_accumulate(ctx, chunk, fw.W2[g], H,
                                           accumulator, /*init=*/g == 0);
            chunk.clear(); chunk.shrink_to_fit();
        } else {
            Tensor partial = ffn_final(ctx, chunk, fw.W2[g], H);
            chunk.clear(); chunk.shrink_to_fit();
            if (accumulator.empty()) accumulator = std::move(partial);
            else {
                accumulator = ffn_residual_addition(ctx, std::move(accumulator), partial);
                partial.clear(); partial.shrink_to_fit();
            }
        }
        t3.end("FC2+acc");
        if (trace && (g == 0 || g == num_chunks / 2 || g + 1 == num_chunks))
            stage_mem((std::string("  chain FFN chunk") + std::to_string(g)).c_str());
        if (ffn_peak_only() && g == 0) {
            // Measurement-only: chunk0 = the FFN peak; skip the rest + LN2 so a
            // chunk-K memory sweep costs ~1 chunk. cos gate FAILS by design.
            if (trace)
                std::cout << "  [fused-ffn] OBELISK_FUSED_FFN_PEAK_ONLY=1 → early "
                             "return after chunk0 (skip rest+LN2; cos FAILS by design)\n"
                          << std::flush;
            blocks::LnDual early;
            early.n = std::move(accumulator);   // partial (chunk0 only)
            return early;
        }
        // OBELISK_FFN_CHUNK_TRIM=1 → release reserved-but-free pool blocks so the
        // FFN-loop high-water does not grow with chunk count (allocator churn).
        if (chunk_trim) {
            cudaDeviceSynchronize();
            cudaMemPool_t pool;
            cudaDeviceGetDefaultMemPool(&pool, 0);
            cudaMemPoolTrimTo(pool, 0);
        }
    }
    if (!ffn_rederive) { n1.clear(); n1.shrink_to_fit(); }
    blocks::bias_add_inplace(ctx, accumulator, w.b_outer);
    if (trace) stage_mem("chain: after-FFN");

    // ── 7. ResFFN = accumulator + a1 (@ L=2) ──
    if (ffn_rederive) {
        // Re-derive a1 = γ1·n1 + β1 from the held n1 (n1 @ L14 → L3, ×γ1 → L2,
        // +β1 → a1 @ L2). Byte-equivalent to the dual's ln1.a (= u·(γ·r)+β).
        const auto& pctx = ctx.context();
        for (std::size_t h = 0; h < H; ++h) {
            while (n1[h].coeff_modulus_size() > 3)
                mod_switch_to_next_inplace(pctx, n1[h]);
            PhantomPlaintext gpt = primitives::encode_scalar(
                ctx, w.LN1_gamma[h], n1[h].chain_index(), canonical);
            multiply_plain_inplace(pctx, n1[h], gpt);
            rescale_to_next_inplace(pctx, n1[h]);            // L3 → L2
            n1[h].set_scale(canonical);
            PhantomPlaintext bpt = primitives::encode_scalar(
                ctx, w.LN1_beta[h], n1[h].chain_index(), canonical);
            add_plain_inplace(pctx, n1[h], bpt);
        }
        a1_skip = std::move(n1);            // n1 is now a1 @ L2
    }
    stage_dump(ctx, accumulator, layer_id, "ffn");
    Tensor res_ffn = ffn_residual_addition(ctx, std::move(a1_skip), accumulator);
    stage_dump(ctx, res_ffn, layer_id, "res_ffn");
    accumulator.clear(); accumulator.shrink_to_fit();
    a1_skip.clear(); a1_skip.shrink_to_fit();

    // ── 8. LN2 DUAL (narrow/wide by layer_id) → (n2, a2) ──
    bts_census_tag("LN2-pBTS+BTS#2");   // LN2 partial BTS and BTS#2 share this region
    blocks::LnDual ln2;
    blocks::ln_common::set_ln2_layer(layer_id);   // row of OBELISK_LN2_USCALE_LAYER_TABLE (inert if unset)
    if (is_hard_ln2(layer_id)) {
        // n2 → next-layer QKV (keep @ L=15), a2 → next residual (drain to L=2).
        // Lean+drain ported from bert_ln2_l2 (was the 46.5 GiB wide-LN2 leak).
        ln2 = blocks::bert_ln2_wide::bert_ln_wide_dual(
            ctx, bts, std::move(res_ffn), w.LN2_gamma, w.LN2_beta, w.eps,
            /*need_n=*/true, /*out_n_target_L=*/0, /*out_a_target_L=*/kLevelPreLN2,
            /*need_a=*/need_out_a);
    } else {
        // n2 → next-layer QKV (keep @ L=15), a2 → next residual (drain to L=2).
        // need_out_a=false ⇒ emit n2 only; the next layer re-derives a2 from n2.
        ln2 = blocks::bert_ln2_l2::bert_ln_l2_dual(
            ctx, bts, std::move(res_ffn), w.LN2_gamma, w.LN2_beta, w.eps,
            /*need_n=*/true, /*out_n_target_L=*/0, /*out_a_target_L=*/kLevelPreLN2,
            /*need_a=*/need_out_a);
    }
    res_ffn.clear(); res_ffn.shrink_to_fit();
    if (trace) stage_mem("chain: after-LN2(dual)");
    t3.dump(layer_id);   // per-op Table-3 rows (LN2 pre/BTS2/post printed inside LN2)
    return ln2;
}

}  // namespace obelisk::models::bert

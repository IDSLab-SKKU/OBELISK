#include "bts.cuh"

#include "Bootstrapper.cuh"   // pulls in the bootstrap library via using-directives — contained to this TU
#include "util/numth.h"       // phantom::arith::naf — for NAF key-count pruning (V2/V3)

#include <stdexcept>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <cmath>
#include <complex>
#include <utility>

#include <cuda_runtime.h>   // cudaDeviceSynchronize (OBELISK_BOOT_CENSUS)

// Key-switch time census scope hooks (defined in phantom-fhe-patch/src/evaluate.cu).
// Raising the scope while bootstrap_3 runs routes every key-switch it issues into
// the BTS bucket; everything outside falls into the ex-BTS bucket. Inert (a
// thread-local increment) unless OBELISK_KS_CENSUS is set, so deploy is byte-id.
extern "C" __attribute__((visibility("default"))) void obelisk_ks_bts_enter();
extern "C" __attribute__((visibility("default"))) void obelisk_ks_bts_exit();

namespace obelisk {

namespace {
struct KsBtsScope {
    KsBtsScope()  { obelisk_ks_bts_enter(); }
    ~KsBtsScope() { obelisk_ks_bts_exit(); }
};
}  // namespace

// ---------------------------------------------------------------------------
// NAF Galois key-count reduction, ported from the baseline
// GPU implementation.
//
// Default (env unset) keeps the deployed key set. When OBELISK_BTS_KEY_PRUNE=v2|v3
// is set, we read a top-level rotation-step trace (collected by the
// instrumentation in phantom-fhe-patch/src/evaluate.cu via OBELISK_STEP_DUMP),
// compute the minimal / V3-pruned Galois-elt set, and generate only those keys
// with create_galois_keys_from_elts. Rotations whose direct key was pruned are
// reconstructed by phantom's rotate_internal NAF decomposition.
// ---------------------------------------------------------------------------
namespace {

// Hamming weight of the ephemeral sparse secret under which the bootstrap raises the modulus
// (sparse-secret encapsulation, OBELISK_SSE=1). Once c1 is uniform the raise adds I*q0 with
// I ~ N(0, (h+1)/12) per coefficient, and EvalMod covers |I| < K = 25. Largest |I| over the 808
// bootstraps of layer 0: 22-23 at h = 192 (20 or more in 1 bootstrap of 16; a tail fit puts |I| >= 25
// near 4% per layer), 12-13 at h = 64. The switching key to this secret exists only modulo
// q0 * P (341 bits, N = 2^16), where the lattice estimator gives 201.4 / 202.0 bits (MATZOV / BDGL16) for h = 64.
constexpr std::size_t kSseHammingWeight = 64;

// Read top-level rotation steps from a trace CSV (lines "step,count"; ignores
// "#..." metadata lines). Returns each step repeated `count` times so usage
// counting downstream matches the runtime.
std::vector<int> bts_read_step_trace(const std::string& path) {
    std::vector<int> trace;
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("OBELISK_BTS_KEY_PRUNE set but step trace CSV not readable: " + path);
    }
    std::string line;
    std::getline(f, line);  // header "step,count"
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string a, b;
        if (!std::getline(ss, a, ',')) continue;
        if (!std::getline(ss, b, ',')) continue;
        try {
            int step = std::stoi(a);
            long long cnt = std::stoll(b);
            for (long long i = 0; i < cnt; ++i) trace.push_back(step);
        } catch (...) { /* skip malformed */ }
    }
    return trace;
}

// Collect the galois_elts phantom's rotate_internal would touch for one
// top-level step, given the set of elts that currently HAVE a key. Mirrors
// rotate_internal (evaluate.cu) + bts_phantom_collect_elts_for_rotation_step.
void bts_collect_elts_for_step(const PhantomContext& context, int step,
                               const std::unordered_set<uint32_t>& key_elts,
                               std::unordered_set<uint32_t>& out) {
    if (step == 0) {
        out.insert(context.key_galois_tool_->get_elt_from_step(0));
        return;
    }
    const size_t coeff_count = context.first_context_data().parms().poly_modulus_degree();
    const uint32_t step_elt = context.key_galois_tool_->get_elt_from_step(step);
    if (key_elts.count(step_elt)) {
        out.insert(step_elt);
        return;
    }
    const std::vector<int> naf_step = phantom::arith::naf(step);
    // Mirror the patched rotate_internal (phantom-fhe-patch/src/evaluate.cu):
    // a pow2 NAF-leaf with no direct key halves into step/2 + step/2.
    if (naf_step.size() == 1) {
        const int abs_step = std::abs(step);
        const bool is_pow2 = abs_step > 0 && ((abs_step & (abs_step - 1)) == 0);
        if (is_pow2 && abs_step > 1) {
            bts_collect_elts_for_step(context, step / 2, key_elts, out);
            bts_collect_elts_for_step(context, step / 2, key_elts, out);
            return;
        }
        throw std::invalid_argument("bts_collect_elts_for_step: missing Galois key for NAF leaf, step=" +
                                    std::to_string(step));
    }
    for (int sub : naf_step) {
        if (static_cast<size_t>(std::abs(sub)) != (coeff_count >> 1)) {
            bts_collect_elts_for_step(context, sub, key_elts, out);
        }
    }
}

// Count galois_elt applications for one top-level step under a given key set
// (usage profile; same recursion as collect but accumulating counts).
void bts_count_elts_for_step(const PhantomContext& context, int step,
                             const std::unordered_set<uint32_t>& key_elts,
                             std::unordered_map<uint32_t, int>& count) {
    if (step == 0) {
        count[context.key_galois_tool_->get_elt_from_step(0)] += 1;
        return;
    }
    const size_t coeff_count = context.first_context_data().parms().poly_modulus_degree();
    const uint32_t step_elt = context.key_galois_tool_->get_elt_from_step(step);
    if (key_elts.count(step_elt)) {
        count[step_elt] += 1;
        return;
    }
    const std::vector<int> naf_step = phantom::arith::naf(step);
    if (naf_step.size() == 1) {
        const int abs_step = std::abs(step);
        const bool is_pow2 = abs_step > 0 && ((abs_step & (abs_step - 1)) == 0);
        if (is_pow2 && abs_step > 1) {
            bts_count_elts_for_step(context, step / 2, key_elts, count);
            bts_count_elts_for_step(context, step / 2, key_elts, count);
            return;
        }
        throw std::invalid_argument("bts_count_elts_for_step: missing Galois key for NAF leaf");
    }
    for (int sub : naf_step) {
        if (static_cast<size_t>(std::abs(sub)) != (coeff_count >> 1)) {
            bts_count_elts_for_step(context, sub, key_elts, count);
        }
    }
}

// DFS: is `step` decomposable into elts present in `avail` via NAF chaining?
// Mirrors is_decomposable + rotate_internal's pow2-halving fallback.
bool bts_is_decomposable(const PhantomContext& context, int step,
                         const std::unordered_set<uint32_t>& avail, size_t slot_count) {
    std::unordered_map<int, bool> memo;
    std::function<bool(int)> dfs = [&](int s) -> bool {
        auto it = memo.find(s);
        if (it != memo.end()) return it->second;
        if (s == 0) { memo[s] = true; return true; }
        const uint32_t s_elt = context.key_galois_tool_->get_elt_from_step(s);
        if (avail.count(s_elt)) { memo[s] = true; return true; }
        const std::vector<int> naf_steps = phantom::arith::naf(s);
        // Match the patched rotate_internal: a pow2 NAF-leaf with no direct key
        // is decomposable iff step/2 is (halving fallback).
        if (naf_steps.size() == 1) {
            const int abs_s = std::abs(s);
            const bool is_pow2 = abs_s > 0 && ((abs_s & (abs_s - 1)) == 0);
            if (is_pow2 && abs_s > 1) {
                const bool ok = dfs(s / 2);
                memo[s] = ok;
                return ok;
            }
            memo[s] = false;
            return false;
        }
        for (int sub : naf_steps) {
            if (static_cast<size_t>(std::abs(sub)) == slot_count) continue;
            if (!dfs(sub)) { memo[s] = false; return false; }
        }
        memo[s] = true;
        return true;
    };
    return dfs(step);
}

// Compute the kept Galois-elt set for V2 (used-only) or V3 (V2 + usage<=2
// prune that stays decomposable). Conjugate (step 0) elt is always kept.
std::vector<uint32_t> bts_compute_pruned_elts(const PhantomContext& context,
                                              const std::vector<int>& trace,
                                              bool do_v3, size_t slot_count,
                                              std::vector<int>& removed_steps_out) {
    // Current default key elts (the resident full set) — these are what HAVE keys.
    const auto& default_elts_ref = context.key_galois_tool_->galois_elts();
    std::unordered_set<uint32_t> full_elts(default_elts_ref.begin(), default_elts_ref.end());

    // V2: collect the minimal need set over all trace steps.
    std::unordered_set<uint32_t> need_set;
    for (int s : trace) bts_collect_elts_for_step(context, s, full_elts, need_set);
    std::vector<uint32_t> need_vec(need_set.begin(), need_set.end());
    std::sort(need_vec.begin(), need_vec.end());

    const uint32_t conj_elt = context.key_galois_tool_->get_elt_from_step(0);
    removed_steps_out.clear();
    if (!do_v3) {
        return need_vec;  // V2
    }

    // V3: usage<=2 greedy prune that keeps every trace step decomposable.
    std::unordered_map<uint32_t, int> usage;
    for (int s : trace) bts_count_elts_for_step(context, s, need_set, usage);

    // Map elt -> a representative step (for reporting). Prefer the step whose
    // direct elt == this elt from the trace; fall back to scanning small steps.
    std::unordered_map<uint32_t, int> elt_to_step;
    for (int s : trace) {
        uint32_t e = context.key_galois_tool_->get_elt_from_step(s);
        if (!elt_to_step.count(e)) elt_to_step[e] = s;
    }
    for (int s = -static_cast<int>(slot_count) + 1; s < static_cast<int>(slot_count); ++s) {
        uint32_t e = context.key_galois_tool_->get_elt_from_step(s);
        if (need_set.count(e) && !elt_to_step.count(e)) elt_to_step[e] = s;
    }

    std::unordered_set<uint32_t> avail = need_set;
    std::vector<uint32_t> removed_elts;
    for (uint32_t elt : need_vec) {
        if (elt == conj_elt) continue;
        const int u = usage.count(elt) ? usage[elt] : 0;
        if (u > 2) continue;
        std::unordered_set<uint32_t> candidate = avail;
        candidate.erase(elt);
        bool all_ok = true;
        for (int s : trace) {
            if (!bts_is_decomposable(context, s, candidate, slot_count)) { all_ok = false; break; }
        }
        if (all_ok) {
            avail.erase(elt);
            removed_elts.push_back(elt);
        }
    }

    std::vector<uint32_t> final_elts;
    final_elts.reserve(need_vec.size());
    for (uint32_t elt : need_vec) {
        if (std::find(removed_elts.begin(), removed_elts.end(), elt) == removed_elts.end()) {
            final_elts.push_back(elt);
        }
    }
    for (uint32_t e : removed_elts) {
        auto it = elt_to_step.find(e);
        removed_steps_out.push_back(it != elt_to_step.end() ? it->second : -1);
    }
    std::sort(removed_steps_out.begin(), removed_steps_out.end());
    return final_elts;
}

}  // namespace

// ---------------------------------------------------------------------------
// Preset
// ---------------------------------------------------------------------------

BtsParams BtsParams::default_preset() {
    // Must match CkksParams::default_preset()'s chain (total_level = 29, logn = 15).
    BtsParams p;
    p.loge          = 10;
    p.logn          = 15;
    p.logNh         = 15;   // logN - 1 where logN = 16
    p.total_level   = 29;   // remaining_level (15) + boot_level (14)
    // OBELISK_SWEEP_REMAINING (default unset) changes the chain's remaining_level
    // (ckks_params.cu); the bootstrap's level count follows it so its linear
    // transforms match the chain. Unset = 29. Every CkksContext also passes
    // enforce_security_bound (ckks_params.cu).
    if (const char* e = std::getenv("OBELISK_SWEEP_REMAINING")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 24) p.total_level = v + 14;
    }
    p.boundary_K    = 25;
    p.sin_cos_deg   = 59;
    p.scale_factor  = 2;
    p.inverse_deg   = 1;
    return p;
}

// ---------------------------------------------------------------------------
// Impl — owns the vendored fhe-mp-cnn state. Confined to this TU.
// ---------------------------------------------------------------------------

struct Bts::Impl {
    // Keys generated by this instance (client role, nothing loaded); unused
    // when the context carries loaded keys.
    BtsKeys                           owned;
    // The Galois key set in use: the context's loaded set, or owned.galois.
    // Referenced by ckks_eval.
    PhantomGaloisKey*                 galois = nullptr;
    // fhe_mp_cnn::CKKSEvaluator holds raw pointers into PhantomContext / keys /
    // encoder of the owning CkksContext + this Impl. Order matters:
    // ckks_eval must outlive bootstrapper, both must outlive any apply() call.
    std::unique_ptr<fhe_mp_cnn::CKKSEvaluator> ckks_eval;
    std::unique_ptr<Bootstrapper>        bootstrapper;
    // Sparse-secret encapsulation (OBELISK_SSE=1): the two switching keys are
    // installed in the bootstrapper while this instance lives.
    bool            sse_on = false;
    // Owning context, for the precision probe in apply() only.
    CkksContext*    ctx = nullptr;
    ~Impl() {
        if (sse_on) bootstrapper_set_sse_keys(nullptr, nullptr);
    }
};

// ---------------------------------------------------------------------------
// Client-side key generation
// ---------------------------------------------------------------------------

BtsKeys Bts::generate_keys(CkksContext& ctx) {
    // Needs the secret key: in a server-role process this aborts with a message.
    (void)ctx.secret_key();
    BtsKeys k;

    // Galois key generation.
    //
    // Key-set policy (OBELISK_BTS_KEY_PRUNE):
    //   unset (DEFAULT)  → deployed 29-elt set hardcoded below = the measured
    //                      used-only (v2) set of the single deployed path.
    //   =0|off|full      → full default set (create_galois_keys, 31 keys).
    //   =v2|v3           → trace-driven prune (needs OBELISK_STEP_TRACE_CSV).
    //
    // WHY the default is 29 (full-trace measurement of the deployed path):
    //   • step ±2^14 (16384): +Nh/2 ≡ −Nh/2, the SAME rotation — phantom's
    //     create_galois_keys stores the elt TWICE (structural duplicate).
    //   • elt 8193 (step −2048): applied 0 times by the deployed path.
    //   31 → 29 keys (−~0.41 GiB at α=5), latency unchanged (every used step
    //   keeps its direct key — no NAF reconstruction), cosine exact.
    // SAFETY: a rotation whose key is missing is reconstructed via NAF chaining
    // when possible and THROWS otherwise (loud, never silent) — if the config
    // ever changes shape, set OBELISK_BTS_KEY_PRUNE=0 or re-trace with =v2.
    const char* prune_mode = std::getenv("OBELISK_BTS_KEY_PRUNE");
    const bool  full_set   = prune_mode &&
        (std::strcmp(prune_mode, "0") == 0 || std::strcmp(prune_mode, "off") == 0 ||
         std::strcmp(prune_mode, "full") == 0);
    if (prune_mode == nullptr) {
        // Deployed default: the 29-elt USED-ONLY set (full 31 minus the dup
        // 2^14 elt and the unused −2048 elt, −0.41 GiB). The three cheapest
        // 1-per-boot keys {32769, 69153, 98305} keep their DIRECT keys (no
        // NAF-chain), trading ~0.6 GiB for latency; QK^T-consume frees that
        // memory elsewhere, so a 24 GiB card still fits. Cosine exact vs the
        // 26-elt/31-elt sets.
        // KEY_DROP="32769,69153,98305" → the 26-elt knee; more → 23-elt floor.
        static const std::vector<uint32_t> kDeployedElts = {
            5, 25, 625, 4097, 7937, 16385, 28609, 31745, 32769, 49665, 52429,
            57601, 61313, 63489, 65537, 67585, 69153, 81409, 86145, 89129,
            97937, 98305, 99329, 106561, 114689, 122881, 126977, 128481, 131071};
        // OBELISK_BTS_KEY_DROP="elt1,elt2,..." — measurement/knee knob: drop the
        // listed elts from the deployed set (rotations reconstruct via NAF chains,
        // as in v3). The remaining 1-per-boot elts {99329, 122881, 128481} are
        // chain-safe to drop (v3 validated all six at once — 23-elt floor:
        // 22.360 GiB @ +7.9 s). ~205 MiB per dropped key.
        std::vector<uint32_t> elts = kDeployedElts;
        if (const char* dl = std::getenv("OBELISK_BTS_KEY_DROP"); dl && dl[0]) {
            std::vector<uint32_t> drop;
            std::stringstream ss(dl);
            for (std::string tok; std::getline(ss, tok, ',');)
                if (!tok.empty()) drop.push_back(static_cast<uint32_t>(std::stoul(tok)));
            elts.erase(std::remove_if(elts.begin(), elts.end(), [&](uint32_t e) {
                           return std::find(drop.begin(), drop.end(), e) != drop.end();
                       }), elts.end());
            std::cout << "[bts-keys] KEY_DROP active: " << kDeployedElts.size()
                      << " -> " << elts.size() << " elts\n";
        }
        // OBELISK_BTS_KEY_ADD="elt1,elt2,..." — symmetric to KEY_DROP: give a
        // NAF-chained elt back its DIRECT key (drops the per-boot rotation, buys
        // latency for +~205 MiB/key). The 26→29 "used-only" step is exactly
        // ADD="32769,69153,98305" (the three cheapest 1-per-boot keys the knee
        // NAF-chained). Ignores elts already present.
        if (const char* al = std::getenv("OBELISK_BTS_KEY_ADD"); al && al[0]) {
            const std::size_t before = elts.size();
            std::stringstream ss(al);
            for (std::string tok; std::getline(ss, tok, ',');) {
                if (tok.empty()) continue;
                const uint32_t e = static_cast<uint32_t>(std::stoul(tok));
                if (std::find(elts.begin(), elts.end(), e) == elts.end())
                    elts.push_back(e);
            }
            std::cout << "[bts-keys] KEY_ADD active: " << before
                      << " -> " << elts.size() << " elts\n";
        }
        k.galois =
            ctx.secret_key().create_galois_keys_from_elts(ctx.context(), elts);
        std::cout << "[bts-keys] deployed " << elts.size()
                  << "-elt used-only set (31 full -> 29 used-only; KEY_DROP for "
                     "the 26-knee, OBELISK_BTS_KEY_PRUNE=0 for the full 31)\n";
    } else if (!full_set &&
               (std::strcmp(prune_mode, "v2") == 0 || std::strcmp(prune_mode, "v3") == 0)) {
        const bool do_v3 = (std::strcmp(prune_mode, "v3") == 0);
        const char* trace_csv = std::getenv("OBELISK_STEP_TRACE_CSV");
        if (!trace_csv || !trace_csv[0]) {
            throw std::runtime_error(
                "OBELISK_BTS_KEY_PRUNE set but OBELISK_STEP_TRACE_CSV (trace path) is empty");
        }
        const std::vector<int> trace = bts_read_step_trace(trace_csv);
        const size_t slot_count = ctx.context().first_context_data().parms().poly_modulus_degree() >> 1;

        const std::size_t default_count = ctx.context().key_galois_tool_->galois_elts().size();
        std::vector<int> removed_steps;
        const std::vector<uint32_t> kept_elts =
            bts_compute_pruned_elts(ctx.context(), trace, do_v3, slot_count, removed_steps);

        k.galois = ctx.secret_key().create_galois_keys_from_elts(ctx.context(), kept_elts);

        std::cout << "[bts-prune " << prune_mode << "] default keys=" << default_count
                  << " -> kept=" << kept_elts.size();
        if (do_v3 && !removed_steps.empty()) {
            std::cout << "  (v3 removed " << removed_steps.size() << " keys, steps:";
            for (int s : removed_steps) std::cout << ' ' << s;
            std::cout << ')';
        }
        std::cout << std::endl;
        // Dump kept elts for the report.
        std::cout << "[bts-prune " << prune_mode << "] kept_elts:";
        for (uint32_t e : kept_elts) std::cout << ' ' << e;
        std::cout << std::endl;
    } else {
        // Reference test uses create_galois_keys (default), not _from_steps.
        k.galois = ctx.secret_key().create_galois_keys(ctx.context());
    }

    // ---------------------------------------------------------------------
    // OBELISK_BTS_KEY_SEED=1 (default OFF): PRNG-seed key compression (L3).
    // OPT-IN demonstration — when unset, this block is fully inert and the
    // key set above is used byte-for-byte (deployed default unchanged).
    //
    // The `a` half of every Galois public_key is uniform random (no secret),
    // so it can be regenerated from a stored PRNG seed. We demonstrate the
    // LOAD-TIME REGEN variant: (1) measure full key footprint; (2) compress = free the `a`
    // halves, keep the seed -> measure the compressed storage/transport
    // footprint (~2x reduction on the `a` half); (3) regen `a` from the seed
    // -> measure regeneration latency; the key is then byte-identical and
    // fully usable, so the cosine gate must still PASS.
    //
    // NOTE (honest): the keyswitch inner loop needs `a` resident during the
    // layer, so after regen the HBM working set returns to full. The reported
    // reduction is the *compressed-state* footprint (what you would store on
    // disk / stream), NOT a reduction of the running HBM peak.
    // Full per-use on-the-fly regen inside the keyswitch kernel is the deeper
    // (and more invasive) variant; not implemented here.
    {
        const char* seed_mode = std::getenv("OBELISK_BTS_KEY_SEED");
        if (seed_mode && std::strcmp(seed_mode, "1") == 0) {
            const size_t full_bytes = k.galois.device_bytes();

            // (2) compress
            cudaDeviceSynchronize();
            auto t0 = std::chrono::high_resolution_clock::now();
            k.galois.seed_compress_a(ctx.context());
            cudaDeviceSynchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            const size_t compressed_bytes = k.galois.device_bytes();
            const double compress_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();

            // (3) regen (load-time) — restore a usable key, time the regen.
            auto t2 = std::chrono::high_resolution_clock::now();
            k.galois.seed_regen_a(ctx.context());
            cudaDeviceSynchronize();
            auto t3 = std::chrono::high_resolution_clock::now();
            const size_t regen_bytes = k.galois.device_bytes();
            const double regen_ms =
                std::chrono::duration<double, std::milli>(t3 - t2).count();

            const double GiB = 1024.0 * 1024.0 * 1024.0;
            std::cout << "[bts-key-seed] PRNG-seed key compression (L3, load-time regen)\n"
                      << "[bts-key-seed]   full        = " << (full_bytes / GiB)       << " GiB\n"
                      << "[bts-key-seed]   compressed  = " << (compressed_bytes / GiB) << " GiB"
                      << "  (a-half freed, seed retained)\n"
                      << "[bts-key-seed]   reduction   = "
                      << (100.0 * (double)(full_bytes - compressed_bytes) / (double)full_bytes)
                      << " %\n"
                      << "[bts-key-seed]   regen latency = " << regen_ms << " ms"
                      << "  (compress " << compress_ms << " ms)\n"
                      << "[bts-key-seed]   after-regen = " << (regen_bytes / GiB)
                      << " GiB (restored, usable)" << std::endl;
        }
    }

    // Sparse-secret encapsulation (OBELISK_SSE=1). The main secret has Hamming weight
    // kSseMainHammingWeight (ckks_params.cu); a fresh sparse secret of Hamming weight
    // kSseHammingWeight exists only long enough to make the two key-switching keys, then is
    // discarded. The bootstrap switches main -> sparse at the lowest level (key restricted to
    // q0 * P), raises the modulus under the sparse secret, and switches back to the main
    // secret at the top level. Off: nothing here runs.
    if (sse_enabled()) {
        auto t0 = std::chrono::steady_clock::now();
        {
            // Same context as the main key: a second PhantomContext would replace
            // phantom's global default stream under every existing allocation.
            PhantomSecretKey sparse_sk(ctx.context());
            sparse_sk.sparsify_to_hamming_weight(ctx.context(), kSseHammingWeight);
            k.sse_to_sparse = sparse_sk.create_kswitch_key_from(ctx.context(), ctx.secret_key());
            k.sse_to_sparse.restrict_to_lowest_level(ctx.context());
            k.sse_to_dense = ctx.secret_key().create_kswitch_key_from(ctx.context(), sparse_sk);
        }
        k.sse = true;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "[sse] keys: main secret HW " << kSseMainHammingWeight << ", bootstrap modulus raise under a sparse secret (HW " << kSseHammingWeight << "); "
                  << (k.sse_to_sparse.device_bytes() + k.sse_to_dense.device_bytes()) / 1048576.0
                  << " MiB, " << ms << " ms" << std::endl;
    }
    return k;
}

// ---------------------------------------------------------------------------
// Bts lifecycle
// ---------------------------------------------------------------------------

Bts::Bts(CkksContext& ctx, const BtsParams& p) : impl_(std::make_unique<Impl>()) {
    // The Bootstrapper recipe:
    //   1. Bind the keys: loaded into ctx (server; required there), else
    //      generated from ctx's secret key (client-role tests and harness).
    //   2. Build CKKSEvaluator pointing at ctx + relin + galois. It gets no
    //      public or secret key: bootstrapping needs neither.
    //   3. Construct Bootstrapper with tuning params + evaluator pointer.
    //   4. prepare_mod_polynomial — generate minimax sine/cos coefficients.
    //   5. Compute the rotation step set the linear transforms need.
    //   6. slot_vec.push_back(logn) — tell bootstrapper how the slots are packed.
    //   7. generate_LT_coefficient_3 — precompute linear-transform coefficients.
    //   8. SSE: install the two switching keys.

    PhantomRelinKey& rlk = ctx.relin_key();
    impl_->ctx = &ctx;

    const PhantomRelinKey* to_sparse = nullptr;
    const PhantomRelinKey* to_dense  = nullptr;
    if (PhantomGaloisKey* loaded = ctx.loaded_galois_key()) {
        impl_->galois = loaded;
        if (sse_enabled()) {
            to_sparse = ctx.sse_to_sparse_key();
            to_dense  = ctx.sse_to_dense_key();
            if (!to_sparse || !to_dense)
                throw std::runtime_error("obelisk::Bts: OBELISK_SSE is on but the sparse-secret "
                                         "switching keys were not loaded (load_eval_keys with kSse)");
        }
        std::cout << "[bts-keys] " << ctx.context().key_galois_tool_->galois_elts().size()
                  << " Galois keys loaded from the client's key files" << std::endl;
    } else {
        if (ctx.is_server())
            throw std::runtime_error("obelisk::Bts: no evaluation keys loaded in a server-role "
                                     "process (CkksContext::load_eval_keys)");
        impl_->owned = generate_keys(ctx);
        impl_->galois = &impl_->owned.galois;
        if (impl_->owned.sse) {
            to_sparse = &impl_->owned.sse_to_sparse;
            to_dense  = &impl_->owned.sse_to_dense;
        }
    }

    impl_->ckks_eval = std::make_unique<fhe_mp_cnn::CKKSEvaluator>(
        &ctx.context(), /*public key=*/nullptr, /*secret key=*/nullptr, &ctx.encoder(),
        &rlk, impl_->galois,
        ctx.params().scale);

    impl_->bootstrapper = std::make_unique<Bootstrapper>(
        p.loge, p.logn, p.logNh, p.total_level, ctx.params().scale,
        p.boundary_K, p.sin_cos_deg, p.scale_factor, p.inverse_deg,
        impl_->ckks_eval.get());

    impl_->bootstrapper->prepare_mod_polynomial();

    std::vector<int> gal_steps;
    gal_steps.push_back(0);
    for (long i = 0; i < p.logNh; ++i) gal_steps.push_back(1 << i);
    impl_->bootstrapper->addLeftRotKeys_Linear_to_vector_3(gal_steps);

    impl_->bootstrapper->slot_vec.push_back(p.logn);
    impl_->bootstrapper->generate_LT_coefficient_3();

    if (to_sparse) {
        bootstrapper_set_sse_keys(to_sparse, to_dense);
        impl_->sse_on = true;
        std::cout << "[sse] on: main secret HW " << kSseMainHammingWeight << ", bootstrap modulus raise under a sparse secret (HW " << kSseHammingWeight << "); "
                  << "switching keys " << (to_sparse->device_bytes() + to_dense->device_bytes()) / 1048576.0
                  << " MiB" << std::endl;
    }
}

Bts::~Bts()                              = default;
Bts::Bts(Bts&&) noexcept                 = default;
Bts& Bts::operator=(Bts&&) noexcept      = default;

// ---------------------------------------------------------------------------
// apply
// ---------------------------------------------------------------------------

PhantomGaloisKey& Bts::galois_keys() {
    if (!impl_) {
        throw std::runtime_error("obelisk::Bts::galois_keys called on a moved-from instance");
    }
    return *impl_->galois;
}


// ── Boot census (measurement-only; OBELISK_BOOT_CENSUS=1) — see bts.cuh. ────
// Accumulates count + device-synced latency of every single-ct bootstrap,
// attributed to the region tag set by bts_census_tag(). Fully inert (no
// sync/timing/output) when unset.
namespace {
struct BootCensus {
    struct Row { double secs = 0; long n = 0; };
    bool        enabled = false;
    std::string tag     = "other";
    std::vector<std::pair<std::string, Row>> rows;
    BootCensus() {
        const char* v = std::getenv("OBELISK_BOOT_CENSUS");
        enabled = v && *v && std::string(v) != "0";
    }
    Row& row_for(const std::string& t) {
        for (auto& kv : rows) if (kv.first == t) return kv.second;
        rows.emplace_back(t, Row{});
        return rows.back().second;
    }
    ~BootCensus() {
        if (!enabled) return;
        std::cout << "\n[boot-census] single-ct bootstraps by region (device-synced)\n";
        for (const auto& kv : rows) {
            const Row& r = kv.second;
            std::cout << "[boot-census] tag=" << kv.first
                      << " boots=" << r.n
                      << " total_s=" << r.secs
                      << " per_boot_s=" << (r.n ? r.secs / r.n : 0.0) << "\n";
        }
        std::cout << std::flush;
    }
};
inline BootCensus& census() { static BootCensus c; return c; }
}  // namespace

void bts_census_tag(const char* tag) {
    BootCensus& c = census();
    if (!c.enabled) return;              // inert unless OBELISK_BOOT_CENSUS=1
    c.tag = (tag && *tag) ? tag : "other";
}

PhantomCiphertext Bts::apply(const PhantomCiphertext& ct) {
    if (!impl_ || !impl_->bootstrapper) {
        throw std::runtime_error("obelisk::Bts::apply called on a moved-from instance");
    }
    // Diagnostic-only BTS call counter (env OBELISK_BTS_COUNT=1). Each apply() is
    // a SINGLE-ct (partial) bootstrap — there is no full-tensor bootstrap on this
    // path; counting verifies how many partial BTS a path performs.
    if (std::getenv("OBELISK_BTS_COUNT")) {
        static std::size_t n = 0;
        ++n;
        std::cerr << "[bts-count] apply #" << n
                  << "  (single-ct, L_in=" << ct.coeff_modulus_size() << ")\n";
    }
    // Diagnostic-only precision probe (env OBELISK_BTS_PRECISION=<file>). Needs the
    // client secret key, so it works only in a client-role test harness process;
    // in a server-role process secret_key() aborts with a message.
    // Decrypts the input (complex slots: a paired boot carries two real messages
    // as real and imaginary parts) and appends one line per bootstrap after it runs.
    std::vector<std::complex<double>> probe_in;
    const char* probe_path = std::getenv("OBELISK_BTS_PRECISION");
    auto probe_decode = [&](const PhantomCiphertext& c) {
        CkksContext& cx = *impl_->ctx;
        PhantomPlaintext pt;
        cx.secret_key().decrypt(cx.context(), c, pt);
        std::vector<std::complex<double>> v;
        cx.encoder().decode(cx.context(), pt, v);
        return v;
    };
    if (probe_path && *probe_path && impl_->ctx) probe_in = probe_decode(ct);

    PhantomCiphertext out;
    // fhe-mp-cnn's bootstrap_3 signature: (out, in). `in` const-correctness
    // is loose in the vendored code; we const_cast at the boundary rather
    // than ripple const into our public API.
    // Raise the key-switch census BTS scope for the whole bootstrap_3 body so
    // its rotations land in the BTS bucket (no-op unless OBELISK_KS_CENSUS set).
    KsBtsScope ks_scope;
    BootCensus& bc = census();
    if (!bc.enabled) {          // default path — no sync, no timing
        impl_->bootstrapper->bootstrap_3(out, const_cast<PhantomCiphertext&>(ct));
    } else {                    // OBELISK_BOOT_CENSUS=1: same computation, timed
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        impl_->bootstrapper->bootstrap_3(out, const_cast<PhantomCiphertext&>(ct));
        cudaDeviceSynchronize();
        BootCensus::Row& r = bc.row_for(bc.tag);
        r.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        r.n += 1;
    }

    if (!probe_in.empty()) {
        // Per bootstrap: largest input part (real, imaginary), error of the real and
        // the imaginary part (max, rms), slots whose error exceeds 1e-3 and 1e-2, the
        // slots of the largest real and imaginary errors and the second-largest
        // imaginary error.
        const auto o = probe_decode(out);
        const std::size_t n = std::min(o.size(), probe_in.size());
        double in_re = 0, in_im = 0, mx_re = 0, mx_im = 0, ss_re = 0, ss_im = 0, mx2_im = 0;
        std::size_t over3 = 0, over2 = 0, at_re = 0, at_im = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double er = std::abs(o[i].real() - probe_in[i].real());
            const double ei = std::abs(o[i].imag() - probe_in[i].imag());
            in_re = std::max(in_re, std::abs(probe_in[i].real()));
            in_im = std::max(in_im, std::abs(probe_in[i].imag()));
            if (er > mx_re) { mx_re = er; at_re = i; }
            if (ei > mx_im) { mx2_im = mx_im; mx_im = ei; at_im = i; }
            else if (ei > mx2_im) mx2_im = ei;
            ss_re += er * er;            ss_im += ei * ei;
            const double e = std::max(er, ei);
            over3 += e > 1e-3; over2 += e > 1e-2;
        }
        static std::size_t call = 0;
        std::ofstream f(probe_path, std::ios::app);
        f << ++call << ' ' << ct.coeff_modulus_size() << ' ' << n << ' '
          << in_re << ' ' << in_im << ' ' << mx_re << ' ' << std::sqrt(ss_re / n) << ' '
          << mx_im << ' ' << std::sqrt(ss_im / n) << ' ' << over3 << ' ' << over2 << ' '
          << at_re << ' ' << at_im << ' ' << mx2_im << '\n';
    }
    return out;
}

}  // namespace obelisk

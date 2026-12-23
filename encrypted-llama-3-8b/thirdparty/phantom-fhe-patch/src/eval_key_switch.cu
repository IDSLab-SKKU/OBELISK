#include "evaluate.cuh"
#include "ntt.cuh"
#include "polymath.cuh"
#include "rns.cuh"
#include "rns_bconv.cuh"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using namespace phantom;
using namespace phantom::util;
using namespace phantom::arith;

// ---------------------------------------------------------------------------
// OBELISK single-key-switch sub-step census (env OBELISK_KS_SUBSTEP).
//
// Decomposes the internal cost of ONE hybrid key-switch. Every keyswitch_inplace
// (from relinearize_inplace + apply_galois_inplace, including the bootstrap
// rotations that reach here via apply_galois_inplace) runs the same four GPU
// phases serially on its stream:
//   0 modup     — rns_tool.modup  (RNS-decompose c2 into beta digits, iNTT +
//                 base-conversion + NTT up to the extended Ql∪P basis)
//   1 innerprod — key_switch_inner_prod (beta digits · evk, pointwise MAD)
//   2 moddown   — moddown_from_NTT ×2 (scale the two output polys back Ql∪P→Ql:
//                 iNTT of the P part + base-conversion + NTT + subtract + ×P^-1)
//   3 addct     — add_to_ct_kernel ×2 (accumulate into the ciphertext)
// Summed over every switch in the layer, the four buckets give the average
// composition of a single key-switch. A rotating CUDA-event pool (drain on wrap)
// bounds memory and adds no host stall — a slot is re-read only kPool ops later,
// long after its stop event completed. Fully inert (deploy path byte-identical)
// unless OBELISK_KS_SUBSTEP is set: the four phase brackets compile to a single
// predicated bool test each. Independent of the OBELISK_KS_CENSUS pool in
// evaluate.cu (separate events, so the two censuses may run together).
// ---------------------------------------------------------------------------
namespace {
enum { SUB_MODUP = 0, SUB_INNERPROD, SUB_MODDOWN, SUB_ADDCT, SUB_N };

struct SubTimer {
    static constexpr int kMaxCat = 4;
    bool enabled = false;
    int pool = 0;
    std::vector<cudaEvent_t> ev_start, ev_stop;
    std::vector<char> valid;
    std::vector<signed char> slot_cat;
    int idx = 0;
    double t_ms[kMaxCat];
    unsigned long long n[kMaxCat];
    void init(bool en, int poolsz) {
        enabled = en; pool = poolsz;
        for (int i = 0; i < kMaxCat; ++i) { t_ms[i] = 0.0; n[i] = 0; }
        if (!enabled) return;
        ev_start.resize(pool); ev_stop.resize(pool);
        valid.assign(pool, 0); slot_cat.assign(pool, 0);
        for (int i = 0; i < pool; ++i) { cudaEventCreate(&ev_start[i]); cudaEventCreate(&ev_stop[i]); }
    }
    inline void drain_slot(int i) {
        float ms = 0.0f;
        cudaError_t e = cudaEventElapsedTime(&ms, ev_start[i], ev_stop[i]);
        if (e == cudaErrorNotReady) {
            cudaEventSynchronize(ev_stop[i]);
            cudaEventElapsedTime(&ms, ev_start[i], ev_stop[i]);
        }
        int c = slot_cat[i];
        t_ms[c] += ms; ++n[c];
        valid[i] = 0;
    }
    inline void begin(int cat, cudaStream_t s) {
        if (valid[idx]) drain_slot(idx);
        slot_cat[idx] = static_cast<signed char>(cat);
        cudaEventRecord(ev_start[idx], s);
    }
    inline void end(cudaStream_t s) {
        cudaEventRecord(ev_stop[idx], s);
        valid[idx] = 1;
        idx = (idx + 1) % pool;
    }
    void drain_all() {
        if (!enabled) return;
        for (int i = 0; i < pool; ++i) if (valid[i]) drain_slot(i);
    }
    void reset() {
        for (std::size_t i = 0; i < valid.size(); ++i) valid[i] = 0;
        idx = 0;
        for (int i = 0; i < kMaxCat; ++i) { t_ms[i] = 0.0; n[i] = 0; }
    }
};
SubTimer &sub_census() {
    static SubTimer t;
    static bool init = false;
    if (!init) {
        const char *v = std::getenv("OBELISK_KS_SUBSTEP");
        t.init(v && v[0] && std::string(v) != "0", 16384);
        init = true;
    }
    return t;
}
// RAII bracket for one phase (flat: the four phases are sequential on the stream).
struct SubScope {
    cudaStream_t s; bool on;
    SubScope(int cat, cudaStream_t st) : s(st), on(sub_census().enabled) {
        if (on) sub_census().begin(cat, s);
    }
    ~SubScope() { if (on) sub_census().end(s); }
};
}  // namespace

#define OBK_EXPORT __attribute__((visibility("default")))
extern "C" OBK_EXPORT int  obelisk_kssub_enabled() { return sub_census().enabled ? 1 : 0; }
extern "C" OBK_EXPORT void obelisk_kssub_reset()   { sub_census().reset(); }
extern "C" OBK_EXPORT int  obelisk_kssub_n()       { return SUB_N; }
extern "C" OBK_EXPORT double obelisk_kssub_ms(int cat) {
    sub_census().drain_all();
    return (cat >= 0 && cat < SUB_N) ? sub_census().t_ms[cat] : 0.0;
}
extern "C" OBK_EXPORT unsigned long long obelisk_kssub_count(int cat) {
    sub_census().drain_all();
    return (cat >= 0 && cat < SUB_N) ? sub_census().n[cat] : 0ULL;
}

// ---------------------------------------------------------------------------
// OBELISK per-key-switch LEVEL census (env OBELISK_KS_LEVEL_DUMP). Records, for
// every keyswitch_inplace call, the ciphertext's current Q-limb count and the
// switch kind (relin vs galois). Dumped as CSV (kind,limbs,count) at exit;
// fully inert when unset (deploy path unchanged).
// ---------------------------------------------------------------------------
namespace {
struct ObeliskKsLevelTrace {
    std::map<std::pair<int, int>, unsigned long long> counts;  // (is_relin, limbs) -> n
    std::mutex mu;
    const char *path = nullptr; bool enabled = false;
    ObeliskKsLevelTrace() { path = std::getenv("OBELISK_KS_LEVEL_DUMP"); enabled = path && path[0]; }
    void record(bool is_relin, int limbs) {
        if (!enabled) return;
        std::lock_guard<std::mutex> g(mu);
        ++counts[{is_relin ? 1 : 0, limbs}];
    }
    ~ObeliskKsLevelTrace() {
        if (!enabled || !path) return;
        FILE *f = std::fopen(path, "w"); if (!f) return;
        std::fprintf(f, "kind,limbs,count\n");
        for (auto &kv : counts)
            std::fprintf(f, "%s,%d,%llu\n", kv.first.first ? "relin" : "galois",
                         kv.first.second, kv.second);
        std::fclose(f);
    }
};
ObeliskKsLevelTrace &obelisk_ks_level_trace() { static ObeliskKsLevelTrace t; return t; }
}  // namespace

__global__ void key_switch_inner_prod_c2_and_evk(uint64_t *dst, const uint64_t *c2, const uint64_t *const *evks,
                                                 const DModulus *modulus, size_t n, size_t size_QP, size_t size_QP_n,
                                                 size_t size_QlP, size_t size_QlP_n, size_t size_Q, size_t size_Ql,
                                                 size_t beta, size_t reduction_threshold) {
    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < size_QlP_n; tid += blockDim.x * gridDim.x) {
        size_t nid = tid / n;
        size_t twr = (nid >= size_Ql ? size_Q + (nid - size_Ql) : nid);
        // base_rns = {q0, q1, ..., qj, p}
        DModulus mod = modulus[twr];
        uint64_t evk_id = (tid % n) + twr * n;
        uint64_t c2_id = (tid % n) + nid * n;

        uint128_t prod0, prod1;
        uint128_t acc0, acc1;

        // ct^x = ( <RNS-Decomp(c*_2), evk_b> , <RNS-Decomp(c*_2), evk_a>
        // evk[key_index][rns]
        //
        // RNS-Decomp(c*_2)[key_index + rns_indx * twr] =
        //           ( {c*_2 mod q0, c*_2 mod q1, ..., c*_2 mod qj} mod q0,
        //             {c*_2 mod q0, c*_2 mod q1, ..., c*_2 mod qj} mod q1,
        //             ...
        //             {c*_2 mod q0, c*_2 mod q1, ..., c*_2 mod qj} mod qj,
        //             {c*_2 mod q0, c*_2 mod q1, ..., c*_2 mod qj} mod p, )
        //
        // decomp_mod_size = number of evks

        // evk[0]_a
        acc0 = multiply_uint64_uint64(c2[c2_id], evks[0][evk_id]);
        // evk[0]_b
        acc1 = multiply_uint64_uint64(c2[c2_id], evks[0][evk_id + size_QP_n]);

        for (uint64_t i = 1; i < beta; i++) {
            if (i && reduction_threshold == 0) {
                acc0.lo = barrett_reduce_uint128_uint64(acc0, mod.value(), mod.const_ratio());
                acc0.hi = 0;

                acc1.lo = barrett_reduce_uint128_uint64(acc1, mod.value(), mod.const_ratio());
                acc1.hi = 0;
            }

            prod0 = multiply_uint64_uint64(c2[c2_id + i * size_QlP_n], evks[i][evk_id]);
            add_uint128_uint128(acc0, prod0, acc0);

            prod1 = multiply_uint64_uint64(c2[c2_id + i * size_QlP_n], evks[i][evk_id + size_QP_n]);
            add_uint128_uint128(acc1, prod1, acc1);
        }

        uint64_t res0 = barrett_reduce_uint128_uint64(acc0, mod.value(), mod.const_ratio());
        dst[tid] = res0;

        uint64_t res1 = barrett_reduce_uint128_uint64(acc1, mod.value(), mod.const_ratio());
        dst[tid + size_QlP_n] = res1;
    }
}

void
key_switch_inner_prod(uint64_t *p_cx, const uint64_t *p_t_mod_up, const uint64_t *const *rlk, const DRNSTool &rns_tool,
                      const DModulus *modulus_QP, size_t reduction_threshold, const cudaStream_t &stream) {

    const size_t size_QP = rns_tool.size_QP();
    const size_t size_P = rns_tool.size_P();
    const size_t size_Q = size_QP - size_P;

    const size_t size_Ql = rns_tool.base_Ql().size();
    const size_t size_QlP = size_Ql + size_P;

    const size_t n = rns_tool.n();
    const auto size_QP_n = size_QP * n;
    const auto size_QlP_n = size_QlP * n;

    const size_t beta = rns_tool.v_base_part_Ql_to_compl_part_QlP_conv().size();

    key_switch_inner_prod_c2_and_evk<<<size_QlP_n / blockDimGlb.x, blockDimGlb, 0, stream>>>(
            p_cx, p_t_mod_up, rlk, modulus_QP, n, size_QP, size_QP_n, size_QlP, size_QlP_n, size_Q, size_Ql, beta,
            reduction_threshold);
}

// cks refers to cipher to be key-switched
void keyswitch_inplace(const PhantomContext &context, PhantomCiphertext &encrypted, uint64_t *c2,
                       const PhantomRelinKey &relin_keys, bool is_relin, const cudaStream_t &stream) {
    const auto &s = stream;

    obelisk_ks_level_trace().record(
        is_relin,
        static_cast<int>(context.get_context_data(encrypted.chain_index()).parms().coeff_modulus().size()));

    // Extract encryption parameters.
    auto &key_context_data = context.get_context_data(0);
    auto &key_parms = key_context_data.parms();
    auto scheme = key_parms.scheme();
    auto n = key_parms.poly_modulus_degree();
    auto mul_tech = key_parms.mul_tech();
    auto &key_modulus = key_parms.coeff_modulus();
    size_t size_P = key_parms.special_modulus_size();
    size_t size_QP = key_modulus.size();

    // HPS and HPSOverQ does not drop modulus
    uint32_t levelsDropped;

    if (scheme == scheme_type::bfv) {
        levelsDropped = 0;
        if (mul_tech == mul_tech_type::hps_overq_leveled) {
            size_t depth = encrypted.GetNoiseScaleDeg();
            bool isKeySwitch = !is_relin;
            bool is_Asymmetric = encrypted.is_asymmetric();
            size_t levels = depth - 1;
            auto dcrtBits = static_cast<double>(context.get_context_data(1).gpu_rns_tool().qMSB());

            // how many levels to drop
            levelsDropped = FindLevelsToDrop(context, levels, dcrtBits, isKeySwitch, is_Asymmetric);
        }
    } else if (scheme == scheme_type::bgv || scheme == scheme_type::ckks) {
        levelsDropped = encrypted.chain_index() - 1;
    } else {
        throw invalid_argument("unsupported scheme in keyswitch_inplace");
    }

    auto &rns_tool = context.get_context_data(1 + levelsDropped).gpu_rns_tool();

    auto modulus_QP = context.gpu_rns_tables().modulus();

    size_t size_Ql = rns_tool.base_Ql().size();
    size_t size_Q = size_QP - size_P;
    size_t size_QlP = size_Ql + size_P;

    auto size_Ql_n = size_Ql * n;
    // auto size_QP_n = size_QP * n;
    auto size_QlP_n = size_QlP * n;

    if (mul_tech == mul_tech_type::hps_overq_leveled && levelsDropped) {
        auto t_cks = phantom::util::make_cuda_auto_ptr<uint64_t>(size_Q * n, s);
        cudaMemcpyAsync(t_cks.get(), c2, size_Q * n * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, s);
        rns_tool.scaleAndRound_HPS_Q_Ql(c2, t_cks.get(), s);
    }

    // mod up
    size_t beta = rns_tool.v_base_part_Ql_to_compl_part_QlP_conv().size();
    auto t_mod_up = make_cuda_auto_ptr<uint64_t>(beta * size_QlP_n, s);
    {
        SubScope _sub(SUB_MODUP, s);
        rns_tool.modup(t_mod_up.get(), c2, context.gpu_rns_tables(), scheme, s);
    }

    // key switch
    auto cx = make_cuda_auto_ptr<uint64_t>(2 * size_QlP_n, s);
    auto reduction_threshold =
            (1 << (bits_per_uint64 - static_cast<uint64_t>(log2(key_modulus.front().value())) - 1)) - 1;
    {
        SubScope _sub(SUB_INNERPROD, s);
        key_switch_inner_prod(cx.get(), t_mod_up.get(), relin_keys.public_keys_ptr(), rns_tool, modulus_QP,
                              reduction_threshold, s);
    }

    // mod down
    {
        SubScope _sub(SUB_MODDOWN, s);
        for (size_t i = 0; i < 2; i++) {
            auto cx_i = cx.get() + i * size_QlP_n;
            rns_tool.moddown_from_NTT(cx_i, cx_i, context.gpu_rns_tables(), scheme, s);
        }
    }

    {
        SubScope _sub(SUB_ADDCT, s);
        for (size_t i = 0; i < 2; i++) {
            auto cx_i = cx.get() + i * size_QlP_n;

            if (mul_tech == mul_tech_type::hps_overq_leveled && levelsDropped) {
                auto ct_i = encrypted.data() + i * size_Q * n;
                auto t_cx = make_cuda_auto_ptr<uint64_t>(size_Q * n, s);
                rns_tool.ExpandCRTBasis_Ql_Q(t_cx.get(), cx_i, s);
                add_to_ct_kernel<<<(size_Q * n) / blockDimGlb.x, blockDimGlb, 0, s>>>(
                        ct_i, t_cx.get(), rns_tool.base_Q().base(), n, size_Q);
            } else {
                auto ct_i = encrypted.data() + i * size_Ql_n;
                add_to_ct_kernel<<<size_Ql_n / blockDimGlb.x, blockDimGlb, 0, s>>>(
                        ct_i, cx_i, rns_tool.base_Ql().base(), n, size_Ql);
            }
        }
    }
}

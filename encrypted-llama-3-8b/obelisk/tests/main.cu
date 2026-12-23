// OBELISK API playground.
//
// Building blocks (1_blocks/):
//   ./build/bin/obelisk --bts                # BTS round-trip
//   ./build/bin/obelisk --flb-range-probe    # plain vs paired BTS at large slot magnitude (FLB diagnosis)
//   ./build/bin/obelisk --input-pipeline     # encrypt/decrypt round-trip on BERT embedding
//   ./build/bin/obelisk --matmul-ptct        # Pt-Ct matmul primitive (Q/K/V proj at full shape)
//   ./build/bin/obelisk --softmax            # per-head row-wise softmax (end-to-end with QKT)
//   ./build/bin/obelisk --bert-ln1   # BERT LN1 (no u_i BTS) accuracy gate
//   ./build/bin/obelisk --bert-ln2   # BERT LN2 (with u_i BTS) accuracy gate
//   ./build/bin/obelisk --ln2-wide-highvar   # WIDE LN2 (Cheb-init invsqrt) on real L9 high-var data
//   ./build/bin/obelisk --gelu               # FFN intermediate GELU (poly approx) accuracy gate
//   ./build/bin/obelisk --tanh               # cls_head tanh (poly) accuracy gate — HE vs double-precision poly
//   ./build/bin/obelisk --bias-add           # broadcast plaintext bias add (CPMM follow-up)
//
// Attention pipeline stages (2_pipeline/attention/):
//   ./build/bin/obelisk --qkv-projection         # X · W_{Q,K,V} (no bias)
//   ./build/bin/obelisk --qkt                    # per-head Q·K^T anti-diagonal logits
//   ./build/bin/obelisk --sm-v                   # per-head Softmax × V → col-packed AttnOut
//   ./build/bin/obelisk --self-output-projection # AttnOut · W_O (no bias)
//
// FFN pipeline stages (2_pipeline/ffn/):
//   ./build/bin/obelisk --ffn-intermediate       # LN1_out · W_inter (no bias)
//   ./build/bin/obelisk --ffn-intermediate-5ds   # chain validation (5 datasets, LN1.ctbin → Y_inter.ctbin at L=14→L=13)
//   ./build/bin/obelisk --ffn-gelu-5ds           # chain validation (5 datasets, Y_inter.ctbin → GELU_out.ctbin at L=13→L=3)
//   ./build/bin/obelisk --ffn-final-5ds         # chain validation (5 datasets, GELU_out.ctbin → Y_outer.ctbin at L=3→L=2)
//   ./build/bin/obelisk --ffn-final             # GELU(Inter) · W_outer (no bias)
//   ./build/bin/obelisk --ffn-layernorm2        # ResFFN (L=2) → LayerNorm2 (u_i-BTS) vs LN2_out.npy
//
// Full encoder layer (2_pipeline/single_layer/):
//   ./build/bin/obelisk --single-layer          # end-to-end vs LN2_out.npy (Phase 1 milestone)
//   ./build/bin/obelisk --single-layer-5ds       # end-to-end over 5 GLUE datasets (~1 h)
//
// 12-layer HE cascade (3_models/bert/):
//   ./build/bin/obelisk --bert-keygen --task t       # generate + persist sk once
//   ./build/bin/obelisk --bert-step i --task t       # run layer i (ciphertext cascade)
//   ./build/bin/obelisk --bert-decrypt-layer i --task t  # decrypt saved layer-i ct → .npy
//   ./build/bin/obelisk --bert-head --task t             # layer11 ct → logit ct (pooler+tanh+classifier, all-HE)
//   ./build/bin/obelisk --bert-decrypt-logits --task t   # logit ct → head_logits_he.npy
//   ./build/bin/obelisk --cls-head --task t              # composite gate: re-encrypt REAL
//                                                        # layer11_he_n.npy → HE head vs plain
//                                                        # poly/exact refs (dual criteria; default rte)
//   (bert actions construct one CkksContext each — one bert action per invocation)
//
// Exit 0 if all selected checks PASS, else 1.

#include "he_softmax_stage.cuh"
#include "he_ln2_stage.cuh"
#include "he_bts_stage.cuh"
#include "bias_add_check.cuh"
#include "bts_check.cuh"
#include "single_layer_check.cuh"
#include "bert_check.cuh"
#include "fused_layer_check.cuh"
#include "encrypt_inputs.cuh"
#include "ffn_gelu_check.cuh"
#include "ffn_intermediate_check.cuh"
#include "ffn_final_check.cuh"
#include "ffn_residual_addition_check.cuh"
#include "ffn_layernorm2_check.cuh"
#include "gelu_check.cuh"
#include "tanh_check.cuh"
#include "input_pipeline_check.cuh"
#include "bert_ln1_check.cuh"
#include "bert_ln2_check.cuh"
#include "bert_ln2_wide_check.cuh"
#include "ln_drain_ab_check.cuh"
#include "matmul_ptct_check.cuh"
#include "qkt_check.cuh"
#include "qkv_projection_check.cuh"
#include "self_output_projection_check.cuh"
#include "residual_addition_check.cuh"
#include "bts_attn_check.cuh"
#include "layernorm1_check.cuh"
#include "attention_full_check.cuh"
#include "sm_v_check.cuh"
#include "softmax_check.cuh"
#include "softmax_l13.cuh"   // he_inv_ceiling_sweep (--he-inv-sweep)

#include <string>
#include <string_view>
#include <vector>
#include <cstdlib>   // std::getenv / std::atol (he_inv sweep L override)

int main(int argc, char** argv) {
    bool ok = true;
    // First pass: collect --encrypt-inputs options that consume subsequent
    // tokens (--force, --datasets=a,b,c). Encrypt-inputs is a special action,
    // not a check, so it's handled outside the check-dispatch loop below.
    obelisk::EncryptInputsOptions ei_opts;
    bool do_encrypt_inputs = false;
    // --bert-step <i> --task <t> : one-layer HE CIPHERTEXT cascade checkpoint
    // runner. --bert-step / --bert-step-decrypted consume the following token
    // (the layer index); --task consumes the task name. Parsed in this first
    // pass (like --encrypt-inputs) rather than the check-dispatch loop below.
    //   --bert-keygen        : generate + persist the secret key (once).
    //   --bert-step i        : ciphertext-checkpoint cascade step (default).
    //   --bert-step-decrypted i : decrypt-npy fallback step.
    //   --ct-roundtrip-save / --ct-roundtrip-load : 2-process ct round-trip.
    bool do_bert_step = false;
    bool bert_step_decrypted = false;
    bool do_bert_ffn_sweep = false;
    bool do_bert_keygen = false;
    bool do_ct_rt_save = false;
    bool do_ct_rt_load = false;
    bool do_bert_decrypt_layer = false;
    bool do_bert_head = false;
    bool do_bert_decrypt_logits = false;
    bool do_cls_head = false;
    bool do_qkt_score = false;
    long bert_step_layer = -1;
    long bert_decrypt_layer_id = -1;
    long qkt_score_layer = -1;
    std::string bert_task = "sst2";
    bool bert_task_explicit = false;  // --cls-head defaults to rte, not sst2
    bool do_he_softmax_stage = false;
    long he_sm_layer = -1;
    std::string he_sm_in, he_sm_out;
    bool do_he_ln2_stage = false;
    long he_ln2_layer = -1;
    std::string he_ln2_out_n, he_ln2_out_a;
    bool do_he_bts_stage = false;
    std::vector<std::string_view> remaining;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        if (a == "--bert-step" && i + 1 < argc) {
            do_bert_step = true;
            bert_step_layer = std::stol(std::string(argv[++i]));
            continue;
        }
        if (a == "--bert-step-decrypted" && i + 1 < argc) {
            do_bert_step = true;
            bert_step_decrypted = true;
            bert_step_layer = std::stol(std::string(argv[++i]));
            continue;
        }
        if (a == "--bert-ffn-sweep")   { do_bert_ffn_sweep = true; continue; }
        if (a == "--bert-keygen")      { do_bert_keygen = true; continue; }
        if (a == "--ct-roundtrip-save") { do_ct_rt_save = true; continue; }
        if (a == "--ct-roundtrip-load") { do_ct_rt_load = true; continue; }
        if (a == "--bert-decrypt-layer" && i + 1 < argc) {
            do_bert_decrypt_layer = true;
            bert_decrypt_layer_id = std::stol(std::string(argv[++i]));
            continue;
        }
        if (a == "--qkt-score" && i + 1 < argc) {
            do_qkt_score = true;
            qkt_score_layer = std::stol(std::string(argv[++i]));
            continue;
        }
        if (a == "--bert-head") { do_bert_head = true; continue; }
        if (a == "--bert-decrypt-logits") { do_bert_decrypt_logits = true; continue; }
        if (a == "--cls-head") { do_cls_head = true; continue; }
        if (a == "--task" && i + 1 < argc) {
            bert_task = std::string(argv[++i]);
            bert_task_explicit = true;
            continue;
        }
        if (a == "--encrypt-inputs") { do_encrypt_inputs = true; continue; }
        if (do_encrypt_inputs && a == "--force") { ei_opts.force = true; continue; }
        if (do_encrypt_inputs && a.rfind("--datasets=", 0) == 0) {
            std::string list(a.substr(11));
            std::size_t i0 = 0;
            while (i0 < list.size()) {
                std::size_t j = list.find(',', i0);
                if (j == std::string::npos) j = list.size();
                if (j > i0) ei_opts.datasets.emplace_back(list.substr(i0, j - i0));
                i0 = j + 1;
            }
            continue;
        }
        if (a == "--he-softmax-stage" && i + 1 < argc) {
            do_he_softmax_stage = true;
            he_sm_layer = std::stol(std::string(argv[++i]));
            continue;
        }
        if (a == "--he-ln2-stage" && i + 1 < argc) {
            do_he_ln2_stage = true;
            he_ln2_layer = std::stol(std::string(argv[++i]));
            continue;
        }
        if (a == "--in" && i + 1 < argc)  { he_sm_in  = std::string(argv[++i]); continue; }
        if (a == "--out" && i + 1 < argc) { he_sm_out = std::string(argv[++i]); continue; }
        if (a == "--out-n" && i + 1 < argc) { he_ln2_out_n = std::string(argv[++i]); continue; }
        if (a == "--out-a" && i + 1 < argc) { he_ln2_out_a = std::string(argv[++i]); continue; }
        if (a == "--he-bts-stage") { do_he_bts_stage = true; continue; }
        remaining.push_back(a);
    }

    // phantom supports ONE CkksContext per process — reject combining more
    // than one of the head-related actions, before running any of them.
    {
        const int head_action_count = (do_bert_head ? 1 : 0) +
                                       (do_bert_decrypt_logits ? 1 : 0) +
                                       (do_cls_head ? 1 : 0);
        if (head_action_count > 1) {
            std::cerr << "head actions each construct a CkksContext (one per "
                         "process); run them as separate invocations\n";
            return 1;
        }
    }

    if (do_encrypt_inputs) {
        ok &= obelisk::run_encrypt_inputs(ei_opts);
    }

    if (do_bert_keygen) {
        ok &= obelisk::run_bert_keygen(bert_task);
    }
    if (do_bert_ffn_sweep) {
        ok &= obelisk::run_bert_ffn_sweep(bert_task);
    }
    if (do_ct_rt_save) {
        ok &= obelisk::run_ct_roundtrip_save(bert_task);
    }
    if (do_ct_rt_load) {
        ok &= obelisk::run_ct_roundtrip_load(bert_task);
    }
    if (do_bert_step) {
        const auto L = static_cast<std::size_t>(bert_step_layer);
        ok &= bert_step_decrypted ? obelisk::run_bert_step_decrypted(L, bert_task)
                                  : obelisk::run_bert_step(L, bert_task);
    }
    if (do_bert_decrypt_layer) {
        ok &= obelisk::run_bert_decrypt_layer(
            static_cast<std::size_t>(bert_decrypt_layer_id), bert_task);
    }
    if (do_qkt_score) {
        ok &= obelisk::run_qkt_score(
            static_cast<std::size_t>(qkt_score_layer), bert_task);
    }
    if (do_bert_head) {
        ok &= obelisk::run_bert_head(bert_task);
    }
    if (do_bert_decrypt_logits) {
        ok &= obelisk::run_bert_decrypt_logits(bert_task);
    }
    if (do_cls_head) {
        // The fixture + tanh calibration are per-task; rte is the calibrated
        // default (bert_task's "sst2" default belongs to the cascade actions).
        // If combined with a cascade action, pass --task explicitly (their
        // defaults differ: sst2 vs rte).
        ok &= obelisk::run_cls_head_gate(bert_task_explicit ? bert_task : "rte");
    }
    if (do_he_softmax_stage) {
        if (he_sm_layer < 0 || he_sm_in.empty() || he_sm_out.empty()) {
            std::cerr << "--he-softmax-stage needs <layer> --task <t> --in <npy> --out <npy>\n";
            return 1;
        }
        return obelisk::run_he_softmax_stage(
                   static_cast<std::size_t>(he_sm_layer), bert_task,
                   he_sm_in, he_sm_out) ? 0 : 1;
    }
    if (do_he_ln2_stage) {
        if (he_ln2_layer < 0 || he_sm_in.empty() ||
            he_ln2_out_n.empty() || he_ln2_out_a.empty()) {
            std::cerr << "--he-ln2-stage needs <layer> --task <t> --in <npy> "
                         "--out-n <npy> --out-a <npy>\n";
            return 1;
        }
        return obelisk::run_he_ln2_stage(
                   static_cast<std::size_t>(he_ln2_layer), bert_task,
                   he_sm_in, he_ln2_out_n, he_ln2_out_a) ? 0 : 1;
    }
    if (do_he_bts_stage) {
        if (he_sm_in.empty() || he_sm_out.empty()) {
            std::cerr << "--he-bts-stage needs --in <npy> --out <npy>\n";
            return 1;
        }
        return obelisk::run_he_bts_stage(he_sm_in, he_sm_out) ? 0 : 1;
    }

    for (std::string_view a : remaining) {
        // client-side sanity
        if (a == "--ct-io-roundtrip") ok &= obelisk::run_ct_io_roundtrip_check();
        if (a == "--ct-io-ctct")      ok &= obelisk::run_ct_io_ctct_roundtrip_check();
        // 1_blocks/
        if (a == "--bts")                ok &= obelisk::run_bts_check();
        if (a == "--flb-range-probe")    ok &= obelisk::run_flb_range_probe();
        if (a == "--input-pipeline")     ok &= obelisk::run_input_pipeline_check();
        if (a == "--matmul-ptct")        ok &= obelisk::run_matmul_ptct_check();
        if (a == "--matmul-ablation")    ok &= obelisk::run_matmul_ablation();
        // he_inv input level L: default 7 (single-block path); the real cascade
        // enters at L=6. Env OBELISK_HE_INV_SWEEP_L=<n> to A/B (range-free study).
        auto he_inv_sweep_L = []() -> std::size_t {
            const char* e = std::getenv("OBELISK_HE_INV_SWEEP_L");
            const long v = e ? std::atol(e) : 7;
            return (v >= 2) ? static_cast<std::size_t>(v) : 7;
        };
        if (a == "--he-inv-sweep") {
            // he_inv ceiling sweep: σ ∈ [1e-4, 0.5], 32 log buckets, at the
            // L_in=13 he_inv input level (L=7). Epsilon = sm1 default (env
            // OBELISK_SM1_INV_EPSILON to A/B). Pinpoints the divergence ceiling.
            ok &= obelisk::blocks::softmax_l13::he_inv_ceiling_sweep(
                1e-4, 0.5, 32, /*he_inv_input_L=*/he_inv_sweep_L(), /*epsilon=*/-1.0);
        }
        if (a == "--he-inv-sweep-narrow") {
            // Faithful per-head ceiling: each "head" fills the ct with σ in a tight
            // ±1.5× band around a center, swept across [1e-6, 0.5]. Avoids the wide
            // ramp's BTS-boundary artifact (mixed-decade σ in one ct).
            ok &= obelisk::blocks::softmax_l13::he_inv_ceiling_sweep_narrow(
                1e-6, 0.5, 40, /*band_spread=*/1.5, /*he_inv_input_L=*/he_inv_sweep_L(),
                /*epsilon=*/-1.0);
        }
        if (a == "--softmax")            ok &= obelisk::run_softmax_check();
        if (a == "--softmax-5ds")        ok &= obelisk::run_softmax_check_5ds();
        if (a == "--softmax-l2-check")   ok &= obelisk::run_softmax_l2_check();
        if (a == "--sm2-realdata-check") ok &= obelisk::run_sm2_realdata_check();
        if (a == "--bert-ln1")   ok &= obelisk::run_bert_ln1_check();
        if (a == "--bert-ln2")   ok &= obelisk::run_bert_ln2_check();
        if (a == "--ln2-wide-highvar") ok &= obelisk::run_bert_ln2_wide_highvar_check();
        if (a == "--ln-drain-ab") ok &= obelisk::run_ln_drain_ab_check();
        if (a == "--gelu")               ok &= obelisk::run_gelu_check();
        if (a == "--tanh")               ok &= obelisk::run_tanh_check();
        if (a == "--bias-add")           ok &= obelisk::run_bias_add_check();
        // 2_pipeline/attention/
        if (a == "--qkv-projection")         ok &= obelisk::run_qkv_projection_check();
        if (a == "--qkt")                    ok &= obelisk::run_qkt_check();
        if (a == "--sm-v")                   ok &= obelisk::run_sm_v_check();
        if (a == "--sm-v-5ds")               ok &= obelisk::run_sm_v_check_5ds();
        if (a == "--self-output-projection") ok &= obelisk::run_self_output_projection_check();
        if (a == "--self-output-projection-5ds") ok &= obelisk::run_self_output_projection_check_5ds();
        if (a == "--residual-addition-5ds")  ok &= obelisk::run_residual_addition_check_5ds();
        if (a == "--bts-attn-5ds")           ok &= obelisk::run_bts_attn_check_5ds();
        if (a == "--layernorm1-5ds")         ok &= obelisk::run_layernorm1_check_5ds();
        if (a == "--attention-full-5ds")     ok &= obelisk::run_attention_full_check_5ds();
        // 2_pipeline/ffn/
        if (a == "--ffn-intermediate")       ok &= obelisk::run_ffn_intermediate_check();
        if (a == "--ffn-intermediate-5ds")   ok &= obelisk::run_ffn_intermediate_check_5ds();
        if (a == "--ffn-gelu-5ds")           ok &= obelisk::run_ffn_gelu_check_5ds();
        if (a == "--ffn-final-5ds")         ok &= obelisk::run_ffn_final_check_5ds();
        if (a == "--ffn-final")             ok &= obelisk::run_ffn_final_check();
        if (a == "--ffn-residual-5ds")      ok &= obelisk::run_ffn_residual_addition_check_5ds();
        if (a == "--ffn-layernorm2")        ok &= obelisk::run_ffn_layernorm2_check();
        if (a == "--ffn-layernorm2-5ds")    ok &= obelisk::run_ffn_layernorm2_check_5ds();
        // 2_pipeline/single_layer/
        if (a == "--single-layer")          ok &= obelisk::run_single_layer_check();
        if (a == "--single-layer-5ds")      ok &= obelisk::run_single_layer_check_5ds();
        // 3_models/bert/
        if (a == "--fused-layer")           ok &= obelisk::run_fused_layer_check();
        if (a == "--fused-chain")           ok &= obelisk::run_fused_chain_check();
        if (a == "--fused-peak")            ok &= obelisk::run_fused_chain_peak();
    }
    return ok ? 0 : 1;
}

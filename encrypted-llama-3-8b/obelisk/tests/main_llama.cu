// OBELISK LLaMA (Phase-3 decoder) check runner — ISOLATED from the BERT `obelisk`
// target so the finished BERT cascade stays reproducible. Mirrors main.cu's
// argv-dispatch structure but links only the LLaMA-side check libraries.
//
//   ./build/bin/obelisk_llama --rope    # 0_primitives/rope RoPE accuracy gate
//
// Future decoder blocks plug in here with one --flag + one link line each:
//   if (a == "--rmsnorm")        ok &= obelisk::run_rmsnorm_check();
//   if (a == "--silu")           ok &= obelisk::run_silu_check();
//   if (a == "--causal-softmax") ok &= obelisk::run_causal_softmax_check();
//
// Exit 0 iff all selected checks PASS, else 1.

#include "rope_check.cuh"
#include "silu_check.cuh"
#include "rmsnorm_check.cuh"
#include "causal_softmax_check.cuh"
#include "causal_attention_check.cuh"
#include "flb_l1_check.cuh"
#include "ffn_llama_check.cuh"
#include "decoder_layer_check.cuh"

#include <cstdlib>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    bool ok = true;
    bool ran = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        if (a == "--rope") { ok &= obelisk::run_rope_check(); ran = true; }
        if (a == "--silu") { ok &= obelisk::run_silu_check(); ran = true; }
        if (a == "--rmsnorm") { ok &= obelisk::run_rmsnorm_check(); ran = true; }
        if (a == "--causal-softmax") { ok &= obelisk::run_causal_softmax_check(); ran = true; }
        if (a == "--causal-attention") { ok &= obelisk::run_causal_attention_check(); ran = true; }
        if (a == "--flb-l1") { ok &= obelisk::run_flb_l1_check(); ran = true; }
        if (a == "--ffn-llama") { ok &= obelisk::run_ffn_llama_check(); ran = true; }
        if (a == "--decoder-layer") { ok &= obelisk::run_decoder_layer_check(); ran = true; }
        if (a == "--llama-cascade") {
            int k = 32;   // optional next arg = layer count (partial validation)
            if (i + 1 < argc) { long v = std::atol(argv[i+1]); if (v >= 1) { k = (int)v; ++i; } }
            ok &= obelisk::run_llama_cascade_check(k); ran = true;
        }
        if (a == "--llama-sst2") {
            int k = 32;   // optional next arg = layer count (partial de-risk)
            if (i + 1 < argc) { long v = std::atol(argv[i+1]); if (v >= 1) { k = (int)v; ++i; } }
            ok &= obelisk::run_llama_sst2_check(k); ran = true;
        }
        if (a == "--llama-ckpt-smoke-save") { ok &= obelisk::run_llama_ckpt_smoke(false); ran = true; }
        if (a == "--llama-ckpt-smoke-load") { ok &= obelisk::run_llama_ckpt_smoke(true);  ran = true; }
        if (a == "--llama-ckpt-inspect")    { ok &= obelisk::run_llama_ckpt_inspect();    ran = true; }
    }
    if (!ran) {
        std::cerr << "usage: obelisk_llama --rope | --silu | --rmsnorm | "
                     "--causal-softmax | --causal-attention | --flb-l1 | "
                     "--ffn-llama | --decoder-layer | --llama-cascade [n_layers] | "
                     "--llama-sst2 [n_layers] | --llama-ckpt-smoke-{save,load}\n";
        return 1;
    }
    std::cout << "[obelisk_llama] " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

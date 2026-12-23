#pragma once

// DecoderShapeConfig — GQA-capable attention shape for the LLaMA decoder
// pipeline. AttentionConfig{num_heads, head_dim} cannot express grouped-query
// attention (num_kv_heads < num_heads), so causal_attention carries its own
// shape struct in this NEW header. 1_blocks/_common/attention_config.cuh is
// NOT touched (one-block-per-variant; the BERT blocks keep AttentionConfig).
//

#include <cstddef>

namespace obelisk::pipeline {

struct DecoderShapeConfig {
    std::size_t num_heads    = 0;   // NH  — query heads
    std::size_t num_kv_heads = 0;   // NKV — key/value heads (NH % NKV == 0)
    std::size_t head_dim     = 0;   // HD

    std::size_t hidden()     const { return num_heads    * head_dim; }  // Q / stream width
    std::size_t kv_hidden()  const { return num_kv_heads * head_dim; }  // K, V width
    std::size_t group_size() const { return num_heads / num_kv_heads; } // query heads per kv head
    std::size_t kv_head_of(std::size_t h) const { return h / group_size(); }

    // LLaMA-3-8B (fixture / block-gate model): H=4096, NH=32, NKV=8, HD=128.
    static DecoderShapeConfig llama3_8b() { return DecoderShapeConfig{32, 8, 128}; }
};

}  // namespace obelisk::pipeline

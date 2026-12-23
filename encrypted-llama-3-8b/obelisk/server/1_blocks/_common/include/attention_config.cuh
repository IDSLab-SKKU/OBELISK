#pragma once

// Shape descriptor for multi-head attention. Shared by attention pipeline
// stages (e.g. 2_pipeline/attention/2_qkt, 2_pipeline/attention/4_sm_v).
//
// Lives under 1_blocks/_common/ — blocks depending on AttentionConfig pull
// it via the obelisk_block_common INTERFACE library, which is link-clean for
// both server-side blocks and pipelines.
//
// Convention: numerics here describe the *logical* attention shape only.
// Slot-level packing (batch × seq positions inside one ciphertext) is the
// responsibility of obelisk/client (see codec.cuh).

#include <cstddef>

namespace obelisk {

// Static attention shape. BERT-base: {num_heads = 12, head_dim = 64} → hidden = 768.
struct AttentionConfig {
    std::size_t num_heads;
    std::size_t head_dim;

    constexpr std::size_t hidden() const noexcept { return num_heads * head_dim; }
};

// BERT-base preset. Inline constexpr so callers can write
//   auto cfg = obelisk::bert_base_attention();
inline constexpr AttentionConfig bert_base_attention() noexcept {
    return AttentionConfig{12, 64};   // hidden = 768
}

}  // namespace obelisk

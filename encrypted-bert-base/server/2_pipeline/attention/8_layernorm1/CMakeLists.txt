# pipeline stage: attention/8_layernorm1 — BERT LayerNorm 1 (post-attention).
# Thin wrapper that calls the bert_ln_l16 block with LN1's (γ, β) weights.
# The block algorithm is the same for LN1 and LN2; only the weights differ.

add_library(pipeline_attention_layernorm1 STATIC
    src/layernorm1.cu
)

target_include_directories(pipeline_attention_layernorm1 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_layernorm1 PUBLIC
    obelisk_client
    block_bert_ln_l16
)

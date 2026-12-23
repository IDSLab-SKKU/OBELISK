# pipeline stage: ffn/5_layernorm2 — FFN sub-layer LayerNorm (Add & Norm).
# Thin wrapper over the bert_ln2_l2 block (L=2-entry, u_i-BTS). Mirror of
# attention/8_layernorm1 (which wraps bert_ln_l16 for the L=16-entry LN1).

add_library(pipeline_ffn_layernorm2 STATIC
    src/ffn_layernorm2.cu
)

target_include_directories(pipeline_ffn_layernorm2 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_ffn_layernorm2 PUBLIC
    obelisk_client
    block_bert_ln2_l2
)

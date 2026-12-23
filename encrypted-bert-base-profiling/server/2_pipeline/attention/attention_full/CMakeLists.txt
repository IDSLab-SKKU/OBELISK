# pipeline composer: attention/attention_full — runs the full self-attention
# sub-layer (stages 1..8) end-to-end on a single input.
#
# This is a thin orchestrator that calls each numbered stage in sequence.
# No new CKKS arithmetic lives here; the composer's job is just key/scale
# alignment between stages.

add_library(pipeline_attention_attention_full STATIC
    src/attention_full.cu
)

target_include_directories(pipeline_attention_attention_full PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_attention_full PUBLIC
    obelisk_client
    obelisk_block_common
    block_bias_add
    block_bts
    primitive_encode_scalar
    pipeline_attention_qkv_projection
    pipeline_attention_qkt
    pipeline_attention_softmax
    pipeline_attention_sm_v
    pipeline_attention_self_output_projection
    pipeline_attention_residual_addition
    pipeline_attention_bts_attn
    pipeline_attention_layernorm1
)

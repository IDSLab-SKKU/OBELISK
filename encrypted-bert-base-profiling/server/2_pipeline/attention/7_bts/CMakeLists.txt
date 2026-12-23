# pipeline stage: attention/7_bts — per-ct bootstrap of the Tensor that
# closes the self-attention sub-layer. Thin orchestrator over 1_blocks/bts
# (obelisk::Bts engine) — heavyweight setup lives in the block; this stage
# is just the loop + scale-snap.

add_library(pipeline_attention_bts_attn STATIC
    src/bts_attn.cu
)

target_include_directories(pipeline_attention_bts_attn PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_bts_attn PUBLIC
    obelisk_client
    block_bts
    primitive_complex_pairing
    primitive_encode_scalar
)

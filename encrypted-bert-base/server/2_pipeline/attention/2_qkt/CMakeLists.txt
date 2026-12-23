# pipeline stage: attention/2_qkt. Per-head Q·K^T attention logits with
# anti-diagonal output packing. Pure orchestration over the generic ct·ct
# dot product primitive in 1_blocks/matmul_ctct/ — head slicing and the
# anti-diagonal rotation strategy live here; the inner kernel does not.

add_library(pipeline_attention_qkt STATIC
    src/qkt.cu
)

target_include_directories(pipeline_attention_qkt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_qkt PUBLIC
    obelisk_client
    obelisk_block_common
    block_matmul_ctct
    primitive_complex_pairing
)

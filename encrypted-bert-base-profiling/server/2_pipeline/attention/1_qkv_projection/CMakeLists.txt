# pipeline stage: attention/1_qkv_projection — bundles Y_{Q,K,V} = X · W_{Q,K,V}.
# Thin orchestrator over three calls to 1_blocks/matmul_ptct.

add_library(pipeline_attention_qkv_projection STATIC
    src/qkv_projection.cu
)

target_include_directories(pipeline_attention_qkv_projection PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_qkv_projection PUBLIC
    obelisk_client
    obelisk_block_common
    block_matmul_ptct
)

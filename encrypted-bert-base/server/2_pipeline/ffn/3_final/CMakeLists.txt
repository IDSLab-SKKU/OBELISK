# Pipeline stage: ffn/3_final — FFN's FC2 (Y_outer = GELU(Inter) · W_outer).
# Thin orchestrator over 1_blocks/matmul_ptct.

add_library(pipeline_ffn_final STATIC
    src/ffn_final.cu
)

target_include_directories(pipeline_ffn_final PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_ffn_final PUBLIC
    obelisk_client
    obelisk_block_common
    block_matmul_ptct
)

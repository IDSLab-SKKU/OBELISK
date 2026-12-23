# Pipeline stage: ffn/1_intermediate — FC1 (Y_inter = X · W_inter).
# Single-W matmul_ptct wrapper, H_in=768 → H_out=3072.

add_library(pipeline_ffn_intermediate STATIC
    src/ffn_intermediate.cu
)

target_include_directories(pipeline_ffn_intermediate PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(pipeline_ffn_intermediate PUBLIC
    obelisk_client
    obelisk_block_common
    block_matmul_ptct
)

# pipeline stage: attention/5_self_output_projection — W_O Pt-Ct projection
# + b_O bias. Composes 1_blocks/matmul_ptct and 1_blocks/bias_add.

add_library(pipeline_attention_self_output_projection STATIC
    src/self_output_projection.cu
)

target_include_directories(pipeline_attention_self_output_projection PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_self_output_projection PUBLIC
    obelisk_client
    block_matmul_ptct
    block_bias_add
)

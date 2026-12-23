# pipeline stage: ffn/2_gelu — FC1 bias add (b_inter/64-folded) + THOR
# composite GELU. Wraps blocks::bias_add + blocks::gelu. Input L=13
# (from ffn/1_intermediate, pre-scaled by 1/64 via W_inter fold) → output L=3.

add_library(pipeline_ffn_gelu STATIC
    src/ffn_gelu.cu
)

target_include_directories(pipeline_ffn_gelu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_ffn_gelu PUBLIC
    obelisk_client
    block_bias_add
    block_gelu
)

add_library(pipeline_cls_head STATIC
    src/cls_head.cu
)

target_include_directories(pipeline_cls_head PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_cls_head PUBLIC obelisk_client block_matmul_ptct block_bias_add block_tanh)

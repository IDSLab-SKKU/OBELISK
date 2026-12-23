add_library(qkt_check STATIC
    src/qkt_check.cu
)

target_include_directories(qkt_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qkt_check PUBLIC
    obelisk_client
    obelisk_block_common
    block_bias_add
    pipeline_attention_qkt
)

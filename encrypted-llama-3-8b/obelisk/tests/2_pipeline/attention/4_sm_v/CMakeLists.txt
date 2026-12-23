add_library(sm_v_check STATIC
    src/sm_v_check.cu
)

target_include_directories(sm_v_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sm_v_check PUBLIC
    obelisk_client
    obelisk_block_common
    pipeline_attention_sm_v
    block_bias_add
    block_bts
)

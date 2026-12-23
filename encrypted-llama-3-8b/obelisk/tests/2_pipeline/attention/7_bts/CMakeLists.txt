add_library(bts_attn_check STATIC
    src/bts_attn_check.cu
)

target_include_directories(bts_attn_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bts_attn_check PUBLIC
    obelisk_client
    pipeline_attention_bts_attn
)

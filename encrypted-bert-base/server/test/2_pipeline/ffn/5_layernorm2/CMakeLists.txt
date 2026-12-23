add_library(ffn_layernorm2_check STATIC
    src/ffn_layernorm2_check.cu
    src/ffn_layernorm2_check_5ds.cu
)
target_include_directories(ffn_layernorm2_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ffn_layernorm2_check PUBLIC
    obelisk_client
    block_bts
    pipeline_ffn_layernorm2
)

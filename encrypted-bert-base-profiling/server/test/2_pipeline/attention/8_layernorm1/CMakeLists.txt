add_library(layernorm1_check STATIC
    src/layernorm1_check.cu
)

target_include_directories(layernorm1_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(layernorm1_check PUBLIC
    obelisk_client
    pipeline_attention_layernorm1
)

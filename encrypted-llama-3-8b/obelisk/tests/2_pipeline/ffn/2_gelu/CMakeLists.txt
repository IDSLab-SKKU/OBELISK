add_library(ffn_gelu_check STATIC
    src/ffn_gelu_check.cu
)

target_include_directories(ffn_gelu_check PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ffn_gelu_check PUBLIC
    obelisk_client
    pipeline_ffn_gelu
)

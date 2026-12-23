add_library(ffn_intermediate_check STATIC
    src/ffn_intermediate_check.cu
)

target_include_directories(ffn_intermediate_check PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(ffn_intermediate_check PUBLIC
    obelisk_client
    pipeline_ffn_intermediate
)

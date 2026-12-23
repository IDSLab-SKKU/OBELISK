add_library(self_output_projection_check STATIC
    src/self_output_projection_check.cu
)

target_include_directories(self_output_projection_check PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(self_output_projection_check PUBLIC
    obelisk_client
    pipeline_attention_self_output_projection
)

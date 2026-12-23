add_library(qkv_projection_check STATIC
    src/qkv_projection_check.cu
)

target_include_directories(qkv_projection_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qkv_projection_check PUBLIC
    obelisk_client
    pipeline_attention_qkv_projection
)

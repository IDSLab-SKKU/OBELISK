add_library(ffn_residual_addition_check STATIC src/ffn_residual_addition_check.cu)
target_include_directories(ffn_residual_addition_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ffn_residual_addition_check PUBLIC
    obelisk_client
    block_bias_add
    pipeline_ffn_residual_addition
)

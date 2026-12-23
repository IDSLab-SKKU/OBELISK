add_library(residual_addition_check STATIC
    src/residual_addition_check.cu
)

target_include_directories(residual_addition_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(residual_addition_check PUBLIC
    obelisk_client
    pipeline_attention_residual_addition
)

add_library(bias_add_check STATIC
    src/bias_add_check.cu
)

target_include_directories(bias_add_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bias_add_check PUBLIC
    obelisk_client
    block_bias_add
)

add_library(gelu_check STATIC
    src/gelu_check.cu
)

target_include_directories(gelu_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gelu_check PUBLIC
    obelisk_client
    block_gelu
)

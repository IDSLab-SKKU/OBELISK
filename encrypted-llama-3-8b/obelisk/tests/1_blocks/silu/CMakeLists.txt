add_library(silu_check STATIC
    src/silu_check.cu
)

target_include_directories(silu_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(silu_check PUBLIC
    obelisk_client
    block_silu
)

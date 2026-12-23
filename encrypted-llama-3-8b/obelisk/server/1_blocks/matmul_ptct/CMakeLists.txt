add_library(block_matmul_ptct STATIC
    src/matmul_ptct.cu
)

target_include_directories(block_matmul_ptct PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_matmul_ptct PUBLIC obelisk_client)

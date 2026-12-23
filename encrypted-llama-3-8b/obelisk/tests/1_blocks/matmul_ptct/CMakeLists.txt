add_library(matmul_ptct_check STATIC
    src/matmul_ptct_check.cu
)

target_include_directories(matmul_ptct_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(matmul_ptct_check PUBLIC
    obelisk_client
    block_matmul_ptct
)

add_library(block_residual_add STATIC
    src/residual_add.cu
)

target_include_directories(block_residual_add PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_residual_add PUBLIC obelisk_client)

add_library(block_tanh STATIC
    src/tanh_block.cu
)

target_include_directories(block_tanh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_tanh PUBLIC obelisk_client primitive_poly_eval)

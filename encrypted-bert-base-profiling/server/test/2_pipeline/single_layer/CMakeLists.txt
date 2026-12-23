add_library(single_layer_check STATIC
    src/single_layer_check.cu
)

target_include_directories(single_layer_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(single_layer_check PUBLIC
    obelisk_client
    obelisk_block_common
    block_bts
    pipeline_single_layer
)

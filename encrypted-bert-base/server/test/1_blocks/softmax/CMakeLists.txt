add_library(softmax_check STATIC
    src/softmax_check.cu
)

target_include_directories(softmax_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(softmax_check PUBLIC
    obelisk_client
    obelisk_block_common
    block_bts
    block_softmax
    block_softmax2_l13   # deg-11-sm2 fork, dispatched via OBELISK_SOFTMAX_USE_SM2BLOCK
)

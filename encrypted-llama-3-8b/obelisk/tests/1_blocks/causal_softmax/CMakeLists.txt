add_library(causal_softmax_check STATIC
    src/causal_softmax_check.cu
)

target_include_directories(causal_softmax_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(causal_softmax_check PUBLIC
    obelisk_client
    block_causal_softmax
)

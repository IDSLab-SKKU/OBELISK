add_library(tanh_check STATIC
    src/tanh_check.cu
)

target_include_directories(tanh_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tanh_check PUBLIC
    obelisk_client
    block_tanh
)

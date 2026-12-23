add_library(rmsnorm_check STATIC
    src/rmsnorm_check.cu
)

target_include_directories(rmsnorm_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rmsnorm_check PUBLIC
    obelisk_client
    block_rmsnorm
    block_bts        # gate constructs a Bts for the norm-internal BTS A/B
)

# 1_blocks/bias_add — broadcast plaintext bias add (Col + b → Col).
# Called from every CPMM site (Q/K/V/O proj, FC1, FC2).

add_library(block_bias_add STATIC
    src/bias_add.cu
)

target_include_directories(block_bias_add PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_bias_add PUBLIC
    obelisk_client
)

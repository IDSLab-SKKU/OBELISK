# block_matmul_ctct — generic column-packed ct·ct slice dot product primitive.
# Used by pipeline/attention/2_qkt (and future sm_v) for their inner kernels.

add_library(block_matmul_ctct STATIC
    src/matmul_ctct.cu
)

target_include_directories(block_matmul_ctct PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_matmul_ctct PUBLIC obelisk_client)

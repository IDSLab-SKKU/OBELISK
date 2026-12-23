add_library(block_silu STATIC
    src/silu.cu
)

target_include_directories(block_silu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# primitive_poly_eval PUBLIC-links encode_scalar + leveled_arith, so those
# propagate transitively; obelisk_client provides ckks_context / codec / npy.
target_link_libraries(block_silu PUBLIC obelisk_client primitive_poly_eval)

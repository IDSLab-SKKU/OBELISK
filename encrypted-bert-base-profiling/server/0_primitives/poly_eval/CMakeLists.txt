add_library(primitive_poly_eval STATIC
    src/poly_eval.cu
)

target_include_directories(primitive_poly_eval PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(primitive_poly_eval PUBLIC
    obelisk_client
    primitive_encode_scalar   # encode_scalar for coefficient plaintexts
    primitive_leveled_arith   # multiply_aligned / square_with_relin / add_aligned_inplace
    primitive_modswitch       # level alignment in eval_poly_ps_exact
)

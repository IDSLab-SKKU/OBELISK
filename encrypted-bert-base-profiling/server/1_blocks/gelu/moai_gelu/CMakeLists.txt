# moai_gelu — MOAI gelu_v2 (degree-24 polynomial, 7 levels) for the inherited
# path's MOAI row (OBELISK_INHERITED=1 OBELISK_INH_GELU=moai).
add_library(block_moai_gelu STATIC
    src/moai_gelu.cu
)
target_include_directories(block_moai_gelu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_moai_gelu PUBLIC
    obelisk_client
    primitive_encode_scalar
    primitive_poly_eval          # rescale_prime (exact-scale coefficient encode)
)

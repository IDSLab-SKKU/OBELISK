add_library(block_gelu STATIC
    src/gelu.cu
)

target_include_directories(block_gelu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_gelu PUBLIC obelisk_client primitive_poly_eval primitive_encode_scalar primitive_leveled_arith primitive_modswitch)

# MOAI GELU, inherited path only (OBELISK_INH_GELU=moai; README.md).
add_subdirectory(moai_gelu)

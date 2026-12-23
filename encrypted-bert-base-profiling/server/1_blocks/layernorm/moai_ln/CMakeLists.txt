# moai_ln — MOAI LayerNorm (20 levels, no partial BTS) for the (4,21,1)
# inherited path (OBELISK_INHERITED=1). Shares encode_scalar with ln_common.
add_library(block_moai_ln STATIC
    src/moai_ln.cu
)
target_include_directories(block_moai_ln PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_moai_ln PUBLIC
    block_ln_common
    primitive_modswitch
)

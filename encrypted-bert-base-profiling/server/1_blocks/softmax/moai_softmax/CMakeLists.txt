# moai_softmax — MOAI softmax_boot (binomial-128 exp, one bootstrap of the row
# sum per head, Goldschmidt ×16; 10 levels) for the inherited baseline's MOAI row
# (OBELISK_INHERITED=1 OBELISK_INH_SOFTMAX=moai).
add_library(block_moai_softmax STATIC
    src/moai_softmax.cu
)
target_include_directories(block_moai_softmax PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_moai_softmax PUBLIC
    obelisk_client
    block_bts
    primitive_encode_scalar
)

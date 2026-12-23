# BERT LN2 WIDE — hard-layer variant of the L=2-entry u_i-BTS LayerNorm2.
#
#   bert_ln2_wide — drop-in replacement for bert_ln2_l2 whose 1/√var init is a
#                   degree-6 Chebyshev polynomial (Clenshaw, conditioning-safe)
#                   instead of the affine init. Survives the high per-token
#                   variance (up to ~1357 @ L9) of deep BERT layers where the
#                   affine init goes negative and the cascade NaNs.
#
# Shared LayerNorm helpers (`encode_scalar`, `newton_iter`) live in
# `block_ln_common` defined by `../bert_ln1/CMakeLists.txt`.

add_library(block_bert_ln2_wide STATIC
    src/bert_ln2_wide.cu
)
target_include_directories(block_bert_ln2_wide PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../bert_ln2/include   # ln_output.cuh (LnDual)
)
target_link_libraries(block_bert_ln2_wide PUBLIC
    block_ln_common
    block_bts
    obelisk_client
    primitive_complex_pairing
)

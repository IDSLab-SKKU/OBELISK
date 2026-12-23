# softmax block — THOR PS poly + he_inv + update_inv_D refinement.
# Input L=13, output L=3 (sm1) / L=2 (sm2 with the deg-15 exp polynomial).
#
# Variants in tree:
#   softmax_l13  — sm1 deg-15, sm2 deg-15 (sm2 exits at L=2).
#   softmax2_l13 — sm2 with a deg-11 exp polynomial (one level less), so sm2
#                  exits at L=3; sm1 identical.

# Per-(layer, head) exp_c calibration table — shared by sm1 + sm2 so the
# process-global table has a single definition (no duplicate symbols).
add_library(block_softmax_exp_c_table STATIC
    src/softmax_exp_c_table.cu
)
target_include_directories(block_softmax_exp_c_table PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_library(block_softmax_l13 STATIC
    src/softmax_l13.cu
)
target_include_directories(block_softmax_l13 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_softmax_l13 PUBLIC
    obelisk_client
    obelisk_block_common
    block_bts
    block_softmax_exp_c_table
    primitive_encode_scalar
    primitive_modswitch
    primitive_complex_pairing
)

add_library(block_softmax2_l13 STATIC
    src/softmax2_l13.cu
)
target_include_directories(block_softmax2_l13 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_softmax2_l13 PUBLIC
    obelisk_client
    obelisk_block_common
    block_bts
    block_softmax_exp_c_table
    primitive_encode_scalar
    primitive_modswitch
    primitive_complex_pairing
)

add_library(block_softmax INTERFACE)
target_link_libraries(block_softmax INTERFACE
    block_softmax_l13
    block_softmax2_l13
)

# MOAI softmax, inherited path only (OBELISK_INH_SOFTMAX=moai; README.md).
add_subdirectory(moai_softmax)

# BERT LN1 block — variants:
#   block_ln_common      — shared LayerNorm helpers (encode_scalar, newton_iter).
#                          Also reused by BERT LN2 variants — see
#                          layernorm/bert_ln2/CMakeLists.txt which depends on this target.
#   block_bert_ln1_l4    — new L_max=14 design (input L=4, 2 partial BTS,
#                          split invsqrt 13/2). Output L=1.

# ── Shared LN helpers ──────────────────────────────────────────────────
add_library(block_ln_common STATIC
    src/ln_common.cu
)
target_include_directories(block_ln_common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_ln_common PUBLIC
    obelisk_client
    primitive_encode_scalar
    primitive_modswitch
    primitive_complex_pairing
)

# ── Variant: bert_ln1_l4 ───────────────────────────────────────────────
add_library(block_bert_ln1_l4 STATIC
    src/bert_ln1_l4.cu
)
target_include_directories(block_bert_ln1_l4 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_bert_ln1_l4 PUBLIC
    block_ln_common
    block_bts
)

# ── Convenience meta-target ────────────────────────────────────────────
# Pulls in all BERT LN1 variants. Existing consumers can keep linking
# `block_bert_ln1` without picking a specific variant. They MUST `#include`
# the variant header they actually call.
add_library(block_bert_ln1 INTERFACE)
target_link_libraries(block_bert_ln1 INTERFACE
    block_bert_ln1_l4
)

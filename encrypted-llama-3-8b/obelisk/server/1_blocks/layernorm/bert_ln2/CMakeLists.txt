# BERT LN block (used for BOTH post-attention LN1 and post-FFN LN2):
#   block_bert_ln_l16 — new design (input L=16, 2 partial BTS, output L=14).
#                       γ fused into r before final mul.
#
# Shared LayerNorm helpers (`encode_scalar`, `newton_iter`) live in
# `block_ln_common` defined by `../bert_ln1/CMakeLists.txt`.

# ── Variant: bert_ln_l16 ───────────────────────────────────────────────
add_library(block_bert_ln_l16 STATIC
    src/bert_ln_l16.cu
)
target_include_directories(block_bert_ln_l16 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_bert_ln_l16 PUBLIC
    block_ln_common
    block_bts
)

# ── Variant: bert_ln_l16_drain (alternative variant) ──────────────────────
#   Drain-before-square design: variance squared at L=3, single
#   post-BTS invsqrt (init + 4 Newton). A/B counterpart of bert_ln_l16.
add_library(block_bert_ln_l16_drain STATIC
    src/bert_ln_l16_drain.cu
)
target_include_directories(block_bert_ln_l16_drain PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_bert_ln_l16_drain PUBLIC
    block_ln_common
    block_bts
)

# ── Convenience meta-target ────────────────────────────────────────────
# ── Variant: bert_ln2_l2 ───────────────────────────────────────────────
#   L=2-entry, u_i-BTS structure (mean-center BEFORE the BTS) per the
#   LN2 depth table. BTS budget 770 (full u 768 + 2 partial var/r).
#   Used by the retimed FFN Add & Norm where ResFFN arrives at L=2.
add_library(block_bert_ln2_l2 STATIC
    src/bert_ln2_l2.cu
)
target_include_directories(block_bert_ln2_l2 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_bert_ln2_l2 PUBLIC
    block_ln_common
    block_bts
    obelisk_client
    primitive_complex_pairing
)

# ── Convenience meta-target ────────────────────────────────────────────
add_library(block_bert_ln2 INTERFACE)
target_link_libraries(block_bert_ln2 INTERFACE
    block_bert_ln_l16
    block_bert_ln_l16_drain
    block_bert_ln2_l2
)

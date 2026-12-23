# causal_softmax — LLaMA decoder per-head CAUSAL attention softmax.
#
# Causal sibling of softmax2_l13 (SM2 deg-11) under the one-block-per-variant
# rule; the BERT blocks are untouched. Recipe: exp poly (deg-11) → causal-fold
# mask (causality × length fold k(sq)=C/len × exp_c) → row-sum → he_inv → 1×
# update_inv_D → final mul. SCALE=32 + 1 pass = temperature-1, L_in=13→L_out=3.
# he_inv's internal σ-BTS is the only bootstrap (1 boot/head).

# Per-(layer, head) exp_c calibration table (shape-parameterized [n_layers×n_heads]).
add_library(block_causal_softmax_exp_c_table STATIC
    src/causal_softmax_exp_c_table.cu
)
target_include_directories(block_causal_softmax_exp_c_table PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_library(block_causal_softmax STATIC
    src/causal_softmax.cu
)
target_include_directories(block_causal_softmax PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(block_causal_softmax PUBLIC
    obelisk_client
    obelisk_block_common
    block_bts
    block_causal_softmax_exp_c_table
    primitive_encode_scalar
    primitive_modswitch
    primitive_complex_pairing   # real_project_double_inplace (L_out=2 renorm boot)
)

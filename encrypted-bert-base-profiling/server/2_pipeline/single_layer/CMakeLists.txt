# 2_pipeline/single_layer — full BERT encoder layer composition.
#
# Thin orchestration over the already-validated attention/ffn 2_pipeline
# composers. No run-time folding — weights are VRAM-resident DevWeights,
# pre-folded by dump_folded_weights.py. Just level alignment between halves.

add_library(pipeline_single_layer STATIC
    src/single_layer.cu
)

target_include_directories(pipeline_single_layer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_single_layer PUBLIC
    obelisk_client
    obelisk_block_common
    # 0_primitives/ — eval-policy primitives
    primitive_modswitch    # level alignment between halves
    # 1_blocks/ — only what single_layer touches directly
    block_bias_add         # FC2 bias add
    block_matmul_ptct      # blocks::DevWeight (resident plain weights)
    block_bert_ln2_l2      # LN2 narrow dual (chain: layers {0,1,11})
    block_bert_ln2_wide    # LN2 wide   dual (chain: layers {2..10})
    # 2_pipeline/attention/ — full attention sub-layer (X → … → LN1)
    pipeline_attention_attention_full
    # 2_pipeline/ffn/ — FFN stages (FC1 → GELU → FC2 → residual → LN2)
    pipeline_ffn_intermediate
    pipeline_ffn_gelu
    pipeline_ffn_final
    pipeline_ffn_residual_addition
    pipeline_ffn_layernorm2
)

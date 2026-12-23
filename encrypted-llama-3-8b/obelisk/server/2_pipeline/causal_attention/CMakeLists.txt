# pipeline: causal_attention — GQA decoder self-attention (LLaMA, Phase-3).
#
# Assembles the validated Phase-3 leaves (matmul_ptct/ctct, rope, causal_softmax)
# into the per-(kv-group)/per-head loop. qkt_gqa / sm_v_gqa live INSIDE this
# library (they call blocks::matmul_ctct, like the BERT qkt); 2_pipeline/attention/
# is NOT touched. NEW header: include/decoder_shape_config.cuh (GQA shape) — the
# BERT 1_blocks/_common/attention_config.cuh stays frozen.

add_library(pipeline_causal_attention STATIC
    src/causal_attention.cu
)

target_include_directories(pipeline_causal_attention PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_causal_attention PUBLIC
    obelisk_client
    obelisk_block_common
    block_matmul_ptct
    block_matmul_ctct
    primitive_rope
    block_causal_softmax
    block_bts
    primitive_complex_pairing
)

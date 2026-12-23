# pipeline: ffn_llama — SwiGLU feed-forward, K-chunk streaming (LLaMA, Phase-3).
#
# Assembles the validated Phase-3 leaves (matmul_ptct DevWeight + silu block)
# plus one ct·ct gate multiply (primitives::multiply_aligned). NO causal_softmax,
# NO BTS, NO galois keys. 2_pipeline/ffn/ (BERT) is NOT touched.

add_library(pipeline_ffn_llama STATIC
    src/ffn_llama.cu
)

target_include_directories(pipeline_ffn_llama PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_ffn_llama PUBLIC
    obelisk_client
    block_matmul_ptct
    block_silu
    primitive_leveled_arith   # ct·ct gate multiply (multiply_aligned)
)

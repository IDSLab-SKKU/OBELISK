# pipeline: decoder_layer — one full pre-norm LLaMA decoder layer (Phase-3).
# Thin assembly of the validated sub-pipelines (causal_attention, ffn_llama) +
# blocks (rmsnorm, residual_add) + the three hidden-wide layer boots. Owns the
# residual copies and the boot schedule; touches no BERT code.

add_library(pipeline_decoder_layer STATIC
    src/decoder_layer.cu
)

target_include_directories(pipeline_decoder_layer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_decoder_layer PUBLIC
    obelisk_client
    pipeline_causal_attention
    pipeline_ffn_llama
    block_rmsnorm
    block_residual_add
    block_bts
)

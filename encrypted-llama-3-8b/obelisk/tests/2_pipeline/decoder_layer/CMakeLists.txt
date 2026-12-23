# Gate: 2_pipeline/decoder_layer — LLaMA-3-8B layer-0 assembled end-to-end
# (obelisk_llama --decoder-layer).

add_library(decoder_layer_check STATIC
    src/decoder_layer_check.cu
)

target_include_directories(decoder_layer_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(decoder_layer_check PUBLIC
    obelisk_client
    pipeline_decoder_layer
    block_matmul_ptct
    block_causal_softmax_exp_c_table
    block_rmsnorm
    block_bts
)

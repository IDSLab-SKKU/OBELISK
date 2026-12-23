# Gate: 2_pipeline/ffn_llama — LLaMA-3-8B layer-0 SwiGLU FFN, assembled
# end-to-end and gated on ffn_out.npy (obelisk_llama --ffn-llama).

add_library(ffn_llama_check STATIC
    src/ffn_llama_check.cu
)

target_include_directories(ffn_llama_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ffn_llama_check PUBLIC
    obelisk_client
    pipeline_ffn_llama
    block_matmul_ptct   # DevWeight construction in the harness
)

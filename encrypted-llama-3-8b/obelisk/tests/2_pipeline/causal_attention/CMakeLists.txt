# Gate: 2_pipeline/causal_attention — LLaMA-3-8B layer-0 GQA self-attention,
# assembled end-to-end and gated on attn_out.npy (obelisk_llama --causal-attention).

add_library(causal_attention_check STATIC
    src/causal_attention_check.cu
    src/flb_l1_check.cu           # --flb-l1: L1-input FLB pairing gate for boot_tensor
)

target_include_directories(causal_attention_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(causal_attention_check PUBLIC
    obelisk_client
    pipeline_causal_attention
    block_matmul_ptct
    block_causal_softmax_exp_c_table
    block_bts
)

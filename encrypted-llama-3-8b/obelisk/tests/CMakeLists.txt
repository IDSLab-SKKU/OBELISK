# OBELISK tests + the hand-runnable CLI runner (main.cu).
#
#   1_blocks/<name>/                per-block check library and/or CTest standalone
#     bts/        bts_check         static lib, dispatched from main via --bts
#     residual_add/  test_residual_add  CTest executable
#   2_pipeline/                     end-to-end pipeline tests (future)
#   main.cu                         CLI dispatcher (target: obelisk)
#
# main.cu links the check libraries it dispatches to. Add each new --flag with
# one line in main.cu + one line in the target_link_libraries below.

add_subdirectory(primitives/multiply_int_scalar)
add_subdirectory(primitives/modswitch)
add_subdirectory(primitives/encode_scalar)
add_subdirectory(primitives/leveled_arith)
add_subdirectory(primitives/complex_pairing)   # standalone gate (was only covered via BTS/FLB probes)
add_subdirectory(primitives/rope)              # LLaMA RoPE primitive gate (obelisk_llama)
add_subdirectory(1_blocks/silu)                # LLaMA SwiGLU SiLU block gate (obelisk_llama)
add_subdirectory(1_blocks/rmsnorm)             # LLaMA RMSNorm block gate (obelisk_llama)
add_subdirectory(1_blocks/causal_softmax)      # LLaMA causal softmax block gate (obelisk_llama)
add_subdirectory(1_blocks/residual_add)
add_subdirectory(1_blocks/bts)
add_subdirectory(1_blocks/input_pipeline)
add_subdirectory(1_blocks/matmul_ptct)
# 1_blocks/matmul_ctct/ — standalone arithmetic gate (the block's contract is a
# pure slice dot product, so it needs no BERT fixture). Previously reserved
# because qkt exercised it indirectly; filled in as a standalone gate.
add_subdirectory(1_blocks/matmul_ctct)
add_subdirectory(1_blocks/softmax)
add_subdirectory(1_blocks/layernorm)   # router → bert_ln1 + bert_ln2
add_subdirectory(1_blocks/gelu)
add_subdirectory(1_blocks/tanh)
add_subdirectory(1_blocks/bias_add)
add_subdirectory(2_pipeline/attention)
add_subdirectory(2_pipeline/ffn)
add_subdirectory(2_pipeline/single_layer)
add_subdirectory(2_pipeline/causal_attention)   # LLaMA GQA self-attention gate (obelisk_llama)
add_subdirectory(2_pipeline/ffn_llama)          # LLaMA SwiGLU FFN gate (obelisk_llama)
add_subdirectory(2_pipeline/decoder_layer)      # LLaMA full decoder layer gate (obelisk_llama)
add_subdirectory(3_models/bert)

# add_subdirectory(1_blocks/<next>)

# --- The CLI runner --------------------------------------------------------
add_executable(obelisk main.cu)
target_link_libraries(obelisk PRIVATE
    # 1_blocks/
    bts_check
    input_pipeline_check
    matmul_ptct_check
    softmax_check
    bert_ln1_check
    bert_ln2_check
    bert_ln2_wide_check
    ln_drain_ab_check
    gelu_check
    tanh_check
    bias_add_check
    # 2_pipeline/attention/
    qkv_projection_check
    qkt_check
    sm_v_check
    self_output_projection_check
    residual_addition_check
    bts_attn_check
    layernorm1_check
    attention_full_check
    # 2_pipeline/ffn/
    ffn_intermediate_check
    ffn_gelu_check
    ffn_final_check
    ffn_residual_addition_check
    ffn_layernorm2_check
    # 2_pipeline/single_layer/
    single_layer_check
    # 3_models/bert/
    bert_check
    # <next>_check
)

# --- LLaMA (Phase-3 decoder) runner — ISOLATED from `obelisk` above ---------
# Separate executable so the finished BERT cascade target is untouched.
add_executable(obelisk_llama main_llama.cu)
target_link_libraries(obelisk_llama PRIVATE
    rope_check
    silu_check
    rmsnorm_check
    causal_softmax_check
    causal_attention_check
    ffn_llama_check
    decoder_layer_check
)

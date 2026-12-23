# OBELISK server tests + the hand-runnable CLI runner (main.cu).
#
#   primitives/<name>/   primitive gates (CTest executables)
#   1_blocks/<name>/     per-block check library, dispatched from main via --<flag>
#   2_pipeline/<name>/   staged pipeline gates
#   3_models/bert/       12-layer cascade runner (--bert-keygen / --bert-step ...)
#   main.cu              CLI dispatcher (target: obelisk)
#
# main.cu links the check libraries it dispatches to. Add each new --flag with
# one line in main.cu + one line in the target_link_libraries below.

add_subdirectory(primitives/multiply_int_scalar)
add_subdirectory(primitives/modswitch)
add_subdirectory(primitives/encode_scalar)
add_subdirectory(primitives/leveled_arith)
add_subdirectory(1_blocks/residual_add)
add_subdirectory(1_blocks/bts)
add_subdirectory(1_blocks/input_pipeline)
add_subdirectory(1_blocks/matmul_ptct)
add_subdirectory(1_blocks/softmax)
add_subdirectory(1_blocks/layernorm)   # router → bert_ln1 + bert_ln2
add_subdirectory(1_blocks/gelu)
add_subdirectory(1_blocks/tanh)
add_subdirectory(1_blocks/bias_add)
add_subdirectory(2_pipeline/attention)
add_subdirectory(2_pipeline/ffn)
add_subdirectory(2_pipeline/single_layer)
add_subdirectory(3_models/bert)
add_subdirectory(inherited)       # inh_block_check: inherited-path block checks (README.md)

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
)

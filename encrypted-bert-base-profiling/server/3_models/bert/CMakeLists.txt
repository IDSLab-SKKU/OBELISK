# 3_models/bert — BERT model-level assembly for the incremental-checkpoint HE
# cascade. Holds the per-layer folded_12L weight loader; the single_layer_chain
# runner itself lives in 2_pipeline/single_layer.

add_library(model_bert STATIC
    src/bert_model.cu
    src/fused_layer.cu        # per-head fused encoder layer (Task 1 = single_layer wrapper)
)

target_include_directories(model_bert PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)

# NVML — per-process GPU memory for the OBELISK-only DETPEAK reading. Prefer the
# CUDA stub (links against the real libnvidia-ml.so.1 at runtime); fall back to
# the driver's versioned .so if no stub/dev symlink exists.
find_library(OBELISK_NVML_LIB NAMES nvidia-ml
    HINTS ${CUDAToolkit_LIBRARY_DIR} /usr/local/cuda/lib64/stubs /usr/lib/x86_64-linux-gnu)
if(NOT OBELISK_NVML_LIB)
    set(OBELISK_NVML_LIB /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1)
endif()
message(STATUS "model_bert NVML lib: ${OBELISK_NVML_LIB}")

target_link_libraries(model_bert PUBLIC
    ${OBELISK_NVML_LIB}
    obelisk_client
    obelisk_block_common
    block_matmul_ptct          # blocks::DevWeight + matmul_ptct
    pipeline_single_layer      # pipeline::SingleLayerWeights + single_layer
    # --- per-head fused attention (fused_layer.cu) ---
    block_bias_add
    block_bts                  # Bts engine (bts.apply)
    block_bert_ln_l16          # LN1 dual (bert_ln_dual) for fused_layer_chain
    block_bert_ln2_l2          # LN2 narrow dual
    block_bert_ln2_wide        # LN2 wide dual
    block_moai_ln              # MOAI LN, (4,21,1) inherited path (OBELISK_INHERITED=1)
    block_moai_gelu            # MOAI gelu_v2, inherited MOAI row (OBELISK_INH_GELU=moai)
    block_moai_softmax         # MOAI softmax_boot, inherited MOAI row (OBELISK_INH_SOFTMAX=moai)
    block_softmax              # blocks::softmax_l13 / softmax2_l13 (aggregate)
    primitive_encode_scalar    # BTS1 prescale fold
    primitive_modswitch        # level alignment
    pipeline_attention_qkt
    pipeline_attention_sm_v
    pipeline_attention_self_output_projection
    pipeline_attention_residual_addition
    pipeline_attention_bts_attn
    pipeline_attention_layernorm1
    pipeline_ffn_intermediate
    pipeline_ffn_gelu
    pipeline_ffn_final
    pipeline_ffn_residual_addition
    pipeline_ffn_layernorm2
)


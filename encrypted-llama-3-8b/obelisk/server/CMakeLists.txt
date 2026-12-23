# OBELISK server side — code that operates on ciphertexts.
#
# Composition order (numeric prefix forces dir listing to match dependency flow):
#   0_primitives/ — eval-policy primitives shared by blocks (modswitch, ...)
#   1_blocks/   — leaf algorithm units (residual_add, bts, future matmul/softmax/...)
#   2_pipeline/ — composites built FROM blocks (attention, ffn, single_layer)
#   3_models/   — full transformers built FROM pipeline parts (bert, future llama)
#
# Each block/pipeline/model has its own CMakeLists.txt declaring a static
# library target. Add them below as they land.

# --- 0_primitives/ — eval-policy primitives (depended on by blocks) ----------
add_subdirectory(0_primitives/modswitch)        # pure level alignment (mod-switch)
add_subdirectory(0_primitives/encode_scalar)    # scalar constant → plaintext at level
add_subdirectory(0_primitives/leveled_arith)    # level-aligned ct mul/add/square + scale snap
add_subdirectory(0_primitives/poly_eval)        # Paterson–Stockmeyer polynomial evaluator
add_subdirectory(0_primitives/complex_pairing)  # real↔complex pairing for paired bootstrap
add_subdirectory(0_primitives/rope)             # RoPE per-slot plaintext cos/sin multiply (LLaMA)

# --- 1_blocks/   — leaf algorithm units --------------------------------------
add_subdirectory(1_blocks/_common)
add_subdirectory(1_blocks/residual_add)
add_subdirectory(1_blocks/bts)
add_subdirectory(1_blocks/matmul_ptct)
# 1_blocks/matmul_ctct/ — generic column-packed ct·ct dot product primitive.
# Per-head Q·K^T orchestration lives in 2_pipeline/attention/2_qkt/ (it's a
# pipeline stage that CALLS this primitive, not a leaf itself).
add_subdirectory(1_blocks/matmul_ctct)
add_subdirectory(1_blocks/softmax)
add_subdirectory(1_blocks/layernorm)   # router → bert_ln1 + bert_ln2
add_subdirectory(1_blocks/gelu)
add_subdirectory(1_blocks/llama/silu)         # LLaMA SwiGLU gate poly SiLU (Phase-3)
add_subdirectory(1_blocks/llama/rmsnorm)      # LLaMA RMSNorm prescaled invsqrt (Phase-3)
add_subdirectory(1_blocks/llama/causal_softmax) # LLaMA causal attention softmax (Phase-3)
add_subdirectory(1_blocks/tanh)         # cls_head poly tanh
add_subdirectory(1_blocks/bias_add)

# --- 2_pipeline/ — composites built FROM blocks -----------------------------
add_subdirectory(2_pipeline/attention)
add_subdirectory(2_pipeline/ffn)
add_subdirectory(2_pipeline/single_layer)
add_subdirectory(2_pipeline/cls_head)
add_subdirectory(2_pipeline/causal_attention) # LLaMA GQA decoder self-attention (Phase-3)
add_subdirectory(2_pipeline/ffn_llama)        # LLaMA SwiGLU FFN, K-chunk streaming (Phase-3)
add_subdirectory(2_pipeline/decoder_layer)    # LLaMA pre-norm decoder layer (Phase-3)

# --- 3_models/   — full transformers built FROM pipeline parts ---------------
add_subdirectory(3_models/bert)

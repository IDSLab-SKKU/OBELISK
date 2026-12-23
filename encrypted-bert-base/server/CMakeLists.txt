# OBELISK server side — code that operates on ciphertexts.
#
# Composition order (numeric prefix forces dir listing to match dependency flow):
#   0_primitives/ — eval-policy primitives shared by blocks (modswitch, ...)
#   1_blocks/   — leaf algorithm units; each ships include/ + src/
#   2_pipeline/ — composites built FROM blocks (attention, ffn, single_layer)
#   3_models/   — full transformers built FROM pipeline parts (bert)
#   test/       — per-block accuracy gates + the CLI runner (target: obelisk)
#
# Composition rule: blocks may not call other blocks — composites belong in
# pipeline/. pipeline composes blocks. models compose pipeline parts.

# --- 0_primitives/ ----------------------------------------------------------
add_subdirectory(0_primitives/modswitch)        # pure level alignment (mod-switch)
add_subdirectory(0_primitives/encode_scalar)    # scalar constant → plaintext at level
add_subdirectory(0_primitives/leveled_arith)    # level-aligned ct mul/add/square + scale snap
add_subdirectory(0_primitives/poly_eval)        # Paterson–Stockmeyer polynomial evaluator
add_subdirectory(0_primitives/complex_pairing)  # real↔complex pairing for paired bootstrap / HRC

# --- 1_blocks/ --------------------------------------------------------------
add_subdirectory(1_blocks/_common)
add_subdirectory(1_blocks/residual_add)
add_subdirectory(1_blocks/bts)
add_subdirectory(1_blocks/matmul_ptct)
add_subdirectory(1_blocks/matmul_ctct)
add_subdirectory(1_blocks/softmax)
add_subdirectory(1_blocks/layernorm)   # router → bert_ln1 + bert_ln2
add_subdirectory(1_blocks/gelu)
add_subdirectory(1_blocks/tanh)        # cls_head poly tanh
add_subdirectory(1_blocks/bias_add)

# --- 2_pipeline/ ------------------------------------------------------------
add_subdirectory(2_pipeline/attention)
add_subdirectory(2_pipeline/ffn)
add_subdirectory(2_pipeline/single_layer)
add_subdirectory(2_pipeline/cls_head)

# --- 3_models/ --------------------------------------------------------------
add_subdirectory(3_models/bert)

# --- test/ — gates + CLI runner ---------------------------------------------
add_subdirectory(test)

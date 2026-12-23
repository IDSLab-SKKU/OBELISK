# Pipeline: attention — multi-head self-attention stages.
#
# Each stage is its own spec/reference/impl/gate unit, sitting in its own
# subdir. The top-level CMakeLists is purely a router — it only opens
# subdirectories, declares no targets of its own.
#
# Stages (in pipeline execution order — numeric prefix encodes the order):
#   1_qkv_projection/         Pt-Ct: Y_{Q,K,V} = X · W_{Q,K,V}
#   2_qkt/                    Ct-Ct: per-head Q·K^T (anti-diagonal packed)
#   3_softmax/                per-head softmax over anti-diagonal logits
#   4_sm_v/                   Ct-Ct: per-head Softmax × V (anti-diag → col-pack)
#   5_self_output_projection/ Pt-Ct: Y_O = AttnOut · W_O + b_O
#   6_residual_addition/      ResAttn = X + Y_O
#   7_bts/                    Bootstrap ResAttn (L=1 → L=16)
#   8_layernorm1/             LN(ResAttn, γ, β) — closes the SA sub-layer
#
# Composer (composes the 8 numbered stages end-to-end):
#   attention_full/           full self-attention sub-layer in one call
#
# Note: the softmax algorithm itself lives at 1_blocks/softmax/ (universal
# primitive, shared with decoder transformers). Stage 3 here is a thin
# pipeline wrapper that handles per-head dispatch + shape validation, same
# pattern as 7_bts and 8_layernorm1 wrapping their block primitives.
#
# Library naming convention: pipeline_attention_<stage> (no numeric prefix
# in target names — the prefix is filesystem-ordering metadata only).
# Test gate convention (in tests/2_pipeline/attention/<N_stage>/): <stage>_check.

add_subdirectory(1_qkv_projection)
add_subdirectory(2_qkt)
add_subdirectory(3_softmax)
add_subdirectory(4_sm_v)
add_subdirectory(5_self_output_projection)
add_subdirectory(6_residual_addition)
add_subdirectory(7_bts)
add_subdirectory(8_layernorm1)
add_subdirectory(attention_full)

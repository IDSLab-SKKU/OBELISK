# Attention pipeline tests — one subdir per stage.
#
# Each stage's gate is a static lib named <stage>_check, exposing
# obelisk::run_<stage>_check(). tests/main.cu links them via the
# tests/CMakeLists.txt aggregate.
#
# Stage 3 (softmax) has no test subdir here — its tests live at
# tests/1_blocks/softmax/ (the block-level gate), since the pipeline
# stage is a thin wrapper (per-head dispatch only). The composer test
# at attention_full/ exercises the wrapper end-to-end.

add_subdirectory(1_qkv_projection)
add_subdirectory(2_qkt)
add_subdirectory(4_sm_v)
add_subdirectory(5_self_output_projection)
add_subdirectory(6_residual_addition)
add_subdirectory(7_bts)
add_subdirectory(8_layernorm1)
add_subdirectory(attention_full)

# FFN pipeline tests — one subdir per stage.
#
# Each stage's gate is a static lib named <stage>_check, exposing
# obelisk::run_<stage>_check(). tests/main.cu links them via the
# tests/CMakeLists.txt aggregate.

add_subdirectory(1_intermediate)
add_subdirectory(2_gelu)
add_subdirectory(3_final)
add_subdirectory(4_residual_addition)
add_subdirectory(5_layernorm2)

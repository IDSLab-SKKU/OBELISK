# Pipeline: ffn — feed-forward network (intermediate + GELU + final + residual).
#
# Each stage is its own spec/reference/impl/gate unit, sitting in its own
# subdir. The top-level CMakeLists is purely a router — it only opens
# subdirectories, declares no targets of its own.
#
# Stages (in pipeline execution order — numeric prefix encodes the order):
#   1_intermediate/     Pt-Ct: Y_inter = X · W_inter (1/64-folded)  (FFN's FC1)
#   2_gelu/             bias_add(b_inter/64) + THOR composite GELU  (L=13 → L=3)
#   3_final/            Pt-Ct: Y_outer = GELU(Inter) · W_outer       (FFN's FC2)
#   4_residual_addition/ ResFFN = (LN1_out+b_outer) + Y_outer        (FFN skip; L=2)
#
# GELU primitive itself lives at 1_blocks/gelu/; 2_gelu is the pipeline
# wrapper that fuses the FC1 bias add (free) in front of it.
#
# Library naming convention: pipeline_ffn_<stage> (no numeric prefix in
# target names). Test gate convention (in tests/2_pipeline/ffn/<N_stage>/):
# <stage>_check.

add_subdirectory(1_intermediate)
add_subdirectory(2_gelu)
add_subdirectory(3_final)
add_subdirectory(4_residual_addition)
add_subdirectory(5_layernorm2)

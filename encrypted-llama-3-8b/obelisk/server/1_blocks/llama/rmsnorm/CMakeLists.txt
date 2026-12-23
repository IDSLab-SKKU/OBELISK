# rmsnorm — LLaMA-3 RMSNorm (prescaled invsqrt; gamma + √S folded downstream).
#
# Phase-3 sibling of the layernorm family. Default = pure leveled transform:
# meansq (square + cross-hidden ct-sum) → eps-shifted prescaled invsqrt (deg-6
# Chebyshev Clenshaw init + Goldschmidt) → in-place x_h·r_pre. Consumes input.
# OPTIONAL norm-internal partial BTS on the single r ct (env
# OBELISK_RMSNORM_INTERNAL_BTS=1) → L_out = L_in − 1 via block_bts.
#
# Deps: obelisk_client (ckks_context / codec / npy + Phantom incl. the
# evaluate_int_scalar patch), block_bts (single-ct boot on r), and the
# encode_scalar / leveled_arith / modswitch primitives (same set bert_ln2_wide
# uses).

add_library(block_rmsnorm STATIC
    src/rmsnorm.cu
)

target_include_directories(block_rmsnorm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_rmsnorm PUBLIC
    obelisk_client
    block_bts                # optional norm-internal partial BTS on r
    primitive_encode_scalar
    primitive_leveled_arith
    primitive_modswitch
)

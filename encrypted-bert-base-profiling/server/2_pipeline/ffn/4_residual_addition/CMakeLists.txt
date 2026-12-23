# pipeline stage: ffn/4_residual_addition — post-FFN residual add (the FFN
# sub-layer skip). ResFFN = X + Y_outer (X = LN1_out + b_outer pre-folded).
# Composes blocks::residual_add over a Tensor and handles the X mod-switch +
# scale-snap. Mirror of attention/6_residual_addition with a distinct ffn_
# symbol (avoids the namespace collision with that block's residual_addition).

add_library(pipeline_ffn_residual_addition STATIC
    src/ffn_residual_addition.cu
)

target_include_directories(pipeline_ffn_residual_addition PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_ffn_residual_addition PUBLIC
    obelisk_client
    block_residual_add
)

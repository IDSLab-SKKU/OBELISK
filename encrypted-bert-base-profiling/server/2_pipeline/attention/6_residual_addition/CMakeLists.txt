# pipeline stage: attention/6_residual_addition — post-self-output residual
# ResAttn = X + Y_O. Composes blocks::residual_add over a Tensor and handles
# the X mod-switch + scale-snap.

add_library(pipeline_attention_residual_addition STATIC
    src/residual_addition.cu
)

target_include_directories(pipeline_attention_residual_addition PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_residual_addition PUBLIC
    obelisk_client
    block_residual_add
)

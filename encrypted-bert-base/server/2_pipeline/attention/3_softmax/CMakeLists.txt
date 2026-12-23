# pipeline stage: attention/3_softmax — per-head softmax over anti-diagonal
# logits. Thin orchestrator over 1_blocks/softmax (softmax_l13 block —
# THOR-calibrated polynomial exp + he_inv + update_inv_D).

add_library(pipeline_attention_softmax STATIC
    src/softmax.cu
)

target_include_directories(pipeline_attention_softmax PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_softmax PUBLIC
    obelisk_client
    obelisk_block_common
    block_softmax
)

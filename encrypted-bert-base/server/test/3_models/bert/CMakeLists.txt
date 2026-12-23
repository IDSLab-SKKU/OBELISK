add_library(bert_check STATIC
    src/bert_check.cu
    src/he_softmax_stage.cu
    src/he_ln2_stage.cu
    src/he_bts_stage.cu
    src/fused_layer_check.cu   # --fused-layer accuracy + peak-memory gate
)

target_include_directories(bert_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bert_check PUBLIC
    obelisk_client
    obelisk_block_common
    block_bts
    pipeline_single_layer
    pipeline_cls_head
    model_bert
)

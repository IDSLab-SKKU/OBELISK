# Gate for blocks::bert_ln2_wide — WIDE LN2 on real high-var L9 data.
add_library(bert_ln2_wide_check STATIC
    src/bert_ln2_wide_check.cu
)
target_include_directories(bert_ln2_wide_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bert_ln2_wide_check PUBLIC
    obelisk_client
    block_bts
    block_bert_ln2_wide
    block_bert_ln2        # narrow contrast (bert_ln2_l2)
)

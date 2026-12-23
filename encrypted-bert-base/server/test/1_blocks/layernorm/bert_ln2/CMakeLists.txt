add_library(bert_ln2_check STATIC
    src/bert_ln2_check.cu
)

target_include_directories(bert_ln2_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bert_ln2_check PUBLIC
    obelisk_client
    block_bts
    block_bert_ln2
)

# A/B: baseline bert_ln_l16 vs experimental bert_ln_l16_drain (user's design).
add_library(ln_drain_ab_check STATIC
    src/ln_drain_ab_check.cu
)
target_include_directories(ln_drain_ab_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ln_drain_ab_check PUBLIC
    obelisk_client
    block_bts
    block_bert_ln2
)

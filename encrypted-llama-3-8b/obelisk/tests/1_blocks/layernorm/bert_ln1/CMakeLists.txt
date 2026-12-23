add_library(bert_ln1_check STATIC
    src/bert_ln1_check.cu
)

target_include_directories(bert_ln1_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bert_ln1_check PUBLIC
    obelisk_client
    block_bts
    block_bert_ln1
)

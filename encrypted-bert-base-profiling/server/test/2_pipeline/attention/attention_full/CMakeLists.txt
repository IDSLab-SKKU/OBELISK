# Gate test for the attention_full composer. Calls
# pipeline::attention_full() over 5 datasets, compares vs LN1.npy.

add_library(attention_full_check STATIC
    src/attention_full_check.cu
)

target_include_directories(attention_full_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(attention_full_check PUBLIC
    obelisk_client
    obelisk_block_common                     # AttentionConfig / bert_base_attention
    block_bts                                # Bts ctor (engine ownership in test)
    pipeline_attention_attention_full        # the composer being tested
)

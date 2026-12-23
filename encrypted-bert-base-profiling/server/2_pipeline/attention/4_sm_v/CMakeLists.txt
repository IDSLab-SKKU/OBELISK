# pipeline stage: attention/4_sm_v. Anti-diagonal Probs × column-packed V →
# column-packed AttnOut. Uses the same Galois step (= batch) as qkt, so
# pipeline composers can share one ctx.galois_key call between the two.

add_library(pipeline_attention_sm_v STATIC
    src/sm_v.cu
)

target_include_directories(pipeline_attention_sm_v PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_attention_sm_v PUBLIC
    obelisk_client
    obelisk_block_common
    primitive_complex_pairing
)

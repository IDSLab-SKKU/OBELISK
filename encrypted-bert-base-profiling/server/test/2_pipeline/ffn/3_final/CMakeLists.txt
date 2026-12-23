add_library(ffn_final_check STATIC
    src/ffn_final_check.cu
)

target_include_directories(ffn_final_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ffn_final_check PUBLIC
    obelisk_client
    pipeline_ffn_final
)

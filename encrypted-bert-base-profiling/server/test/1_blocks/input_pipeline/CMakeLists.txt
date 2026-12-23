add_library(input_pipeline_check STATIC
    src/input_pipeline_check.cu
)

target_include_directories(input_pipeline_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(input_pipeline_check PUBLIC obelisk_client)

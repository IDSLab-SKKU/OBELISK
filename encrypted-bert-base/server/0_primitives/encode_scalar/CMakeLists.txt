add_library(primitive_encode_scalar STATIC
    src/encode_scalar.cu
)

target_include_directories(primitive_encode_scalar PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(primitive_encode_scalar PUBLIC obelisk_client)

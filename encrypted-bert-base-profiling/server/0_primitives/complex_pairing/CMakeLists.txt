add_library(primitive_complex_pairing STATIC
    src/complex_pairing.cu
)
target_include_directories(primitive_complex_pairing PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(primitive_complex_pairing PUBLIC obelisk_client)

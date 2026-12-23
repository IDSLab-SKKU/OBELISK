add_library(primitive_rope STATIC
    src/rope.cu
)

target_include_directories(primitive_rope PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(primitive_rope PUBLIC obelisk_client)

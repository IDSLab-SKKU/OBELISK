add_library(rope_check STATIC
    src/rope_check.cu
)

target_include_directories(rope_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rope_check PUBLIC
    obelisk_client
    primitive_rope
)

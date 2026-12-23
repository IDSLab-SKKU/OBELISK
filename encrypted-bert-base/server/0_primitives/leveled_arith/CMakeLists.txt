add_library(primitive_leveled_arith STATIC
    src/leveled_arith.cu
)

target_include_directories(primitive_leveled_arith PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(primitive_leveled_arith PUBLIC
    obelisk_client
    primitive_modswitch   # operand alignment
)

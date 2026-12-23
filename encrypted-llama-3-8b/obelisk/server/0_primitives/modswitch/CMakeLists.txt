add_library(primitive_modswitch STATIC
    src/modswitch.cu
)

target_include_directories(primitive_modswitch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(primitive_modswitch PUBLIC obelisk_client)

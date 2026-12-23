add_executable(test_complex_pairing test_complex_pairing.cu)
target_link_libraries(test_complex_pairing PRIVATE
    primitive_complex_pairing
    primitive_modswitch
    obelisk_client
)

add_test(
    NAME    primitive_complex_pairing
    COMMAND $<TARGET_FILE:test_complex_pairing>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

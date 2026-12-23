add_executable(test_modswitch test_modswitch.cu)
target_link_libraries(test_modswitch PRIVATE
    primitive_modswitch
    obelisk_client
)

# Run from the repo root for consistency with other gates
# (this test uses no fixture files).
add_test(
    NAME    primitive_modswitch
    COMMAND $<TARGET_FILE:test_modswitch>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

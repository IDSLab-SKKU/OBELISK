add_executable(test_encode_scalar test_encode_scalar.cu)
target_link_libraries(test_encode_scalar PRIVATE
    primitive_encode_scalar
    obelisk_client
)

add_test(
    NAME    primitive_encode_scalar
    COMMAND $<TARGET_FILE:test_encode_scalar>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

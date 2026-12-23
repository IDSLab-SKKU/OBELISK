add_executable(test_multiply_int_scalar test_multiply_int_scalar.cu)
target_link_libraries(test_multiply_int_scalar PRIVATE
    Phantom
    obelisk_client
)

# Run from the repo root for consistency with other gates.
add_test(
    NAME    primitive_multiply_int_scalar
    COMMAND $<TARGET_FILE:test_multiply_int_scalar>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

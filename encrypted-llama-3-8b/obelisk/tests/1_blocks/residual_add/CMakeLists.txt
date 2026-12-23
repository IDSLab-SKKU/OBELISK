add_executable(test_residual_add test_residual_add.cu)
target_link_libraries(test_residual_add PRIVATE
    block_residual_add
    obelisk_client
)

# Run the test from the repo root so the default fixture path "reference/data" resolves.
add_test(
    NAME    block_residual_add
    COMMAND $<TARGET_FILE:test_residual_add>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

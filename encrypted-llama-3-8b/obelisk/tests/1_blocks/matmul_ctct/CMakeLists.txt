add_executable(test_matmul_ctct test_matmul_ctct.cu)
target_link_libraries(test_matmul_ctct PRIVATE
    block_matmul_ctct
    obelisk_client
    primitive_modswitch
)

add_test(
    NAME    block_matmul_ctct
    COMMAND $<TARGET_FILE:test_matmul_ctct>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

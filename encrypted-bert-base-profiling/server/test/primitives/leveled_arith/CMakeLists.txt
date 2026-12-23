add_executable(test_leveled_arith test_leveled_arith.cu)
target_link_libraries(test_leveled_arith PRIVATE
    primitive_leveled_arith
    primitive_modswitch
    obelisk_client
)

add_test(
    NAME    primitive_leveled_arith
    COMMAND $<TARGET_FILE:test_leveled_arith>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# client/test — client-side tests, one executable per test file.
#
# Run all:        ctest --test-dir build -R '^client_'
# Run one:        ctest --test-dir build -R client_codec --output-on-failure
#
# Ordering note: test_params and test_npy are pure CPU; test_codec builds a
# test_minimal context (seconds); test_ct_io builds a default_preset context
# (N = 2^16, 35 primes — GPU keygen, minutes). ctest runs them in the order
# below, cheapest first, so a broken build fails fast.
#
# Root CMake must add_subdirectory this AFTER thirdparty (Phantom) and
# client (obelisk_client), and call enable_testing().

foreach(name params npy codec ct_io)
    add_executable(client_test_${name} test_${name}.cu)
    target_link_libraries(client_test_${name} PRIVATE obelisk_client)
    add_test(NAME client_${name} COMMAND client_test_${name})
endforeach()

# test_ct_io builds a bootstrap-capable context — generous timeout, serial.
set_tests_properties(client_ct_io PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)

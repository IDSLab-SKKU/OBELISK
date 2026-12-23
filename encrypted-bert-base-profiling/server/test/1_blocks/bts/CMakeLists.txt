# bts_check — hand-runnable BTS round-trip check.
# Exposed as a library so obelisk/main.cu can link it and dispatch via --bts.
# Not registered with CTest because the heavy setup (~9s) makes it unsuited
# to automated runs; if needed in CI later, register at that point.

add_library(bts_check STATIC
    src/bts_check.cu
    src/flb_range_probe.cu
)

target_include_directories(bts_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bts_check PUBLIC block_bts primitive_complex_pairing)

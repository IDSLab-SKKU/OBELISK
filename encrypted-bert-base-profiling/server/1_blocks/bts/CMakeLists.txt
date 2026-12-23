# block_bts — Bootstrap exposed as an OBELISK block.
# obelisk::Bts wraps fhe-mp-cnn's Bootstrapper behind a pImpl so consumers
# don't see the bootstrap library's Bootstrapper.cuh.
#
# The hand-runnable BTS round-trip check lives separately in tests/blocks/bts/
# (it's testing infrastructure, not part of the production API).

add_library(block_bts STATIC
    src/bts.cu
)

target_include_directories(block_bts PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(block_bts PUBLIC obelisk_client fhe_mp_cnn)

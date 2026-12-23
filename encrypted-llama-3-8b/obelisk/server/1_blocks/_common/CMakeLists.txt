# Header-only shared types for blocks/pipelines (e.g. AttentionConfig).
# INTERFACE library — no compiled sources, just exposes include dir to
# whatever links against it.

add_library(obelisk_block_common INTERFACE)
target_include_directories(obelisk_block_common INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

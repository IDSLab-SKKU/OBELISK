# OBELISK — block-by-block CKKS-based secure Transformer inference.
# Each block ships with its own plain-arithmetic reference and accuracy gate.

cmake_minimum_required(VERSION 3.20)

# CUDA arch must be set BEFORE project() — project(... CUDA) otherwise initializes
# CMAKE_CUDA_ARCHITECTURES to a fallback (52) and "if NOT DEFINED" no longer fires.
# 80 = A100, 90 = H200. Override at configure time:
#   cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 89 90 120 CACHE STRING "Target CUDA architectures")
endif()

project(OBELISK
    LANGUAGES C CXX CUDA
    VERSION 0.1.0
)

# --- standards ---
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# --- build config ---
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- CUDA ---
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --default-stream per-thread")

message(STATUS "OBELISK CUDA archs: ${CMAKE_CUDA_ARCHITECTURES}")

# --- output layout ---
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# --- vendored dependencies (phantom-fhe etc.) ---
add_subdirectory(thirdparty)

# --- Tests (CTest must be enabled before any add_test() calls) ---
enable_testing()

# --- OBELISK source tree (production code: blocks, client, pipeline, models) ---
add_subdirectory(obelisk)

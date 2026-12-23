# OBELISK custom build of the `fhe_mp_cnn` target.
#
# Convention: thirdparty/fhe-mp-cnn/  is the pristine vendored source tree
# (MOAI_GPU @ 8b124ae, never edited). This directory holds OBELISK overrides
# and the build definition. When a file exists here at the same relative path
# as in the vendored tree, the override is compiled in place of the vendored
# source. Currently no overrides — the BTS code is consumed as-is.
#
# Library dependency boundary: fhe_mp_cnn depends on Phantom + system NTL/GMP.
# Consumers in OBELISK/obelisk/bts/ link against this and must NOT reach into
# MinicompFunc / MOAI evaluator types directly — they go through the bts/ adapter.

set(FHE_MP_CNN_VENDOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../fhe-mp-cnn")
set(FHE_MP_CNN_PATCH_DIR  "${CMAKE_CURRENT_SOURCE_DIR}")

# --- NTL + GMP (host-side, required by the BTS algorithm) -------------------
find_path(FHE_MP_CNN_NTL_INCLUDE_DIR NAMES NTL/ZZ.h
    PATHS /usr/include /usr/local/include /opt/local/include)
find_library(FHE_MP_CNN_NTL_LIBRARY NAMES ntl libntl.a
    PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib /usr/lib64)

find_path(FHE_MP_CNN_GMP_INCLUDE_DIR NAMES gmp.h
    PATHS /usr/include/x86_64-linux-gnu /usr/include /usr/local/include /opt/local/include)
find_library(FHE_MP_CNN_GMP_LIBRARY NAMES gmp
    PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib /usr/lib64)

if(NOT FHE_MP_CNN_NTL_INCLUDE_DIR OR NOT FHE_MP_CNN_NTL_LIBRARY)
    message(FATAL_ERROR "fhe_mp_cnn requires NTL (apt install libntl-dev).")
endif()
if(NOT FHE_MP_CNN_GMP_INCLUDE_DIR OR NOT FHE_MP_CNN_GMP_LIBRARY)
    message(FATAL_ERROR "fhe_mp_cnn requires GMP (apt install libgmp-dev).")
endif()

message(STATUS "fhe_mp_cnn NTL: ${FHE_MP_CNN_NTL_LIBRARY}")
message(STATUS "fhe_mp_cnn GMP: ${FHE_MP_CNN_GMP_LIBRARY}")

# --- Source list (relative paths under source/) ----------------------------
file(GLOB _vendor_bts_top   CONFIGURE_DEPENDS "${FHE_MP_CNN_VENDOR_DIR}/source/bootstrapping/*.cu")
file(GLOB _vendor_bts_common CONFIGURE_DEPENDS "${FHE_MP_CNN_VENDOR_DIR}/source/bootstrapping/common/*.cu")
set(_vendor_evaluator "${FHE_MP_CNN_VENDOR_DIR}/source/ckks_evaluator_parallel.cu")

set(FHE_MP_CNN_VENDOR_SOURCES ${_vendor_bts_top} ${_vendor_bts_common} ${_vendor_evaluator})

# Resolve overrides: for each vendored source, prefer the patch-dir copy if it exists.
set(FHE_MP_CNN_SOURCES "")
foreach(SRC ${FHE_MP_CNN_VENDOR_SOURCES})
    file(RELATIVE_PATH _rel "${FHE_MP_CNN_VENDOR_DIR}" "${SRC}")
    set(_override "${FHE_MP_CNN_PATCH_DIR}/${_rel}")
    if(EXISTS "${_override}")
        list(APPEND FHE_MP_CNN_SOURCES "${_override}")
        message(STATUS "fhe-mp-cnn-patch override: ${_rel}")
    else()
        list(APPEND FHE_MP_CNN_SOURCES "${SRC}")
    endif()
endforeach()

add_library(fhe_mp_cnn STATIC ${FHE_MP_CNN_SOURCES})

target_include_directories(fhe_mp_cnn PUBLIC
    # Patch include dirs come FIRST so a shadowed *header* (e.g. an
    # instrumented ckks_evaluator_parallel.cuh) wins over the vendored one,
    # mirroring the source-file override semantics above. A header that does
    # not exist in the patch tree simply falls through to the vendored copy.
    "$<BUILD_INTERFACE:${FHE_MP_CNN_PATCH_DIR}/source>"
    "$<BUILD_INTERFACE:${FHE_MP_CNN_PATCH_DIR}/source/bootstrapping>"
    "$<BUILD_INTERFACE:${FHE_MP_CNN_PATCH_DIR}/source/bootstrapping/common>"
    "$<BUILD_INTERFACE:${FHE_MP_CNN_VENDOR_DIR}/source>"
    "$<BUILD_INTERFACE:${FHE_MP_CNN_VENDOR_DIR}/source/bootstrapping>"
    "$<BUILD_INTERFACE:${FHE_MP_CNN_VENDOR_DIR}/source/bootstrapping/common>"
    ${FHE_MP_CNN_NTL_INCLUDE_DIR}
    ${FHE_MP_CNN_GMP_INCLUDE_DIR}
)

target_link_libraries(fhe_mp_cnn PUBLIC
    Phantom
    ${FHE_MP_CNN_NTL_LIBRARY}
    ${FHE_MP_CNN_GMP_LIBRARY}
    m
    pthread
)

# Suppress noise from vendored code so OBELISK builds stay readable.
target_compile_options(fhe_mp_cnn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-w -Xcompiler=-w>
    $<$<COMPILE_LANGUAGE:CXX>:-w>
)

set_target_properties(fhe_mp_cnn PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

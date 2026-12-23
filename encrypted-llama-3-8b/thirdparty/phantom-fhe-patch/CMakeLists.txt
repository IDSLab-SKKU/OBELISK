# OBELISK custom build of the `Phantom` target.
#
# Convention: thirdparty/phantom-fhe/  is the pristine vendored tree (never
# edited). This directory holds OBELISK overrides — when a file exists here
# at the same relative path as in the vendored tree, the override is compiled
# in place of the vendored source. New (purely additive) files can also be
# dropped here and listed below.

set(PHANTOM_VENDOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../phantom-fhe")
set(PHANTOM_PATCH_DIR  "${CMAKE_CURRENT_SOURCE_DIR}")

# Source list mirrors the vendored phantom-fhe's own src/CMakeLists.txt
# (MOAI baseline). Keep this in sync if the vendored tree's source list changes.
set(PHANTOM_REL_SOURCES
    src/context.cu
    src/modulus.cu
    src/batchencoder.cu
    src/prng.cu
    src/polymath.cu
    src/secretkey.cu
    src/rns.cu
    src/rns_base.cu
    src/rns_bconv.cu
    src/scalingvariant.cu
    src/evaluate.cu
    src/fft.cu
    src/ckks.cu
    src/galois.cu
    src/eval_key_switch.cu

    src/ntt/fntt_2d.cu
    src/ntt/ntt_1d.cu
    src/ntt/ntt_keyswitch_old.cu
    src/ntt/intt_2d.cu
    src/ntt/ntt_modup.cu
    src/ntt/ntt_moddown.cu

    src/util/blake2b.cu
    src/util/blake2xb.cu
    src/util/globals.cu
    src/util/hash.cu
    src/util/ntt.cu
    src/util/numth.cu
    src/util/rns.cu
    src/util/uintarith.cu
    src/util/uintarithmod.cu
    src/util/uintarithsmallmod.cu
)

# Resolve each source: prefer the override in this dir if it exists,
# otherwise compile the vendored copy.
set(PHANTOM_SOURCES "")
foreach(REL ${PHANTOM_REL_SOURCES})
    set(_override "${PHANTOM_PATCH_DIR}/${REL}")
    if(EXISTS "${_override}")
        list(APPEND PHANTOM_SOURCES "${_override}")
        message(STATUS "phantom-fhe-patch override: ${REL}")
    else()
        list(APPEND PHANTOM_SOURCES "${PHANTOM_VENDOR_DIR}/${REL}")
    endif()
endforeach()

# Purely additive sources — OBELISK-only files with no vendored counterpart.
# Always compiled from the patch dir. Add new files here when introducing
# OBELISK-specific phantom extensions (e.g. evaluate_int_scalar.cu — the
# `multiply_int_scalar_inplace` primitive added for THOR-style 0-level
# integer scalar mult).
set(PHANTOM_PATCH_ADDITIVE_SOURCES
    src/evaluate_int_scalar.cu
    src/secretkey_seed_compress.cu
    src/secretkey_ragged_digit.cu
    src/secretkey_sse.cu
)
foreach(REL ${PHANTOM_PATCH_ADDITIVE_SOURCES})
    set(_additive "${PHANTOM_PATCH_DIR}/${REL}")
    if(NOT EXISTS "${_additive}")
        message(FATAL_ERROR "phantom-fhe-patch additive source listed but missing: ${REL}")
    endif()
    list(APPEND PHANTOM_SOURCES "${_additive}")
    message(STATUS "phantom-fhe-patch additive: ${REL}")
endforeach()

add_library(Phantom SHARED ${PHANTOM_SOURCES})

# PATCH include dir comes FIRST so override headers (e.g. include/secretkey.h
# with OBELISK's added save_secret_key) shadow the vendored copy. Headers with
# no patch counterpart fall through to the vendored dir as before.
target_include_directories(Phantom PUBLIC
    "$<BUILD_INTERFACE:${PHANTOM_PATCH_DIR}/include>"   # override headers win
    "$<BUILD_INTERFACE:${PHANTOM_VENDOR_DIR}/include>"
)
target_compile_definitions(Phantom PUBLIC PHANTOM_USE_CUDA_PTX)
target_compile_features(Phantom PUBLIC cxx_std_17 cuda_std_17)
target_compile_options(Phantom PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--default-stream per-thread>
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G;-src-in-ptx>
)
set_target_properties(Phantom PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

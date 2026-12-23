# fhe_mp_cnn — CKKS bootstrapping subsystem (FHE-MP-CNN algorithm, phantom port).
#
# Single-tree policy: this IS the effective source (prior GPU port + OBELISK
# overrides already folded in). No overlay mechanism — edit in place.
#
# Consumed via add_subdirectory() from OBELISK; requires the `Phantom` target
# to exist already (this library is a phantom consumer, not standalone).

if (NOT TARGET Phantom)
    message(FATAL_ERROR
        "fhe_mp_cnn: target `Phantom` not found. Add the phantom-fhe subdir "
        "before this one — this tree is not buildable standalone.")
endif ()

# --- NTL + GMP (host-side, required by the BTS algorithm) -------------------
# Cache-overridable for boxes with local installs, e.g.
#   -DFHE_MP_CNN_NTL_INCLUDE_DIR=... -DFHE_MP_CNN_NTL_LIBRARY=...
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

file(GLOB _src        CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")
file(GLOB _src_common CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/common/*.cu")

add_library(fhe_mp_cnn STATIC
    ${_src}
    ${_src_common}
)

target_include_directories(fhe_mp_cnn PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/common>"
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

# Record where NTL and GMP were found in the RPATH of everything that links
# this library. Without it a custom-prefix install builds fine but fails at
# startup on a transitive dependency (NTL pulls in libgf2x), forcing callers to
# set LD_LIBRARY_PATH by hand.
get_filename_component(_ntl_libdir "${FHE_MP_CNN_NTL_LIBRARY}" DIRECTORY)
get_filename_component(_gmp_libdir "${FHE_MP_CNN_GMP_LIBRARY}" DIRECTORY)
# --disable-new-dtags emits DT_RPATH rather than DT_RUNPATH: only DT_RPATH is
# inherited when a dependency resolves ITS own dependencies, which is what a
# transitive library like libgf2x needs.
target_link_options(fhe_mp_cnn INTERFACE
    "LINKER:--disable-new-dtags"
    "LINKER:-rpath,${_ntl_libdir}"
    "LINKER:-rpath,${_gmp_libdir}"
)

# Suppress noise from ported code so OBELISK builds stay readable.
target_compile_options(fhe_mp_cnn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-w -Xcompiler=-w>
    $<$<COMPILE_LANGUAGE:CXX>:-w>
)

set_target_properties(fhe_mp_cnn PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

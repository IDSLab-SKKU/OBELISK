# NOTE: subdir-safe include export — this tree is consumed both standalone
# and via add_subdirectory() from OBELISK, so the include path must be
# relative to THIS directory and PUBLIC on the target (CMAKE_SOURCE_DIR
# would point at the consuming project when built as a subdir).
add_library(Phantom SHARED
        context.cu
        batchencoder.cu
        prng.cu
        polymath.cu
        secretkey.cu
        rns.cu
        rns_base.cu
        rns_bconv.cu
        scalingvariant.cu
        evaluate.cu
        evaluate_int_scalar.cu
        secretkey_seed_compress.cu
        secretkey_sse.cu
        secretkey_io.cu
        alloc_pool.cu
        fft.cu
        ckks.cu
        galois.cu
        eval_key_switch.cu

        ntt/fntt_2d.cu
        ntt/ntt_1d.cu
        ntt/ntt_keyswitch_old.cu
        ntt/intt_2d.cu
        ntt/ntt_modup.cu
        ntt/ntt_moddown.cu

        host/blake2b.cu
        host/blake2xb.cu
        host/globals.cu
        host/hash.cu
        host/modulus.cu
        host/ntt.cu
        host/numth.cu
        host/rns.cu
        host/uintarith.cu
        host/uintarithmod.cu
        host/uintarithsmallmod.cu
)

target_include_directories(Phantom PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>")
target_compile_definitions(Phantom PUBLIC PHANTOM_USE_CUDA_PTX)
target_compile_options(Phantom PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream per-thread>)
target_compile_options(Phantom PRIVATE $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G;-src-in-ptx>)
target_compile_features(Phantom PUBLIC cxx_std_17 cuda_std_17)
set_target_properties(Phantom PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

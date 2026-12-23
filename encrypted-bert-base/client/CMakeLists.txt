# obelisk_client — CKKS client side of the FHE inference pipeline.
#
# In FHE ML inference the client owns:
#   - key generation (secret key, relinearization and rotation keys; no public
#     key is written)
#   - encoding plain values to CKKS plaintexts
#   - encrypting plaintexts to ciphertexts that get fed to the server
#   - decrypting/decoding the server's encrypted output back to plain
#
# What's currently inside:
#   - CkksParams  : tunable parameter struct + presets
#                   (test_minimal, default_preset — the latter is BTS-capable).
#   - CkksContext : owns PhantomContext + encoder + sk + pk; built from
#                   CkksParams. Lazy relin/galois accessors.
#   - npy         : minimal float64 .npy reader for fixture loading in tests.
#   - ct_io       : Phantom ciphertext binary save/load for client→server
#                   data hand-off (obelisk/client/data → obelisk/server/data).

add_library(obelisk_client STATIC
    src/ckks_params.cu
    src/ckks_context.cu
    src/codec.cu
    src/ct_io.cu
    src/encrypt_inputs.cu
    src/npy.cu
)

target_include_directories(obelisk_client PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(obelisk_client PUBLIC Phantom)

# OBELISK source tree.
#
# Top-level organization mirrors the FHE inference split:
#
#   client/   — FHE client side (keys, encoding, encryption, decryption,
#               future input embedding). Owns nothing encrypted; produces
#               ciphertexts for the server side to consume.
#   server/   — code that operates on ciphertexts.
#               Composition order inside: blocks → pipeline → models.
#   tests/    — per-block check libraries + the CLI runner (main.cu).
#               Testing infrastructure, kept beside the production code it
#               exercises.
#
# Composition rule:
#   blocks  may not call other blocks. Composites belong in pipeline/.
#   pipeline composes blocks.
#   models  composes pipeline parts into full transformers.

# --- Client side ------------------------------------------------------------
# Owns keys, encoding/decoding, encryption/decryption, input preprocessing.
# Every server target depends on this.
add_subdirectory(client)

# --- Server side ------------------------------------------------------------
# All encrypted computation: blocks, pipeline composites, full models.
add_subdirectory(server)

# --- Tests ------------------------------------------------------------------
# Check libraries + the CLI runner (target: obelisk).
add_subdirectory(tests)

# Vendored dependencies orchestration.
#
# OBELISK never `add_subdirectory(vendored-dir)` directly — vendored trees
# (phantom-fhe/, fhe-mp-cnn/) are pristine and have no build entry that we
# use. Build definitions live in the *-patch/ siblings, which:
#   1. Define the actual library target (Phantom, fhe_mp_cnn).
#   2. Include vendored sources by absolute path.
#   3. Auto-shadow any vendored source with an override file present here.
#
# To customize a vendored library, drop the modified file into the
# corresponding *-patch/ at the same relative path. See each patch dir's
# README.md.

# --- phantom-fhe (CKKS) -----------------------------------------------------
# Vendor: thirdparty/phantom-fhe/  (MOAI baseline; pristine, never edited)
# Build:  thirdparty/phantom-fhe-patch/  (defines target `Phantom`)
add_subdirectory(phantom-fhe-patch EXCLUDE_FROM_ALL)

# --- fhe-mp-cnn (BTS) -------------------------------------------------------
# Vendor: thirdparty/fhe-mp-cnn/  (MOAI_GPU @ 8b124ae; pristine, never edited)
# Build:  thirdparty/fhe-mp-cnn-patch/  (defines target `fhe_mp_cnn`)
# Algorithm origin: snu-ccl/FHE-MP-CNN.
add_subdirectory(fhe-mp-cnn-patch EXCLUDE_FROM_ALL)

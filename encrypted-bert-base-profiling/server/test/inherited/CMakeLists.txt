# inh_block_check — HE checks of the inherited path's blocks: MOAI LN and THOR GELU
# (relin key only, no bootstrap keys), and the MOAI-row GELU and softmax (the
# softmax mode builds bootstrap keys). Client-role test process; see
# src/inh_block_check.cu. Build: cmake --build <dir> --target inh_block_check.
add_executable(inh_block_check src/inh_block_check.cu)
target_link_libraries(inh_block_check PRIVATE
    obelisk_client
    block_moai_ln
    block_gelu
    block_moai_gelu
    block_moai_softmax
    block_bts
    primitive_modswitch
)

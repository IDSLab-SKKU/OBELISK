# LayerNorm variants — one block per variant per the repository conventions.
#
# bert_ln1  : BERT LN1 path (input L=14, partial-BTS fused around invert_sqrt)
# bert_ln2  : BERT LN2 path (input L=2, additional 768-ct u_i_BTS step)
#
# Both share the algorithm shape but differ in entry level and BTS budget
# (LN1: 2 BTS calls; LN2: ~770). Sibling sub-dirs, no shared sources.
#
# Naming: `bert_` prefix marks these as BERT-specific; other normalization
# variants would live as sibling sub-dirs (one block per variant).

add_subdirectory(bert_ln1)
add_subdirectory(bert_ln2)
add_subdirectory(bert_ln2_wide)
add_subdirectory(moai_ln)        # (4,21,1) inherited path (OBELISK_INHERITED=1)

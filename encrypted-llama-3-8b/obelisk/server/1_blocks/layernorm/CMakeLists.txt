# LayerNorm variants — one block per variant.
#
# bert_ln1  : BERT LN1 path (input L=14, partial-BTS fused around invert_sqrt)
# bert_ln2  : BERT LN2 path (input L=2, additional 768-ct u_i_BTS step)
#
# Both share the algorithm shape but differ in entry level and BTS budget
# (LN1: 2 BTS calls; LN2: ~770). Sibling sub-dirs, no shared sources.
#
# Naming: `bert_` prefix marks these as BERT-specific; future LLaMA RMSNorm
# variants live as sibling sub-dirs (e.g. `llama_rmsnorm/`).

add_subdirectory(bert_ln1)
add_subdirectory(bert_ln2)
add_subdirectory(bert_ln2_wide)

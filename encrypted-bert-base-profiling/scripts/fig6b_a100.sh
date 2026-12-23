#!/usr/bin/env bash
# Figure 6 panel (b) on an A100: OBELISK (base) = R6, + PiP = R7, + HRC = R8, clean timing,
# layers 0 and 1 each (the fastest counts, Appendix E), as the ladder rows.
# Usage: bash scripts/fig6b_a100.sh   (env as in step_common.sh; scripts/a100_chain.sh builds first)
. "$(dirname "${BASH_SOURCE[0]}")/step_common.sh"
log "begin A100 (driver $(nvidia-smi -i "$GPU" --query-gpu=driver_version --format=csv,noheader))"
rowenv R6; rowenv R7; rowenv R8
for tag in R8 R7 R6; do keygen $tag; layer $tag 0; layer $tag 1; done
rm -rf "$H"
log "done"; touch "$OUT/DONE"

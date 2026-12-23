#!/usr/bin/env bash
# Figure 5 on the H200 (the machine of the Table 4 ladder).
# (b) HRC one group at a time, PiP on, clean layer-0 timing (no TABLE3), as the ladder rows:
#     R7 (HRC off) -> D1 (+ paired bootstraps: BTS_PAIRED, HEINV_PAIR, SM2_HEINV_PAIR) -> D2 (+ SM.V complex) -> R8 (+ QK^T = OBELISK)
# (a) PiP split, HRC on, TABLE3 live peak at layer 1 (steady state, as Tables 1-3):
#     Cattn = R8 with FFN_CHUNK_K=3072 (attention tiled, FFN untiled)
#     Cnone = R8 with every PiP switch of ladder_env.sh R6 off (attention and FFN untiled)
#     (FFN tiled only = Table 3 untiled M=12, scripts/tab3_h200.sh; both = Tables 1-3: not re-run)
# Usage: bash scripts/fig5_h200.sh   (env as in step_common.sh)
. "$(dirname "${BASH_SOURCE[0]}")/step_common.sh"
log "begin H200 (driver $(nvidia-smi -i "$GPU" --query-gpu=driver_version --format=csv,noheader))"
rowenv R7; rowenv R8
mkenv D1 R7 BTS_PAIRED=1 HEINV_PAIR=1 SM2_HEINV_PAIR=1
mkenv D2 D1 SMV_COMPLEX=1
mkenv Cattn R8 FFN_CHUNK_K=3072
mkenv Cnone R8 FUSED_HEADS_PER_ITER=12 FFN_CHUNK_K=3072 QKT_CONSUME=0 FUSED_WO_PERHEAD=0 FUSED_ACC_IN_PLACE=0 \
      FUSED_V_LATE=0 ATTN_HEAD_TRIM=0 FFN_CHUNK_TRIM=0 ATTN_REDERIVE=0 FFN_REDERIVE=0 BTS_PAIRED_STREAM=0 \
      BTS_PAIR_TRIM=0 BTS_OUTPUT_POOL=0 BTS_KEY_PRUNE=0
for tag in R7 D1 D2 R8; do keygen $tag; layer $tag 0; done
for tag in Cattn Cnone; do keygen $tag; layer $tag 0 OBELISK_TABLE3=1; layer $tag 1 OBELISK_TABLE3=1; done
rm -rf "$H"
log "done"; touch "$OUT/DONE"

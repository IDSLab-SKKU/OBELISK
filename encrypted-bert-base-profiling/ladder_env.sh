#!/usr/bin/env bash
# The environment of one timing-ladder row (README.md), as shell lines to eval.
#
#   ./ladder_env.sh R1..R8 [task] [--measure]
#   eval "$(./ladder_env.sh R3 mrpc)" && ./run.sh cascade mrpc
#
# R8 is exactly `./run.sh print-env <task>` (the final configuration). Each row
# below R8 turns one category back off, cumulatively:
#   R7 HRC off   R6 PiP off   R5 budget (2,21,1)   R4 MOAI operators
#   R3 encode template off   R2 cumulative stride key off   R1 fused Pt x Ct off
# The output first unsets every OBELISK_* variable and run.sh's GD/SM2FIX/SSE/HEAD,
# so rows never leak into each other. --measure adds OBELISK_STEP_PRELOAD=1 (no
# disk read inside the layer timer), the same in every row.
set -euo pipefail
ROW=${1:-}; TASK=${2:-mrpc}; MEASURE=${3:-}
case "$ROW" in R[1-8]) ;; *) echo "usage: $0 R1..R8 [task] [--measure]" >&2; exit 2 ;; esac
[ -z "$MEASURE" ] || [ "$MEASURE" = "--measure" ] || { echo "unknown option $MEASURE" >&2; exit 2; }
N=${ROW#R}
cd "$(dirname "${BASH_SOURCE[0]}")"

# R8: the final configuration as run.sh sets it, from a clean environment.
declare -A E
while IFS='=' read -r k v; do
    [[ $k == OBELISK_* ]] && E[$k]=$v
done < <(env -i PATH="$PATH" HOME="${HOME:-/}" bash run.sh print-env "$TASK")
[ "${#E[@]}" -gt 0 ] || { echo "run.sh print-env $TASK gave nothing" >&2; exit 1; }

set_kv() { E[OBELISK_$1]=$2; }
del_k()  { unset "E[OBELISK_$1]"; }

if [ "$N" -le 7 ]; then   # HRC off
    set_kv QKT_COMPLEX 0; set_kv SMV_COMPLEX 0; set_kv SM2_HEINV_PAIR 0
    set_kv BTS_PAIRED 0;  set_kv HEINV_PAIR 0
fi
if [ "$N" -le 6 ]; then   # PiP off (lifetime, granularity, residency, Galois key set)
    set_kv FUSED_HEADS_PER_ITER 12; set_kv FFN_CHUNK_K 3072
    for k in QKT_CONSUME FUSED_WO_PERHEAD FUSED_ACC_IN_PLACE FUSED_V_LATE ATTN_HEAD_TRIM \
             FFN_CHUNK_TRIM ATTN_REDERIVE FFN_REDERIVE BTS_PAIRED_STREAM BTS_PAIR_TRIM \
             BTS_OUTPUT_POOL BTS_KEY_PRUNE; do set_kv "$k" 0; done
fi
if [ "$N" -le 5 ]; then   # budget (B,L,alpha) = (.,21,1)
    set_kv SWEEP_REMAINING 20; set_kv SWEEP_ALPHA 1
fi
if [ "$N" -le 4 ]; then   # MOAI operators: LN, GELU, softmax, four full-width BTS
    set_kv INHERITED 1; set_kv INH_GELU moai; set_kv INH_SOFTMAX moai; set_kv INH_LN_VSCALE 1
fi
if [ "$N" -le 3 ]; then set_kv ENCODE_TEMPLATE 0; fi                   # encode template off
if [ "$N" -le 2 ]; then set_kv QKT_ONESHOT 1; set_kv SMV_ONESHOT 1; fi  # stride key off
if [ "$N" -le 1 ]; then set_kv MATMUL_VANILLA 1; fi                   # fused Pt x Ct off
[ -z "$MEASURE" ] || set_kv STEP_PRELOAD 1

echo 'for v in $(env | grep -o "^OBELISK_[A-Z0-9_]*"); do unset "$v"; done; unset GD SM2FIX SSE HEAD'
for k in $(printf '%s\n' "${!E[@]}" | LC_ALL=C sort); do
    echo "export $k=${E[$k]}"
done

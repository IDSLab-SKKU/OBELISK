# step_common.sh: shared helpers for fig5_h200.sh, fig6b_a100.sh and a100_table12.sh (sourced, never run).
# Env: TREE (this tree; default the parent of scripts/), BIN (default $TREE/build/bin/obelisk), FIX (optional prepared
#      MRPC fixtures: mrpc/folded_12L, mrpc/cascade_ref, bert_base; unset: the tree's own server/data),
#      OUT (results; default $TREE/results_fig5), GPU (0).
set -u
GPU=${GPU:-0}
CUR=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CBIN=${BIN:-$CUR/build/bin/obelisk}
FIX=${FIX:-}
OUT=${OUT:-$CUR/results_fig5}
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
D=$CUR/server/data
H=$D/mrpc/he_chain
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/run.log"; }
mkdir -p "$D/mrpc"
if [ -n "$FIX" ]; then
    [ -e "$D/mrpc/folded_12L" ] || ln -s "$FIX/mrpc/folded_12L" "$D/mrpc/folded_12L"
    [ -e "$D/mrpc/cascade_ref" ] || ln -s "$FIX/mrpc/cascade_ref" "$D/mrpc/cascade_ref"
    [ -e "$D/bert_base" ] || ln -s "$FIX/bert_base" "$D/bert_base"
fi
rowenv() { (cd "$CUR" && ./ladder_env.sh "$1" mrpc) > "$OUT/env_$1.sh" || { log "ladder_env $1 failed"; exit 1; }; }
mkenv() {   # mkenv <name> <base> KEY=VAL ...  (KEY without the OBELISK_ prefix)
    local name=$1 base=$2; shift 2
    cp "$OUT/env_$base.sh" "$OUT/env_$name.sh"
    for kv in "$@"; do echo "export OBELISK_$kv" >> "$OUT/env_$name.sh"; done
}
keygen() {  # keygen <tag>
    local tag=$1
    rm -rf "$H"; mkdir -p "$H/ct"
    ( set +u; source "$OUT/env_$tag.sh"; export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1
      cd "$CUR" && "$CBIN" --bert-keygen --task mrpc && "$CBIN" --bert-encrypt-input --task mrpc ) > "$OUT/${tag}_keygen.log" 2>&1
    log "$tag keygen rc=$? galois=$(grep -o -E '[0-9]+ Galois keys' "$OUT/${tag}_keygen.log" | head -1)"
}
layer() {   # layer <tag> <i> [KEY=VAL ...]: one --bert-step process; server time (s) and peak (GiB) from layer<i>_server.txt
    local tag=$1 i=$2; shift 2
    rm -f "$H/layer${i}_server.txt"
    nvidia-smi -i "$GPU" --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader >> "$OUT/${tag}_L${i}_clock.txt"
    ( set +u; source "$OUT/env_$tag.sh"; export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1
      for kv in "$@"; do export "$kv"; done
      cd "$CUR" && exec "$CBIN" --bert-step "$i" --task mrpc ) > "$OUT/${tag}_L${i}.log" 2>&1
    local rc=$?
    cp "$H/layer${i}_server.txt" "$OUT/${tag}_L${i}_server.txt" 2>/dev/null
    log "$tag L$i rc=$rc server=$(cat "$H/layer${i}_server.txt" 2>/dev/null) qkt=$(grep -E '\[table3\] QK\^T' "$OUT/${tag}_L${i}.log" | head -1 | awk '{print $6}') gelu=$(grep -E '\[table3\] GELU' "$OUT/${tag}_L${i}.log" | head -1 | awk '{print $6}')"
}

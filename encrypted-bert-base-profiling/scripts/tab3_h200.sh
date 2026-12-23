#!/usr/bin/env bash
# Table 3 on an H200 SXM: this tree's final configuration (ladder_env.sh R8), SSE on. Profiled server step with
# OBELISK_TABLE3=1 (OBELISK_DETPEAK=1 and OBELISK_SINGLE_LAYER_TRACE=1 are set as in the run; this build does not read
# them), deployed M=1 (default) against untiled M=12 (OBELISK_FUSED_HEADS_PER_ITER=12). Layers 0 and 1, so the
# deployed row can match Table 2's 12-layer maximum (layers 1-11). Order: L0 deployed, L0 untiled, L1 untiled,
# L1 deployed (layer-1 runs read the layer-0 output; M is an exact reassociation). Client decryption after each
# step checks the output.
# Usage: bash scripts/tab3_h200.sh
# Env: TREE, BIN (default $TREE/build/bin/obelisk), FIX (optional prepared MRPC fixtures), OUT (default
#      $TREE/results_tab3), GPU (0)
set -u
GPU=${GPU:-0}
CUR=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CBIN=${BIN:-$CUR/build/bin/obelisk}
FIX=${FIX:-}
OUT=${OUT:-$CUR/results_tab3}
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/run.log"; }
snap() { echo "$1 $(nvidia-smi -i "$GPU" --query-gpu=index,name,driver_version,memory.used --format=csv,noheader)" >> "$OUT/nvsmi.txt"; }

D=$CUR/server/data
H=$D/mrpc/he_chain
mkdir -p "$D/mrpc"
if [ -n "$FIX" ]; then
    [ -e "$D/mrpc/folded_12L" ] || ln -s "$FIX/mrpc/folded_12L" "$D/mrpc/folded_12L"
    [ -e "$D/mrpc/cascade_ref" ] || ln -s "$FIX/mrpc/cascade_ref" "$D/mrpc/cascade_ref"
    [ -e "$D/bert_base" ] || ln -s "$FIX/bert_base" "$D/bert_base"
fi
(cd "$CUR" && ./ladder_env.sh R8 mrpc) > "$OUT/env_cur.sh" || { log "ladder_env failed"; exit 1; }

cur_env() { set +u; source "$OUT/env_cur.sh"; export OBELISK_SSE=1 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1; }

step() {   # step <tag> <layer> <heads per iter>
    local tag=$1 i=$2 m=$3
    rm -f "$H/layer${i}_server.txt" "$H/layer${i}_he_n.npy" "$H/layer${i}_he_a.npy"
    snap "$tag"; log "$tag start (layer $i, M=$m)"
    ( cur_env; export OBELISK_TABLE3=1 OBELISK_DETPEAK=1 OBELISK_SINGLE_LAYER_TRACE=1 OBELISK_FUSED_HEADS_PER_ITER=$m
      cd "$CUR" && exec "$CBIN" --bert-step "$i" --task mrpc ) > "$OUT/${tag}.log" 2>&1
    log "$tag rc=$?"
    [ -f "$H/layer${i}_server.txt" ] && cp "$H/layer${i}_server.txt" "$OUT/${tag}_server.txt"
    ( cur_env; cd "$CUR" && exec "$CBIN" --bert-decrypt-layer "$i" --task mrpc ) > "$OUT/${tag}_dec.log" 2>&1
    log "$tag decrypt rc=$?"
    touch "$OUT/${tag}_DONE"
}

log "begin (GPU $GPU, driver $(nvidia-smi -i "$GPU" --query-gpu=driver_version --format=csv,noheader))"
rm -rf "$H"; mkdir -p "$H/ct"
( cur_env; cd "$CUR" && "$CBIN" --bert-keygen --task mrpc && "$CBIN" --bert-encrypt-input --task mrpc ) > "$OUT/keygen.log" 2>&1
log "keygen rc=$?"
du -sb "$H/eval_keys" > "$OUT/eval_keys_bytes.txt" 2>/dev/null
step L0_m1  0 1
step L0_m12 0 12
step L1_m12 1 12
step L1_m1  1 1
rm -rf "$H"
log "done"
touch "$OUT/DONE"

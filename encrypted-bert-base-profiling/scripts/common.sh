#!/usr/bin/env bash
# common.sh: functions shared by h200_session.sh, a100_session.sh, rtxpro6000_table2.sh and rtx4090_table2.sh.
# Sourced, never run. The caller sets, before sourcing:
#   TREE   this source tree (encrypted-bert-base-profiling/); default: the parent of scripts/
#   WORK   scratch for the build; default $TREE/work
#   RES    results; every step writes RES/<step>/ (status, host.txt, env, logs, nvsmi.csv, load.tsv, layers.tsv)
#   GPU    physical GPU index (nvidia-smi order) this session times on
# Optional:
#   FIX         directory with prepared MRPC fixtures (mrpc/folded_12L, mrpc/cascade_ref, bert_base), linked into
#               the tree; unset: the tree's own server/data, prepared as in encrypted-bert-base/README.md ("Run")
#   PYBIN       python with numpy (run.sh's divergence check) and datasets (run.sh's scoring)
#   CHAIN_ROOT  put the tree's he_chain on this local directory
#   LOAD_THR    1-min load average above which a timed layer counts as disturbed (default 16)
#   SHARED_HOST=1   shared server: wait for other processes to leave the GPU before each layer
#   WAIT_GPU_MIN  how long to wait for that (default 30)
#   PRELOAD     0|1: OBELISK_STEP_PRELOAD for the timed rows. Every timing in the paper used PRELOAD=0 (the default).
#
# Step return codes: 0 done, 10 skipped, anything else failed.
# Keys and ciphertexts: the he_chain is deleted when a step closes, whatever its result.

TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=${WORK:-$TREE/work}
LADDER=$TREE
FIX=${FIX:-}
BUILD_LAD=${BUILD_LAD:-$WORK/build}
BIN_LAD=$BUILD_LAD/bin/obelisk
TREES=("$LADDER")
PRELOAD=${PRELOAD:-0}
CUR_STEP=""
SD=""
STEP_NOTE=""
MYSID=$(ps -o sid= -p $$ 2>/dev/null | tr -d ' ')
mkdir -p "$RES" "$WORK"

c_now() { date -u '+%F %T UTC'; }
CHILD=""
bg_wait() { CHILD=$!; wait "$CHILD"; local rc=$?; CHILD=""; return $rc; }   # "cmd & bg_wait": a signal reaches the trap at once
kill_tree() { local c; for c in $(pgrep -P "$1" 2> /dev/null); do kill_tree "$c"; done; kill -TERM "$1" 2> /dev/null; }   # by PID
c_log() { local m; m="$(c_now) $*"; echo "$m"; echo "$m" >> "$RES/session.log"; }

# ---------------------------------------------------------------- status files
st_get() { local f="$RES/$1/status"; if [ -f "$f" ]; then awk 'NR==1{print $1}' "$f"; else echo none; fi; }
st_set() { local s=$1 state=$2; shift 2; mkdir -p "$RES/$s"; echo "$state $(c_now) $*" > "$RES/$s/status"; }
st_line() { local f="$RES/$1/status"; if [ -f "$f" ]; then head -1 "$f"; else echo "none"; fi; }

# ---------------------------------------------------------------- host snapshot and samplers
host_snapshot() {
    echo "date        $(c_now)"
    echo "kernel      $(uname -r)"
    echo "os          $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")"
    echo "cpu         $(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | sed 's/^ *//') x $(nproc)"
    echo "mem         $(awk '/^MemTotal:/{printf "%.1f GiB", $2/1048576}' /proc/meminfo) total, $(awk '/^MemAvailable:/{printf "%.1f GiB", $2/1048576}' /proc/meminfo) available"
    echo "loadavg     $(cat /proc/loadavg)"
    echo "gpu         $(nvidia-smi -i "$GPU" --query-gpu=index,name,driver_version,power.limit,power.max_limit,clocks.max.sm,memory.total,compute_cap --format=csv,noheader 2>&1)"
    echo "gpu apps    $(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | paste -sd';' -)"
    echo "nvcc        $(command -v nvcc >/dev/null && nvcc --version | tail -1)"
    echo "preload     ${PRELOAD:-unset}"
    local b
    for b in "$BIN_LAD" "$BUILD_LAD/bin/inh_block_check"; do
        [ -f "$b" ] && echo "binary      $(sha256sum "$b" | cut -d' ' -f1)  $(basename "$b")"
    done
    return 0
}

load_loop() {   # load_loop <out.tsv>: every 10 s the load, free host memory, compute apps on $GPU, top CPU users
    local out=$1 l1 l5 rest ma mt apps a p sid na nf nu top
    printf 'epoch\tload1\tload5\tmemavail_gib\tmemtotal_gib\tgpu_apps\tforeign\tunknown\tapps\ttop_cpu\n' > "$out"
    while :; do
        read -r l1 l5 rest < /proc/loadavg
        ma=$(awk '/^MemAvailable:/{printf "%.1f", $2/1048576}' /proc/meminfo)
        mt=$(awk '/^MemTotal:/{printf "%.1f", $2/1048576}' /proc/meminfo)
        apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
               | tr -d ' ' | grep -E '^[0-9]+,' | paste -sd';' -)
        na=0; nf=0; nu=0
        for a in ${apps//;/ }; do
            na=$((na + 1)); p=${a%%,*}
            sid=$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')
            if [ -z "$sid" ]; then nu=$((nu + 1)); elif [ "$sid" != "$MYSID" ]; then nf=$((nf + 1)); fi
        done
        top=$(top -b -n 1 -w 256 2>/dev/null | awk 'NR>7 && NR<=12 {printf "%s:%s:%s:%s;", $1, $2, $9, $12}')
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$l1" "$l5" "$ma" "$mt" "$na" "$nf" "$nu" \
            "${apps:--}" "${top:--}" >> "$out"
        sleep 10
    done
}

samplers_start() {
    local d=$1
    nvidia-smi -i "$GPU" --query-gpu=timestamp,index,name,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used,memory.total \
        --format=csv -l 10 > "$d/nvsmi.csv" 2>&1 9>&- &      # fd 9 is the session lock: samplers must not hold it
    echo $! > "$d/.pid_nvsmi"
    load_loop "$d/load.tsv" 9>&- &
    echo $! > "$d/.pid_load"
}

samplers_stop() {
    local d=$1 f p
    for f in "$d/.pid_nvsmi" "$d/.pid_load"; do
        [ -f "$f" ] || continue
        p=$(cat "$f")
        kill "$p" 2>/dev/null
        wait "$p" 2>/dev/null
        rm -f "$f"
    done
}

foreign_gpu_apps() {
    local n=0 p sid
    for p in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
        sid=$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')
        [ -n "$sid" ] && [ "$sid" != "$MYSID" ] && n=$((n + 1))
    done
    echo "$n"
}

wait_gpu_free() {   # shared servers: hold the next layer while another process is on our GPU
    [ "${SHARED_HOST:-0}" = 1 ] || return 0
    local t=0 nf
    while :; do
        nf=$(foreign_gpu_apps)
        [ "$nf" = 0 ] && return 0
        if [ $t -ge $(( ${WAIT_GPU_MIN:-30} * 6 )) ]; then
            c_log "GPU $GPU still has $nf foreign process(es) after ${WAIT_GPU_MIN:-30} min: going on (the layer will be flagged)"
            return 0
        fi
        [ $((t % 30)) = 0 ] && c_log "GPU $GPU has $nf foreign process(es): waiting"
        sleep 10; t=$((t + 1))
    done
}

# ---------------------------------------------------------------- steps
step_open() {
    local s=$1 d="$RES/$1" n=1
    if [ -d "$d" ]; then
        while [ -e "$d.attempt$n" ]; do n=$((n + 1)); done
        mv "$d" "$d.attempt$n"
    fi
    mkdir -p "$d"
    SD=$d; CUR_STEP=$s; STEP_NOTE=""
    st_set "$s" running "pid $$"
    host_snapshot > "$d/host.txt" 2>&1
    samplers_start "$d"
    c_log "step $s: start"
}

step_close() {
    local s=$1 rc=$2
    samplers_stop "$SD"
    if [ -f "$SD/layers_raw.tsv" ]; then annotate_layers "$SD/layers_raw.tsv" "$SD/load.tsv" > "$SD/layers.tsv"; fi
    chains_clean
    case $rc in
        0)  st_set "$s" "done" "$STEP_NOTE" ;;
        10) st_set "$s" skipped "$STEP_NOTE" ;;
        *)  st_set "$s" failed "rc=$rc $STEP_NOTE" ;;
    esac
    c_log "step $s: $(st_line "$s")"
    CUR_STEP=""
}

on_exit() {   # interrupted inside a step: stop the samplers, delete keys and ciphertexts, mark the step failed
    if [ -n "$CUR_STEP" ]; then
        if [ -n "$CHILD" ]; then kill_tree "$CHILD"; sleep 3; fi
        local f lg
        for f in "$SD"/*_cascade.out; do
            [ -f "$f" ] || continue
            lg=$(grep -o '/tmp/obelisk_mrpc_[0-9_]*\.log' "$f" | head -1)
            if [ -n "$lg" ] && [ -f "$lg" ]; then cp "$lg" "${f%_cascade.out}_steps.log"; rm -f "$lg"; fi
        done
        samplers_stop "$SD"
        chains_clean
        st_set "$CUR_STEP" failed "interrupted $STEP_NOTE"
        c_log "step $CUR_STEP: interrupted"
    fi
}

# ---------------------------------------------------------------- he_chain handling
chain_dir_of() { echo "$1/server/data/mrpc/he_chain"; }

chain_prepare() {   # he_chain of tree $1 as an empty directory (on CHAIN_ROOT when set)
    local p; p=$(chain_dir_of "$1")
    if [ -n "${CHAIN_ROOT:-}" ]; then
        local t="$CHAIN_ROOT/$(basename "$1")"
        mkdir -p "$t"
        ln -sfn "$t" "$p"
    else
        mkdir -p "$p"
    fi
}

chain_clean_tree() {   # delete tree $1's he_chain (keys, eval keys, ciphertexts, decrypted outputs)
    local p t; p=$(chain_dir_of "$1")
    if [ -L "$p" ]; then
        t=$(readlink -f "$p")
        case "$t" in
            "${CHAIN_ROOT:-/nonexistent}"/?*) rm -rf -- "$t" ;;
            *) c_log "refusing to delete he_chain target $t (outside CHAIN_ROOT)" ;;
        esac
        rm -f -- "$p"
    elif [ -e "$p" ]; then
        rm -rf -- "$p"
    fi
}

chains_clean() {
    local t
    for t in "${TREES[@]}"; do [ -d "$t" ] && chain_clean_tree "$t"; done
}

tree_setup() {   # point a source tree at the prepared fixtures (folded weights, layer-0 input, coefficient tables)
    local t=$1 d
    d="$t/server/data"
    mkdir -p "$d/mrpc"
    if [ -n "$FIX" ]; then
        [ -e "$d/mrpc/folded_12L" ] || ln -s "$FIX/mrpc/folded_12L" "$d/mrpc/folded_12L"
        [ -e "$d/mrpc/cascade_ref" ] || ln -s "$FIX/mrpc/cascade_ref" "$d/mrpc/cascade_ref"
        [ -e "$d/bert_base" ] || ln -s "$FIX/bert_base" "$d/bert_base"
    fi
    local f
    for f in "$d/mrpc/folded_12L/pooler_W_folded.npy" "$d/mrpc/cascade_ref/embedding.npy" "$d/mrpc/cascade_ref/mask.npy" \
             "$d/mrpc/softmax_exp_c.npy" "$d/bert_base/layer0/weights/thor_gelu_p1_coeffs.npy" \
             "$d/bert_base/layer0/weights/invsqrt_cheb_coeffs.npy" "$d/gd_tables/bts1_dc_mrpc.npy" \
             "$d/sm2fix/sm2_exp_coeffs.txt"; do
        [ -f "$f" ] || { c_log "tree_setup: missing $f"; return 1; }
    done
}

# ---------------------------------------------------------------- environments
row_env() {   # row_env <R1..R8> <out> [KEY=VAL ...]: the row's env as lines to source
    local row=$1 out=$2 kv
    shift 2
    case $row in
        R[1-8]) (cd "$LADDER" && ./ladder_env.sh "$row" mrpc) > "$out" || return 1 ;;
        *) echo "row_env: unknown row $row" >&2; return 2 ;;
    esac
    for kv in "$@"; do [ -n "$kv" ] && echo "export $kv" >> "$out"; done
    { echo "export OMP_NUM_THREADS=1"
      echo "export CUDA_DEVICE_ORDER=PCI_BUS_ID"
      echo "export CUDA_VISIBLE_DEVICES=$GPU"; } >> "$out"
}

preload_value() { echo "${PRELOAD:-0}"; }
preload_kv() { [ "$(preload_value)" = 1 ] && echo "OBELISK_STEP_PRELOAD=1"; return 0; }

keykind_of() {   # keykind_of <tree> <envfile>: run.sh's KEYKIND under that env
    ( set +u; source "$2" > /dev/null 2>&1; cd "$1" && bash run.sh print-env mrpc 2> /dev/null | sed -n 's/^KEYKIND=//p' )
}

# ---------------------------------------------------------------- client and server processes
keygen_encrypt() {   # keygen_encrypt <tree> <bin> <envfile> <tag> <expected Galois keys|-> [noenc]
    local tree=$1 bin=$2 envf=$3 tag=$4 expect=$5 noenc=${6:-} log kk ng gib du t0 t1 hc
    log="$SD/${tag}_keygen.log"
    hc=$(chain_dir_of "$tree")
    chain_clean_tree "$tree"
    chain_prepare "$tree"
    kk=$(keykind_of "$tree" "$envf")
    t0=$(date +%s)
    ( set +u; source "$envf"; cd "$tree" && exec "$bin" --bert-keygen --task mrpc ) > "$log" 2>&1 &
    if ! bg_wait || ! grep -q '\[bert-keygen\] PASS' "$log"; then c_log "$tag: keygen failed (see $log)"; return 1; fi
    t1=$(date +%s)
    echo "$kk" > "$hc/keys/secret_key.kind"
    ng=$(sed -n 's/.*(\([0-9][0-9]*\) Galois keys.*/\1/p' "$log" | tail -1)
    gib=$(sed -n 's/.*; \([0-9.][0-9.]*\) GiB).*/\1/p' "$log" | tail -1)
    du=$(du -sb "$hc/eval_keys" 2> /dev/null | cut -f1)
    [ -f "$SD/keys.tsv" ] || printf 'tag\tkeykind\tgalois\tevk_gib_logged\tevk_bytes\tkeygen_wall_s\n' > "$SD/keys.tsv"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$kk" "${ng:-?}" "${gib:-?}" "${du:-?}" "$((t1 - t0))" >> "$SD/keys.tsv"
    if [ "$expect" != "-" ] && [ "${ng:-}" != "$expect" ]; then
        c_log "$tag: expected $expect Galois keys, keygen made ${ng:-?}"
        return 2
    fi
    [ -n "$noenc" ] && return 0
    ( set +u; source "$envf"; cd "$tree" && exec "$bin" --bert-encrypt-input --task mrpc ) >> "$log" 2>&1 &
    bg_wait || { c_log "$tag: input encryption failed (see $log)"; return 1; }
    return 0
}

run_layers() {   # run_layers <tree> <bin> <envfile> <tag> <layer...>: one --bert-step process per layer
    local tree=$1 bin=$2 envf=$3 tag=$4 i rc t0 t1 log rec secs gib keys nk hc
    shift 4
    hc=$(chain_dir_of "$tree")
    [ -f "$SD/layers_raw.tsv" ] || printf 'step\ttag\tlayer\tsecs\tpeak_gib\tkey_load_s\tt_start\tt_end\tgalois_loaded\trc\n' > "$SD/layers_raw.tsv"
    for i in "$@"; do
        if [ -f "$RES/STOP" ]; then c_log "$tag: STOP file before layer $i"; return 3; fi
        wait_gpu_free
        rec="$hc/layer${i}_server.txt"
        rm -f "$rec"
        log="$SD/${tag}_L${i}.log"
        t0=$(date +%s)
        ( set +u; source "$envf"; cd "$tree" && exec "$bin" --bert-step "$i" --task mrpc ) > "$log" 2>&1 &
        bg_wait; rc=$?
        t1=$(date +%s)
        secs=""; gib=""; keys=""
        [ -f "$rec" ] && read -r secs gib keys < "$rec"
        nk=$(sed -n 's/^\[bts-keys\] \([0-9][0-9]*\) Galois keys loaded.*/\1/p' "$log" | tail -1)
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$CUR_STEP" "$tag" "$i" "${secs:-NA}" "${gib:-NA}" "${keys:-NA}" \
            "$t0" "$t1" "${nk:-NA}" "$rc" >> "$SD/layers_raw.tsv"
        c_log "$tag layer $i: rc=$rc secs=${secs:-NA} peak=${gib:-NA} GiB keys=${nk:-NA} wall=$((t1 - t0)) s"
        if [ $rc -ne 0 ] || [ -z "$secs" ]; then return 1; fi
    done
    return 0
}

layer_secs() {   # layer_secs <layers tsv> <tag> <layer>: the fastest time of that tag/layer
    awk -F'\t' -v t="$2" -v l="$3" 'NR>1 && $2==t && $3==l && $4!="NA" { if (m=="" || $4+0<m) m=$4+0 } END { print (m==""?"NA":m) }' "$1"
}

annotate_layers() {   # annotate_layers <layers_raw.tsv> <load.tsv>: add load and foreign-GPU statistics per layer window
    local lf=${2:-}
    [ -s "$lf" ] || lf=/dev/null
    awk -F'\t' -v OFS='\t' -v thr="${LOAD_THR:-16}" -v lf="$lf" '
        FILENAME==lf { if (FNR>1) { n++; E[n]=$1; L[n]=$2; M[n]=$4; F[n]=$7 } next }
        FNR==1 { print $0, "load1_mean", "load1_max", "memavail_min_gib", "foreign_max", "disturbed"; next }
        { s=0; c=0; mx=0; mm=-1; fm=0
          for (i=1; i<=n; i++) if (E[i]>=$7 && E[i]<=$8) {
              s+=L[i]; c++; if (L[i]+0>mx) mx=L[i]+0; if (mm<0 || M[i]+0<mm) mm=M[i]+0; if (F[i]+0>fm) fm=F[i]+0 }
          mean=(c ? s/c : -1)
          d=(fm>0 || (c && mean>thr)) ? 1 : 0
          print $0, sprintf("%.2f", mean), mx, mm, fm, d }' "$lf" "$1"
}

ts_lines() { local line; while IFS= read -r line; do printf '%(%s)T %s\n' -1 "$line"; done; }

# ---------------------------------------------------------------- 12-layer cascade (Table 1/2 protocol)
table12_run() {   # table12_run <tree> <build dir> <envfile> <tag>: ./run.sh cascade mrpc under the env, all parsed
    local tree=$1 bdir=$2 envf=$3 tag=$4 out rc lg hc
    out="$SD/${tag}_cascade.out"
    hc=$(chain_dir_of "$tree")
    chain_clean_tree "$tree"
    chain_prepare "$tree"
    c_log "$tag: ./run.sh cascade mrpc (12 layers, MRPC val[0:256])"
    { ( set +u; source "$envf"; cd "$tree" || exit 1
        export BUILD_DIR="$bdir" PYTHON="${PYBIN:-python3}" JOBS=4
        exec bash run.sh cascade mrpc ) 2>&1 | ts_lines > "$out"; exit "${PIPESTATUS[0]}"; } &
    bg_wait; rc=$?
    lg=$(grep -o '/tmp/obelisk_mrpc_[0-9_]*\.log' "$out" | head -1)
    if [ -n "$lg" ] && [ -f "$lg" ]; then cp "$lg" "$SD/${tag}_steps.log"; rm -f "$lg"; fi
    mkdir -p "$SD/${tag}_chain"
    cp "$hc"/layer*_server.txt "$hc"/per_layer_results.csv "$hc"/results_ct.csv "$SD/${tag}_chain/" 2> /dev/null
    du -sb "$hc/eval_keys" > "$SD/${tag}_chain/eval_keys_bytes.txt" 2> /dev/null
    cascade_rows "$out" "$CUR_STEP" "$tag" > "$SD/layers_raw.tsv"
    if [ -f "$SD/${tag}_steps.log" ]; then
        parse_table3 "$SD/${tag}_steps.log" > "$SD/${tag}_table3.tsv"
        parse_census "$SD/${tag}_steps.log" > "$SD/${tag}_census.tsv"
        grep -m1 -o '([0-9]* Galois keys[^)]*)' "$SD/${tag}_steps.log" > "$SD/${tag}_keys.txt"
        grep -o '^\[bts-keys\] [0-9]* Galois keys loaded' "$SD/${tag}_steps.log" | sort | uniq -c >> "$SD/${tag}_keys.txt"
    fi
    sed -n '/accuracy (encrypted)/,$p' "$out" > "$SD/${tag}_score.txt"
    chain_clean_tree "$tree"
    return "$rc"
}

cascade_rows() {   # cascade_rows <timestamped run.sh output> <step> <tag>: run.sh's per-layer rows as layers_raw.tsv
    # A layer's window runs from the previous row (or "[3/4]") to its own row, so it includes the client's
    # decryption of the layer before; the time itself is the server's layer timer from layer<i>_server.txt.
    awk -v step="$2" -v tag="$3" 'BEGIN { OFS="\t"; print "step","tag","layer","secs","peak_gib","key_load_s","t_start","t_end","galois_loaded","rc" }
        /\[3\/4\]/ { prev=$1 }
        $2 ~ /^[0-9]+$/ && $4=="s" && $6=="GiB" { print step, tag, $2, $3, $5, $7, prev, $1, "NA", ($9=="ok"?0:1); prev=$1 }' "$1"
}

parse_table3() {   # [table3] rows of one log, one TSV row per (layer, op); the layer comes from the step banner
    awk 'BEGIN { OFS="\t"; print "layer","op","n","piece_s","total_s","live_gib","dev_used_gib","hmul","hrot","keysw","relin" }
        /^  bert-step  layer=/ { match($0, /layer=[0-9]+/); L=substr($0, RSTART+6, RLENGTH-6); next }
        /^\[table3\] layer / { next }
        /^\[table3\] / { if ($2=="op" && $3=="n") next; if (L=="") next
                         print L, $2, $3, $4, $5, $6, $7, $8, $9, ($10==""?"NA":$10), ($11==""?"NA":$11) }' "$1"
}

parse_census() {   # [boot-census] rows, one TSV row per (layer, region tag)
    awk 'BEGIN { OFS="\t"; print "layer","tag","boots","total_s","per_boot_s" }
        /^  bert-step  layer=/ { match($0, /layer=[0-9]+/); L=substr($0, RSTART+6, RLENGTH-6); next }
        /^\[boot-census\] tag=/ { if (L=="") next; t=$2; b=$3; s=$4; p=$5
            sub(/^tag=/, "", t); sub(/^boots=/, "", b); sub(/^total_s=/, "", s); sub(/^per_boot_s=/, "", p); print L, t, b, s, p }' "$1"
}

table_summary() {   # table_summary <tag>: Table 1/2 numbers from layers.tsv, <tag>_table3.tsv, <tag>_census.tsv
    local tag=$1 out
    out="$SD/${tag}_summary.txt"
    {
        echo "== $tag on $(nvidia-smi -i "$GPU" --query-gpu=name,power.limit --format=csv,noheader 2>/dev/null)"
        awk -F'\t' 'NR>1 && $4!="NA" { n++; s+=$4; if (min==""||$4<min) min=$4; if ($4>max) max=$4; if ($5>pk) pk=$5; if ($NF==1) d++ }
            END { if (!n) { print "no layer rows"; exit }
                  printf "layers %d  mean %.1f s/layer  min %.1f  max %.1f  -> %.2f s/input (mean x 12 / 256)\n", n, s/n, min, max, s/n*12/256
                  printf "sum %.1f s  peak (pool high-water) %.2f GiB  disturbed layers %d\n", s, pk, d+0 }' "$SD/layers.tsv"
        if [ -s "$SD/${tag}_table3.tsv" ]; then
            echo "-- per op over all layers (s/input = sum total / 256; live = max)"
            awk -F'\t' 'NR>1 { k=$2; if (!(k in T)) o[++m]=k; T[k]+=$5; if ($6>P[k]) P[k]=$6; H[k]+=$9; K[k]+=($10=="NA"?0:$10) }
                END { for (i=1;i<=m;i++) { k=o[i]; tt+=T[k]; printf "%-12s %9.3f s/input  live %6.2f GiB  hrot %10d  keysw %10d\n", k, T[k]/256, P[k], H[k], K[k] }
                      printf "%-12s %9.3f s/input\n", "sum", tt/256 }' "$SD/${tag}_table3.tsv"
        fi
        if [ -s "$SD/${tag}_census.tsv" ]; then
            echo "-- single-ct bootstraps over all layers (B prime = boots / 256)"
            awk -F'\t' 'NR>1 { k=$2; if (!(k in B)) o[++m]=k; B[k]+=$3; S[k]+=$4 }
                END { for (i=1;i<=m;i++) { k=o[i]; bb+=B[k]; ss+=S[k]; printf "%-16s boots %7d  %9.3f s/input\n", k, B[k], S[k]/256 }
                      printf "%-16s boots %7d  B prime %.2f per input  %9.3f s/input\n", "all", bb, bb/256, ss/256 }' "$SD/${tag}_census.tsv"
        fi
        [ -f "$SD/${tag}_keys.txt" ] && { echo "-- keys"; cat "$SD/${tag}_keys.txt"; cat "$SD/${tag}_chain/eval_keys_bytes.txt" 2>/dev/null; }
        [ -s "$SD/${tag}_score.txt" ] && { echo "-- score"; head -8 "$SD/${tag}_score.txt"; }
    } > "$out"
    cat "$out"
}

row_time() {   # row_time <step...>: mean over layers of the fastest time per layer, across the given step dirs
    local s files=()
    for s in "$@"; do [ -f "$RES/$s/layers.tsv" ] && files+=("$RES/$s/layers.tsv"); done
    [ ${#files[@]} -gt 0 ] || { echo NA; return; }
    awk -F'\t' 'FNR>1 && $4!="NA" && $10==0 { if (!($3 in m) || $4+0<m[$3]) m[$3]=$4+0 }
        END { n=0; s=0; for (l in m) { n++; s+=m[l] } print (n ? s/n : "NA") }' "${files[@]}"
}

disturbed_count() { [ -f "$RES/$1/layers.tsv" ] && awk -F'\t' 'NR>1 && $NF==1 {n++} END {print n+0}' "$RES/$1/layers.tsv" || echo 0; }

# ---------------------------------------------------------------- shared by the session scripts
min_secs() {   # min_secs <raw tsv...> -- <tag regex> <layer>
    local files=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do [ -f "$1" ] && files+=("$1"); shift; done
    shift
    [ ${#files[@]} -gt 0 ] || { echo NA; return; }
    awk -F'\t' -v t="$1" -v l="$2" 'FNR>1 && $2 ~ t && $3==l && $4!="NA" { if (m=="" || $4+0<m) m=$4+0 } END { print (m==""?"NA":m) }' "${files[@]}"
}
peak_of() { awk -F'\t' -v t="$2" -v l="$3" 'NR>1 && $2 ~ t && $3==l && $5!="NA" { print $5; exit }' "$1"; }
gap_pct() { awk -v a="$1" -v b="$2" 'BEGIN { if (a=="NA"||b=="NA"||a==0) { print "NA"; exit } d=(b-a)/a*100; printf "%.2f", d }'; }
abs_over() { awk -v d="$1" -v t="$2" 'BEGIN { if (d=="NA") exit 0; if (d<0) d=-d; exit !(d>t) }'; }

step_wall() { awk -F'\t' 'NR>1 && $7!="" && $8!="" { if (a=="" || $7<a) a=$7; if ($8>b) b=$8 } END { print (a=="" ? 0 : b-a) }' "$RES/$1/layers_raw.tsv" 2> /dev/null || echo 0; }

acquire_lock() {
    exec 9> "$RES/.session.lock"
    flock -n 9 || { echo "another session holds $RES/.session.lock" >&2; exit 1; }
    trap on_exit EXIT
    trap 'exit 130' INT TERM
}

# ---------------------------------------------------------------- machine checks
machine_env() {   # machine_env <GPU name substring> <min GPU memory MiB> <min free GB for the he_chain>: record the machine, refuse a wrong or busy GPU
    local want=$1 minmem=$2 minfree=$3
    {
        host_snapshot
        echo "df          $(df -h "${CHAIN_ROOT:-$TREE}" | tail -1)"
        nvidia-smi -q -i "$GPU" > "$SD/nvidia-smi-q.txt" 2>&1
        lscpu > "$SD/lscpu.txt" 2>&1
        cat /etc/os-release > "$SD/os-release.txt" 2>&1
    } > "$SD/machine.txt"
    local name mem apps free
    name=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader)
    mem=$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c .)
    free=$(df -BG --output=avail "${CHAIN_ROOT:-$TREE}" | tail -1 | tr -dc 0-9)
    case "$name" in *"$want"*) ;; *) STEP_NOTE="GPU is $name, not $want"; return 1 ;; esac
    [ "${mem:-0}" -ge "$minmem" ] || { STEP_NOTE="GPU memory $mem MiB"; return 1; }
    [ "$apps" = 0 ] || { STEP_NOTE="GPU $GPU already has $apps compute process(es)"; return 1; }
    [ "${free:-0}" -ge "$minfree" ] || { STEP_NOTE="only ${free} GB free for the he_chain (need $minfree)"; return 1; }
    STEP_NOTE="$name, $(nvidia-smi -i "$GPU" --query-gpu=power.limit,driver_version --format=csv,noheader), ${free} GB free"
    return 0
}

shared_host_env() {   # shared_host_env <expected power limit in W, or ->: record the host, refuse to time on a wrong or crowded host
    local want=$1 pl ma mt t free
    {
        host_snapshot
        echo "chain root  ${CHAIN_ROOT:-in tree} ($(df -h "${CHAIN_ROOT:-$TREE}" | tail -1))"
        nvidia-smi -q -i "$GPU" > "$SD/nvidia-smi-q.txt" 2>&1
        lscpu > "$SD/lscpu.txt" 2>&1
    } > "$SD/machine.txt"
    case "${PRELOAD:-}" in 0|1) ;; *) STEP_NOTE="PRELOAD (0|1) not set"; return 1 ;; esac
    [ -x "$BIN_LAD" ] || { STEP_NOTE="no binary $BIN_LAD (run build first)"; return 1; }
    pl=$(nvidia-smi -i "$GPU" --query-gpu=power.limit --format=csv,noheader,nounits | tr -d ' ')
    if [ "$want" != "-" ]; then
        awk -v a="$pl" -v b="$want" 'BEGIN { d=a-b; if (d<0) d=-d; exit !(d<1) }' \
            || { STEP_NOTE="power limit $pl W, expected $want W (left unchanged)"; return 1; }
    fi
    t=0
    while :; do   # keep at least half of the host memory free
        ma=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo); mt=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)
        [ $((ma * 2)) -ge "$mt" ] && break
        [ $t -ge 180 ] && { STEP_NOTE="less than half of the host memory free for 30 min"; return 1; }
        [ $((t % 30)) = 0 ] && c_log "host memory below 50% free: waiting"
        sleep 10; t=$((t + 1))
    done
    wait_gpu_free
    [ "$(foreign_gpu_apps)" = 0 ] || { STEP_NOTE="GPU $GPU busy with another process"; return 1; }
    mkdir -p "${CHAIN_ROOT:-$TREE}"
    free=$(df -BG --output=avail "${CHAIN_ROOT:-$TREE}" | tail -1 | tr -dc 0-9)
    [ "${free:-0}" -ge "${MIN_CHAIN_GB:-45}" ] || { STEP_NOTE="only ${free} GB free for he_chain (need ${MIN_CHAIN_GB:-45})"; return 1; }
    STEP_NOTE="$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader), power limit $pl W, ${free} GB for he_chain, preload $PRELOAD"
    return 0
}

build_obelisk() {   # build_obelisk <src> <build dir> <jobs> <target...>
    local src=$1 b=$2 j=$3
    shift 3
    cmake -S "$src" -B "$b" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDACXX" \
        && cmake --build "$b" -j "$j" --target "$@"
}

build_and_check() {   # build_and_check <jobs> <target...>: build, link the fixtures, and check that R8 equals run.sh print-env
    local j=$1
    shift
    build_obelisk "$LADDER" "$BUILD_LAD" "$j" "$@" > "$SD/build_ladder.log" 2>&1 || { STEP_NOTE="build failed"; return 1; }
    sha256sum "$BIN_LAD" > "$SD/binaries.sha256"
    tree_setup "$LADDER" || { STEP_NOTE="fixtures missing"; return 1; }
    diff <(cd "$LADDER" && env -i PATH="$PATH" HOME="$HOME" bash run.sh print-env mrpc | grep '^OBELISK_') \
         <(cd "$LADDER" && ./ladder_env.sh R8 mrpc | sed -n 's/^export //p') > "$SD/r8_vs_printenv.diff" \
        || { STEP_NOTE="ladder_env R8 differs from run.sh print-env"; return 1; }
    STEP_NOTE="sm_$ARCH build, R8 == print-env"
    return 0
}

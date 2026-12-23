#!/usr/bin/env bash
# rtx4090_table2.sh: Table 1/2 protocol on a shared server with 4x RTX 4090 (450 W). The same protocol as the H200's
# 17_table12: final configuration (run.sh print-env mrpc), 12-layer ./run.sh cascade mrpc on MRPC val[0:256],
# OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1, OMP_NUM_THREADS=1. One primary run on a free 4090; the other free 4090s run
# the same job at the same time as repeats while host memory, CPU and local disk allow (the fastest run counts).
# Each run uses its own copy of the tree and its own he_chain under WORK (put WORK on a local disk); at least half of
# the host memory stays free (a watchdog stops the newest repeat, by PID, if it would not).
#
#   bash scripts/rtx4090_table2.sh build       # sm_89 build, -j16                               12 min
#   (setsid nohup bash scripts/rtx4090_table2.sh run > run.out 2>&1 < /dev/null &)
#   bash scripts/rtx4090_table2.sh status
# Expected: 2 h for the 12 layers; repeats run beside it; one sequential repeat (2 h) only when every finished run
# was disturbed and REPEAT_SEQ=1.
# Env: TREE, WORK (default $TREE/work), RES (default $TREE/results_rtx4090), FIX, PYBIN, PRELOAD (0), REPEATS (3),
#      LOAD_THR (8), MEM_PER_RUN_GB (30), DISK_PER_RUN_GB (45), JOBS (16)
set -u
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=${WORK:-$TREE/work}
RESBASE=${RES:-$TREE/results_rtx4090}
RES=$RESBASE
GPU=${GPU:-0}
ARCH=89
SHARED_HOST=1
LOAD_THR=${LOAD_THR:-8}
PYBIN=${PYBIN:-python3}
CUDACXX=${CUDACXX:-/usr/local/cuda/bin/nvcc}
export CUDACXX PATH=$(dirname "$CUDACXX"):$PATH
MEM_PER_RUN_GB=${MEM_PER_RUN_GB:-30}
DISK_PER_RUN_GB=${DISK_PER_RUN_GB:-45}

# shellcheck source=common.sh
. "$TREE/scripts/common.sh"
SRC=$TREE

free_gpus() {   # GPUs with no compute process and under 1 GiB used
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ' | while IFS=, read -r i m; do
        [ "$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader | grep -c .)" = 0 ] && [ "$m" -lt 1024 ] && echo "$i"
    done
}
mem_avail_kb() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
mem_total_kb() { awk '/^MemTotal:/{print $2}' /proc/meminfo; }
room_for_one_more() {   # memory: keep half free after one more run; CPU: 8 idle cores; disk: one more he_chain
    local ma mt l1 free
    ma=$(mem_avail_kb); mt=$(mem_total_kb)
    [ $(( ma - MEM_PER_RUN_GB * 1048576 )) -ge $(( mt / 2 )) ] || { echo "memory"; return 1; }
    l1=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$l1" -v n="$(nproc)" 'BEGIN { exit !(l + 8 <= n) }' || { echo "cpu (load $l1)"; return 1; }
    free=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
    [ "${free:-0}" -ge "$DISK_PER_RUN_GB" ] || { echo "disk (${free} GB)"; return 1; }
    return 0
}

run_one_table() {   # run_one_table <name> <gpu>: steps 00_env and 01_table12 in RES=<results>/<name>, its own tree and he_chain
    local name=$1 rc
    GPU=$2
    RES=$RESBASE/$name
    CHAIN_ROOT=$WORK/chain/$name
    mkdir -p "$RES" "$WORK/trees"
    LADDER=$WORK/trees/$name
    TREES=("$LADDER")
    rsync -a --delete --exclude server/data/mrpc/he_chain --exclude /work/ --exclude '/results_*/' --exclude /build/ \
        "$SRC/" "$LADDER/" || return 1
    tree_setup "$LADDER" || return 1
    trap on_exit EXIT
    trap 'exit 130' INT TERM
    step_open 00_env; shared_host_env -; rc=$?; step_close 00_env $rc
    [ $rc = 0 ] || return 1
    step_open 01_table12
    # shellcheck disable=SC2046
    row_env R8 "$SD/env.sh" $(preload_kv) OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1
    table12_run "$LADDER" "$BUILD_LAD" "$SD/env.sh" t12; rc=$?
    annotate_layers "$SD/layers_raw.tsv" "$SD/load.tsv" > "$SD/layers.tsv"
    { echo "BRIEF Table 1/2 RTX 4090 $name GPU $GPU  $(c_now)"; table_summary t12; } > "$SD/brief.txt"
    [ $rc = 0 ] && STEP_NOTE="$(sed -n 's/^layers .*-> \([0-9.]*\) s\/input.*/\1 s\/input/p' "$SD/t12_summary.txt") GPU $GPU" || STEP_NOTE="cascade rc=$rc"
    step_close 01_table12 $rc
    rm -rf -- "$CHAIN_ROOT" "$LADDER"
    return $rc
}

summarize() {
    local d
    {
        echo "SUMMARY RTX 4090  $(c_now)  preload ${PRELOAD:-?}"
        for d in "$RESBASE"/run*; do
            [ -d "$d" ] || continue
            echo "[$(basename "$d")] $(head -1 "$d/01_table12/status" 2>/dev/null)  disturbed layers: $(awk -F'\t' 'NR>1 && $NF==1 {n++} END {print n+0}' "$d/01_table12/layers.tsv" 2>/dev/null)"
            sed -n '1,3p' "$d/01_table12/t12_summary.txt" 2>/dev/null
        done
        echo "fastest undisturbed-or-not run (mean s/layer):"
        for d in "$RESBASE"/run*; do
            [ -f "$d/01_table12/layers.tsv" ] && awk -F'\t' -v n="$(basename "$d")" 'NR>1 && $4!="NA" {s+=$4; c++} END { if (c==12) printf "%s\t%.1f\t%.2f s/input\n", n, s/c, s/c*12/256 }' "$d/01_table12/layers.tsv"
        done | sort -t$'\t' -k2,2n
    } > "$RESBASE/SUMMARY.txt"
    cat "$RESBASE/SUMMARY.txt"
}

case "${1:-}" in
    build)
        mkdir -p "$RESBASE/build"
        { cmake -S "$LADDER" -B "$BUILD_LAD" -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDACXX" \
              && nice -n 10 cmake --build "$BUILD_LAD" -j "${JOBS:-16}" --target obelisk; } > "$RESBASE/build/build.log" 2>&1 \
            || { echo "build failed: $RESBASE/build/build.log" >&2; exit 1; }
        tree_setup "$LADDER" || exit 1
        diff <(cd "$LADDER" && env -i PATH="$PATH" HOME="$HOME" bash run.sh print-env mrpc | grep '^OBELISK_') \
             <(cd "$LADDER" && ./ladder_env.sh R8 mrpc | sed -n 's/^export //p') > "$RESBASE/build/r8_vs_printenv.diff" \
            || { echo "ladder_env R8 differs from print-env" >&2; exit 1; }
        { sha256sum "$BIN_LAD"; "$CUDACXX" --version | tail -1; } | tee "$RESBASE/build/binaries.sha256" ;;
    run-one)   # internal: run-one <name> <gpu>
        case "${PRELOAD:-}" in 0|1) ;; *) echo "PRELOAD (0|1) not set" >&2; exit 2 ;; esac
        run_one_table "$2" "$3"; exit $? ;;
    run)
        [ -x "$BIN_LAD" ] || { echo "build first" >&2; exit 1; }
        exec 9> "$WORK/.run.lock"; flock -n 9 || { echo "another run holds $WORK/.run.lock" >&2; exit 1; }
        mkdir -p "$RESBASE"; RES=$RESBASE
        mapfile -t G < <(free_gpus)
        [ ${#G[@]} -gt 0 ] || { c_log "no free 4090 now"; exit 1; }
        n=1; while [ -e "$RESBASE/run$n" ]; do n=$((n + 1)); done
        declare -A PID_OF
        setsid bash "$0" run-one "run$n" "${G[0]}" > "$RESBASE/run$n.out" 2>&1 &   # own process group: stoppable as one
        PID_OF[run$n]=$!; ORDER=("run$n")
        c_log "primary run$n on GPU ${G[0]} (pid ${PID_OF[run$n]})"
        k=1
        while [ $k -lt ${#G[@]} ] && [ $((k)) -le "${REPEATS:-3}" ]; do
            sleep "${REPEAT_GAP_S:-120}"               # let the previous run load its keys and input first
            why=$(room_for_one_more) || { c_log "no repeat on GPU ${G[$k]}: $why"; break; }
            n=$((n + 1)); while [ -e "$RESBASE/run$n" ]; do n=$((n + 1)); done
            setsid bash "$0" run-one "run$n" "${G[$k]}" > "$RESBASE/run$n.out" 2>&1 &
            PID_OF[run$n]=$!; ORDER+=("run$n")
            c_log "repeat run$n on GPU ${G[$k]} (pid ${PID_OF[run$n]})"
            k=$((k + 1))
        done
        while :; do   # memory watchdog: below half free, stop the newest repeat (by PID; its he_chain is removed)
            alive=0
            for r in "${ORDER[@]}"; do kill -0 "${PID_OF[$r]}" 2>/dev/null && alive=$((alive + 1)); done
            [ $alive = 0 ] && break
            if [ $(( $(mem_avail_kb) * 2 )) -lt "$(mem_total_kb)" ]; then
                for ((i = ${#ORDER[@]} - 1; i > 0; i--)); do
                    r=${ORDER[$i]}
                    if kill -0 "${PID_OF[$r]}" 2>/dev/null; then
                        c_log "host memory below 50% free: stopping repeat $r (process group ${PID_OF[$r]})"
                        kill -TERM -- "-${PID_OF[$r]}"; break
                    fi
                done
            fi
            sleep 30
        done
        for r in "${ORDER[@]}"; do wait "${PID_OF[$r]}" 2>/dev/null; done
        clean=$(for d in "$RESBASE"/run*; do [ -f "$d/01_table12/layers.tsv" ] && grep -q '^done' "$d/01_table12/status" \
                    && awk -F'\t' 'NR>1 && $NF==1 {n++} END {exit n>0}' "$d/01_table12/layers.tsv" && basename "$d"; done)
        if [ -z "$clean" ] && [ "${REPEAT_SEQ:-1}" = 1 ]; then
            mapfile -t G < <(free_gpus)
            if [ ${#G[@]} -gt 0 ]; then
                n=$((n + 1)); while [ -e "$RESBASE/run$n" ]; do n=$((n + 1)); done
                c_log "every run so far was disturbed: one sequential repeat run$n on GPU ${G[0]}"
                bash "$0" run-one "run$n" "${G[0]}" > "$RESBASE/run$n.out" 2>&1
            fi
        fi
        summarize
        touch "$RESBASE/SESSION_DONE" ;;
    status)
        for d in "$RESBASE"/run*; do [ -d "$d" ] && echo "$(basename "$d"): $(head -1 "$d/00_env/status" 2>/dev/null) | $(head -1 "$d/01_table12/status" 2>/dev/null)"; done
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        echo "load $(cat /proc/loadavg); MemAvailable $(( $(mem_avail_kb) / 1048576 )) GiB of $(( $(mem_total_kb) / 1048576 ))" ;;
    *) sed -n '2,16p' "$0"; exit 2 ;;
esac

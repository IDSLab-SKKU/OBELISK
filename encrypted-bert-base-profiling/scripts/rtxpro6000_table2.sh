#!/usr/bin/env bash
# rtxpro6000_table2.sh: Table 1/2 protocol on an RTX PRO 6000 Blackwell Max-Q (shared workstation, GPU 0). The power
# limit is checked against EXPECT_PL, never changed; the paper's RTX PRO 6000 column ran at 300 W. The same protocol as
# the H200's 17_table12: final configuration (run.sh print-env mrpc), 12-layer ./run.sh cascade mrpc on MRPC
# val[0:256], OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1, OMP_NUM_THREADS=1.
#
#   bash scripts/rtxpro6000_table2.sh build     # sm_120, CPU only
#   bash scripts/rtxpro6000_table2.sh run       # steps 00_env, 01_table12, 02_repeat, 03_summary
#   bash scripts/rtxpro6000_table2.sh status | reset <name>
#
# Expected: build 10 min; run 1 h 30 min, up to 1 h 30 min more if a layer was disturbed by other load and is repeated.
# Env: TREE, WORK, RES (default $TREE/results_rtxpro6000), GPU (0), EXPECT_PL (300), CHAIN_ROOT (a local disk for
#      the he_chain, optional), FIX, PYBIN, PRELOAD (0), LOAD_THR (6), JOBS (16)
set -u
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RES=${RES:-$TREE/results_rtxpro6000}
GPU=${GPU:-0}
ARCH=120
SHARED_HOST=1
LOAD_THR=${LOAD_THR:-6}
EXPECT_PL=${EXPECT_PL:-300}
PYBIN=${PYBIN:-python3}
export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=${CUDACXX:-/usr/local/cuda/bin/nvcc}

# shellcheck source=common.sh
. "$TREE/scripts/common.sh"
STEPS=(00_env 01_table12 02_repeat 03_summary)

do_table12() {
    local rc
    # shellcheck disable=SC2046
    row_env R8 "$SD/env.sh" $(preload_kv) OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1 || return 1
    table12_run "$LADDER" "$BUILD_LAD" "$SD/env.sh" t12; rc=$?
    annotate_layers "$SD/layers_raw.tsv" "$SD/load.tsv" > "$SD/layers.tsv"
    { echo "BRIEF Table 1/2 RTX PRO 6000 ($CUR_STEP)  $(c_now)"; table_summary t12; } > "$SD/brief.txt"
    cp "$SD/brief.txt" "$RES/BRIEF_${CUR_STEP}.txt"
    [ "$rc" = 0 ] || { STEP_NOTE="run.sh cascade rc=$rc"; return 1; }
    STEP_NOTE="$(sed -n 's/^layers .*-> \([0-9.]*\) s\/input.*/\1 s\/input/p' "$SD/t12_summary.txt") (preload $PRELOAD)"
    return 0
}

do_summary() {
    local s
    {
        echo "SUMMARY  $(c_now)  $(nvidia-smi -i "$GPU" --query-gpu=name,power.limit,driver_version --format=csv,noheader)"
        for s in "${STEPS[@]}" 01_table12_r2; do printf '%-16s %s\n' "$s" "$(st_line "$s")"; done
        for s in 01_table12 01_table12_r2; do [ -f "$RES/$s/t12_summary.txt" ] && { echo "[$s]"; cat "$RES/$s/t12_summary.txt"; }; done
    } > "$RES/SUMMARY.txt"
    cp "$RES/SUMMARY.txt" "$SD/"
}

run_one() {
    local s=$1 rc n
    if [ "$s" = 02_repeat ]; then
        n=$(disturbed_count 01_table12)
        if [ "$(st_get 01_table12)" = "done" ] && [ "$n" -gt 0 ] && [ "$(st_get 01_table12_r2)" != "done" ]; then
            c_log "repeating the 12-layer run: $n disturbed layer(s)"
            run_one 01_table12_r2
        fi
        st_set 02_repeat "done" "disturbed layers in 01_table12: $n"
        return 0
    fi
    step_open "$s"
    case $s in
        00_env) shared_host_env "$EXPECT_PL" ;;
        01_table12|01_table12_r2) do_table12 ;;
        03_summary) do_summary ;;
        *) STEP_NOTE="unknown step"; false ;;
    esac
    rc=$?
    step_close "$s" "$rc"
    return $rc
}

case "${1:-}" in
    build)
        mkdir -p "$RES/build"
        { cmake -S "$LADDER" -B "$BUILD_LAD" -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDACXX" \
              && nice -n 10 cmake --build "$BUILD_LAD" -j "${JOBS:-16}" --target obelisk; } > "$RES/build/build.log" 2>&1 \
            || { echo "build failed: $RES/build/build.log" >&2; exit 1; }
        tree_setup "$LADDER" || exit 1
        diff <(cd "$LADDER" && env -i PATH="$PATH" HOME="$HOME" bash run.sh print-env mrpc | grep '^OBELISK_') \
             <(cd "$LADDER" && ./ladder_env.sh R8 mrpc | sed -n 's/^export //p') > "$RES/build/r8_vs_printenv.diff" \
            || { echo "ladder_env R8 differs from print-env" >&2; exit 1; }
        sha256sum "$BIN_LAD" | tee "$RES/build/binaries.sha256"
        "$CUDACXX" --version | tail -1 >> "$RES/build/binaries.sha256"
        echo "built $BIN_LAD" ;;
    run)
        acquire_lock
        rm -f "$RES/SESSION_DONE"
        for s in "${STEPS[@]}"; do
            case "$(st_get "$s")" in done|skipped) continue ;; esac
            run_one "$s" || { [ "$s" = 00_env ] && { c_log "00_env failed: not timing on this host now"; exit 1; }; }
        done
        touch "$RES/SESSION_DONE" ;;
    status)
        for s in "${STEPS[@]}" 01_table12_r2; do printf '%-16s %s\n' "$s" "$(st_line "$s")"; done ;;
    reset) [ -n "${2:-}" ] && [ -d "$RES/$2" ] || exit 2; n=1; while [ -e "$RES/$2.attempt$n" ]; do n=$((n + 1)); done
           mv "$RES/$2" "$RES/$2.attempt$n"; echo "$2 moved to $2.attempt$n" ;;
    *) sed -n '2,14p' "$0"; exit 2 ;;
esac

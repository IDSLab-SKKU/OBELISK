#!/usr/bin/env bash
# a100_session.sh: the A100 SXM4 80GB session for the Table 1/2 protocol only, the same as the H200's 17_table12:
# final configuration (L7 = run.sh print-env mrpc), 12-layer ./run.sh cascade mrpc on MRPC val[0:256],
# OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1, OMP_NUM_THREADS=1. Gives the A100 live peak of Appendix C and E.
# (The A100 times of Tables 1 and 2 come from scripts/a100_table12.sh, the same protocol with a 9-digit census print.)
#
#   bash scripts/a100_session.sh run
#   bash scripts/a100_session.sh status | step <name> | skip <name> [why] | reset <name>
#
# Steps (expected A100 time):
#   00_env       machine record, GPU idle check                            1 min
#   02_build     sm_80 build (obelisk)                                     10 min
#   03_table12   12-layer cascade, TABLE3 + BOOT_CENSUS                    2 h 30 min
#   04_repeat    once more if a layer was disturbed (REPEAT_BUDGET_MIN)    0 or 2 h 30 min
#   05_summary   $RES/SUMMARY.txt                                          1 min
# Env: TREE, WORK, RES (default $TREE/results_a100), GPU (0), ARCH (80), FIX, PYBIN, PRELOAD (0), JOBS
set -u
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RES=${RES:-$TREE/results_a100}
GPU=${GPU:-0}
ARCH=${ARCH:-80}
LOAD_THR=${LOAD_THR:-16}
export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=${CUDACXX:-/usr/local/cuda/bin/nvcc}
PYBIN=${PYBIN:-python3}
# shellcheck source=common.sh
. "$TREE/scripts/common.sh"

STEPS=(00_env 02_build 03_table12 04_repeat 05_summary)
CRITICAL=" 00_env 02_build "

do_build() {
    local j
    j=${JOBS:-$(nproc)}; [ "$j" -gt 32 ] && j=32; [ "$j" -lt 4 ] && j=4
    build_and_check "$j" obelisk
}

do_table12() {
    local rc
    # shellcheck disable=SC2046
    row_env R8 "$SD/env.sh" $(preload_kv) OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1 || return 1
    table12_run "$LADDER" "$BUILD_LAD" "$SD/env.sh" t12; rc=$?
    annotate_layers "$SD/layers_raw.tsv" "$SD/load.tsv" > "$SD/layers.tsv"
    { echo "BRIEF Table 1/2 A100 ($CUR_STEP)  $(c_now)"; table_summary t12; } > "$SD/brief.txt"
    cp "$SD/brief.txt" "$RES/BRIEF_${CUR_STEP}.txt"
    [ "$rc" = 0 ] || { STEP_NOTE="run.sh cascade rc=$rc"; return 1; }
    STEP_NOTE="$(sed -n 's/^layers .*-> \([0-9.]*\) s\/input.*/\1 s\/input/p' "$SD/t12_summary.txt") (preload $(preload_value))"
    return 0
}

do_summary() {
    local s
    {
        echo "SUMMARY  $(c_now)  $(nvidia-smi -i "$GPU" --query-gpu=name,power.limit,driver_version --format=csv,noheader)"
        echo "preload: $(preload_value)"
        for s in "${STEPS[@]}" 03_table12_r2; do printf '%-16s %s\n' "$s" "$(st_line "$s")"; done
        for s in 03_table12 03_table12_r2; do [ -f "$RES/$s/t12_summary.txt" ] && { echo "[$s]"; cat "$RES/$s/t12_summary.txt"; }; done
    } > "$RES/SUMMARY.txt"
    cp "$RES/SUMMARY.txt" "$SD/"
    return 0
}

run_one() {
    local s=$1 rc n
    if [ "$s" = 04_repeat ]; then
        n=$(disturbed_count 03_table12)
        if [ "$(st_get 03_table12)" = "done" ] && [ "$n" -gt 0 ] && [ "$(st_get 03_table12_r2)" != "done" ]; then
            if [ $(( $(step_wall 03_table12) / 60 + 15 )) -le "${REPEAT_BUDGET_MIN:-180}" ]; then
                c_log "repeating the 12-layer run: $n disturbed layer(s)"
                run_one 03_table12_r2
            else
                c_log "repeat skipped: over REPEAT_BUDGET_MIN"
            fi
        fi
        st_set 04_repeat "done" "disturbed layers in 03_table12: $n"
        return 0
    fi
    step_open "$s"
    case $s in
        00_env) machine_env A100 79000 "${MIN_FREE_GB:-80}" ;;
        02_build) do_build ;;
        03_table12|03_table12_r2) do_table12 ;;
        05_summary) do_summary ;;
        *) STEP_NOTE="unknown step"; false ;;
    esac
    rc=$?
    step_close "$s" "$rc"
    return $rc
}

run_all() {
    local s rc
    for s in "${STEPS[@]}"; do
        case "$(st_get "$s")" in done|skipped) continue ;; esac
        if [ -f "$RES/STOP" ]; then c_log "STOP file: stopping before $s"; return 0; fi
        run_one "$s"; rc=$?
        if [ $rc -ne 0 ] && [ $rc -ne 10 ]; then
            case "$CRITICAL" in *" $s "*) c_log "step $s failed: the session stops here; 'run' resumes at $s."; return 1 ;; esac
            c_log "step $s failed: going on"
        fi
    done
    touch "$RES/SESSION_DONE"
    c_log "session done"
}

case "${1:-}" in
    run|step)
        acquire_lock
        if [ "$1" = run ]; then rm -f "$RES/SESSION_DONE"; run_all; else [ -n "${2:-}" ] || exit 2; run_one "$2"; fi ;;
    status) for s in "${STEPS[@]}" 03_table12_r2; do printf '%-16s %s\n' "$s" "$(st_line "$s")"; done ;;
    skip) [ -n "${2:-}" ] || exit 2; st_set "$2" skipped "${3:-by hand}"; echo "$2: $(st_line "$2")" ;;
    reset) [ -n "${2:-}" ] && [ -d "$RES/$2" ] || exit 2; n=1; while [ -e "$RES/$2.attempt$n" ]; do n=$((n + 1)); done
           mv "$RES/$2" "$RES/$2.attempt$n"; echo "$2 moved to $2.attempt$n" ;;
    *) sed -n '2,17p' "$0"; exit 2 ;;
esac

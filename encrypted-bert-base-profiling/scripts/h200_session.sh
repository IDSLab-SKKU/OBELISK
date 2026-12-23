#!/usr/bin/env bash
# h200_session.sh: the H200 session behind Tables 1-4 (H200 columns), the per-step peaks of Table 4 and the SSE
# cost check. Runs the ladder rows of ladder_env.sh (README.md) one --bert-step process per layer.
#
#   bash scripts/h200_session.sh run            all steps from the first one not done (resumes after a stop or crash)
#   bash scripts/h200_session.sh step <name>    one step (redone from scratch), including the extra steps below
#   bash scripts/h200_session.sh status         every step's status line
#   bash scripts/h200_session.sh skip <name> [why]   mark a step skipped (run then goes past it)
#   bash scripts/h200_session.sh reset <name>   forget a step's result (moved to <name>.attempt<N>), so run redoes it
# Stop between layers: touch $RES/STOP (the running layer finishes first).
#
# Steps (expected H200 time):
#   00_env          machine record, GPU idle check                                          1 min
#   02_build        sm_90 build of this tree (obelisk, inh_block_check); R8 == run.sh print-env  20 min
#   06_check_d      L1 (= R2) layer 0 with TABLE3 + BOOT_CENSUS: 31 keys, 4 x 768 full-width boots   55 min
#   09_L1 .. 15_L7  ladder rows L1..L7 = ladder_env.sh R2..R8, layers 0 and 1 each (--bert-step), SSE on   ~5 h in all
#   17_table12      Table 1/2: final config, 12 layers, MRPC val[0:256], TABLE3 + BOOT_CENSUS  1 h 45 min
#   18_peak         peak run: final config, TABLE3 live peak over layers 0-2, key size        25 min
#   19_repeat       repeat each disturbed row once (fastest wins), within REPEAT_BUDGET_MIN   0 to 4 h
#   20_summary      $RES/SUMMARY.txt                                                          1 min
# Extra steps (run with "step <name>"):
#   21_L7_nosse     L7 (= R8) with OBELISK_SSE=0, layers 0 and 1: the time and key cost of SSE
#   22_perop_L2 .. 22_perop_L7   L2..L7 (= R3..R8) with TABLE3 + BOOT_CENSUS; run with ROW_LAYERS=0 (layer 0)
# Env: TREE (this tree), WORK, RES (default $TREE/results_h200), GPU (0), ARCH (90), FIX, PYBIN, PRELOAD (0),
#      D_LAYERS ("0"), ROW_LAYERS ("0 1"), PEAK_LAYERS ("0 1 2"), LOAD_THR (16), REPEAT_BUDGET_MIN (240), JOBS
set -u
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RES=${RES:-$TREE/results_h200}
GPU=${GPU:-0}
ARCH=${ARCH:-90}
LOAD_THR=${LOAD_THR:-16}
export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=${CUDACXX:-/usr/local/cuda/bin/nvcc}
PYBIN=${PYBIN:-python3}
# shellcheck source=common.sh
. "$TREE/scripts/common.sh"

STEPS=(00_env 02_build 06_check_d 09_L1 10_L2 11_L3 12_L4 13_L5 14_L6 15_L7 17_table12 18_peak 19_repeat 20_summary)
CRITICAL=" 00_env 02_build 06_check_d "
ROW_STEPS=(09_L1 10_L2 11_L3 12_L4 13_L5 14_L6 15_L7)
ROWS=(L1 L2 L3 L4 L5 L6 L7)

row_R() { case ${1:0:2} in L1) echo R2 ;; L2) echo R3 ;; L3) echo R4 ;; L4) echo R5 ;; L5) echo R6 ;; L6) echo R7 ;; L7) echo R8 ;; esac; }
row_keys() { case ${1:0:2} in L6|L7) echo 29 ;; *) echo 31 ;; esac; }

# ------------------------------------------------------------------ 02
do_build() {
    local j
    j=${JOBS:-$(( $(nproc) / 2 ))}; [ "$j" -gt 32 ] && j=32; [ "$j" -lt 4 ] && j=4
    build_and_check "$j" obelisk inh_block_check
}

# ------------------------------------------------------------------ check d
do_check_d() {
    local l bad="" log c
    row_env R2 "$SD/env.sh" OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1 || return 1
    keygen_encrypt "$LADDER" "$BIN_LAD" "$SD/env.sh" L1diag 31 || { STEP_NOTE="keygen (31 keys expected)"; return 1; }
    # shellcheck disable=SC2086
    run_layers "$LADDER" "$BIN_LAD" "$SD/env.sh" L1diag ${D_LAYERS:-0} || { STEP_NOTE="L1 layer failed"; return 1; }
    cat "$SD"/L1diag_L*.log > "$SD/L1diag_all.log"
    parse_table3 "$SD/L1diag_all.log" > "$SD/table3.tsv"
    parse_census "$SD/L1diag_all.log" > "$SD/census.tsv"
    grep -q '^\[inherited\].*MOAI gelu_v2.*MOAI softmax_boot' "$SD/L1diag_all.log" || bad="no MOAI GELU/softmax banner"
    awk -F'\t' 'NR>1 && $9!=31 {exit 1}' "$SD/layers_raw.tsv" || bad="${bad:+$bad; }not 31 keys loaded"
    for l in ${D_LAYERS:-0}; do
        for c in BTS#1-full BTS-LN1 BTS-FFN BTS-LN2; do
            awk -F'\t' -v l="$l" -v c="$c" 'NR>1 && $1==l && $2==c && $3==768 {ok=1} END {exit !ok}' "$SD/census.tsv" \
                || bad="${bad:+$bad; }layer $l $c not 768"
        done
        awk -F'\t' -v l="$l" 'NR>1 && $1==l && $2=="softmax-pBTS" && $3==12 {ok=1} END {exit !ok}' "$SD/census.tsv" \
            || bad="${bad:+$bad; }layer $l softmax-pBTS not 12"
    done
    [ -z "$bad" ] || { STEP_NOTE="$bad"; return 1; }
    STEP_NOTE="31 keys, 4 x 768 full-width + 12 softmax boots per layer, layer 0 $(awk -F'\t' 'NR>1 && $3==0 {print $4}' "$SD/layers_raw.tsv") s"
    return 0
}

# ------------------------------------------------------------------ ladder rows
do_ladder_row() {   # do_ladder_row <L1..L7|L7n|L?p>
    local row=$1 extra="" exp t0 t1
    [ "$row" = L7n ] && extra="OBELISK_SSE=0"   # final configuration with SSE off (one sparse secret of weight 192), for the SSE cost
    case $row in L?p) extra="OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1" ;; esac
    exp=$(row_keys "$row")
    # shellcheck disable=SC2046
    row_env "$(row_R "$row")" "$SD/env.sh" $(preload_kv) $extra || return 1
    if [ "$row" = L7 ]; then   # L7 must be exactly print-env (plus STEP_PRELOAD when PRELOAD=1)
        diff <(cd "$LADDER" && env -i PATH="$PATH" HOME="$HOME" bash run.sh print-env mrpc | grep '^OBELISK_') \
             <(grep '^export OBELISK_' "$SD/env.sh" | sed 's/^export //' | grep -v '^OBELISK_STEP_PRELOAD=') > "$SD/env_vs_printenv.diff" \
            || { STEP_NOTE="L7 env is not print-env"; return 1; }
    fi
    keykind_of "$LADDER" "$SD/env.sh" > "$SD/keykind.txt"
    keygen_encrypt "$LADDER" "$BIN_LAD" "$SD/env.sh" "$row" "$exp" || { STEP_NOTE="keygen/encryption ($exp keys expected)"; return 1; }
    # shellcheck disable=SC2086
    run_layers "$LADDER" "$BIN_LAD" "$SD/env.sh" "$row" ${ROW_LAYERS:-0 1} || { STEP_NOTE="layer failed"; return 1; }
    awk -F'\t' -v e="$exp" 'NR>1 && $9!=e {exit 1}' "$SD/layers_raw.tsv" || { STEP_NOTE="servers did not load $exp keys"; return 1; }
    t0=$(layer_secs "$SD/layers_raw.tsv" "$row" 0); t1=$(layer_secs "$SD/layers_raw.tsv" "$row" 1)
    STEP_NOTE="$row ($(row_R "$row")) L0 $t0 s, L1 $t1 s, $exp keys, preload $(preload_value)"
    return 0
}

# ------------------------------------------------------------------ Table 1/2 and peak
do_table12() {
    local rc
    # shellcheck disable=SC2046
    row_env R8 "$SD/env.sh" $(preload_kv) OBELISK_TABLE3=1 OBELISK_BOOT_CENSUS=1 || return 1
    table12_run "$LADDER" "$BUILD_LAD" "$SD/env.sh" t12; rc=$?
    annotate_layers "$SD/layers_raw.tsv" "$SD/load.tsv" > "$SD/layers.tsv"
    { echo "BRIEF Table 1/2 ($CUR_STEP)  $(c_now)"; table_summary t12; } > "$SD/brief.txt"
    cp "$SD/brief.txt" "$RES/BRIEF_${CUR_STEP}.txt"
    [ "$rc" = 0 ] || { STEP_NOTE="run.sh cascade rc=$rc"; return 1; }
    STEP_NOTE="$(sed -n 's/^layers .*-> \([0-9.]*\) s\/input.*/\1 s\/input/p' "$SD/t12_summary.txt")"
    return 0
}

do_peak() {
    # OBELISK_DETPEAK and OBELISK_SINGLE_LAYER_TRACE are set as in the run; this build does not read them.
    # The per-op live peak is TABLE3's live column (nonpool + UsedMemHigh, per process).
    # shellcheck disable=SC2046
    row_env R8 "$SD/env.sh" $(preload_kv) OBELISK_TABLE3=1 OBELISK_DETPEAK=1 OBELISK_SINGLE_LAYER_TRACE=1 || return 1
    keygen_encrypt "$LADDER" "$BIN_LAD" "$SD/env.sh" peak 29 || { STEP_NOTE="keygen"; return 1; }
    # shellcheck disable=SC2086
    run_layers "$LADDER" "$BIN_LAD" "$SD/env.sh" peak ${PEAK_LAYERS:-0 1 2} || { STEP_NOTE="layer failed"; return 1; }
    cat "$SD"/peak_L*.log > "$SD/peak_all.log"
    parse_table3 "$SD/peak_all.log" > "$SD/peak_table3.tsv"
    {
        echo "BRIEF peak  $(c_now)"
        echo "-- per op, max live over layers ${PEAK_LAYERS:-0 1 2} (GiB)"
        awk -F'\t' 'NR>1 { k=$2; if (!(k in P)) o[++m]=k; if ($6>P[k]) P[k]=$6 } END { for (i=1;i<=m;i++) { printf "%-12s %6.2f\n", o[i], P[o[i]]; if (P[o[i]]>x) x=P[o[i]] } printf "%-12s %6.2f\n", "max", x }' "$SD/peak_table3.tsv"
        echo "-- layer pool high-water (layer<i>_server.txt)"; awk -F'\t' 'NR>1 {print "layer " $3 ": " $5 " GiB"}' "$SD/layers_raw.tsv"
        echo "-- keys"; cat "$SD/keys.tsv"
        echo "-- op counts and boots per input, 12 layers (from 17_table12)"
        sed -n '/^-- per op/,$p' "$RES/17_table12/t12_summary.txt" 2> /dev/null
    } > "$SD/brief.txt"
    cp "$SD/brief.txt" "$RES/BRIEF_peak.txt"
    STEP_NOTE="max live $(awk -F'\t' 'NR>1 && $6>x {x=$6} END {print x}' "$SD/peak_table3.tsv") GiB"
    return 0
}

# ------------------------------------------------------------------ repeats and summary
run_repeats() {
    local s r n est end
    end=$(( $(date +%s) + ${REPEAT_BUDGET_MIN:-240} * 60 ))
    for s in "${ROW_STEPS[@]}" 17_table12; do
        [ "$(st_get "$s")" = "done" ] || continue
        n=$(disturbed_count "$s"); [ "$n" -gt 0 ] || continue
        r="${s}_r2"
        case "$(st_get "$r")" in done|skipped) continue ;; esac
        est=$(( $(step_wall "$s") + 900 ))
        if [ $(( $(date +%s) + est )) -gt "$end" ]; then c_log "repeat of $s ($n disturbed layers) skipped: over REPEAT_BUDGET_MIN"; continue; fi
        c_log "repeating $s: $n disturbed layer(s)"
        [ -f "$RES/STOP" ] && return 0
        run_one "$r"
    done
}

do_summary() {
    local r s t0 t1 prev="" m
    {
        echo "SUMMARY  $(c_now)  $(nvidia-smi -i "$GPU" --query-gpu=name,power.limit --format=csv,noheader)"
        echo "preload: $(preload_value)"
        echo
        echo "== steps"; for s in "${STEPS[@]}"; do printf '%-18s %s\n' "$s" "$(st_line "$s")"; done
        for s in "$RES"/*_r2; do [ -d "$s" ] && printf '%-18s %s\n' "$(basename "$s")" "$(st_line "$(basename "$s")")"; done
        echo
        echo "== ladder (s per layer, fastest of run and repeat; ratio = previous row / this row)"
        printf 'row\tladder\tL0_s\tL1_s\tmean_s\tspeedup_vs_prev\n'
        for r in L1 L2 L3 L4 L5 L6 L7; do
            case $r in L1) s=09_L1 ;; L2) s=10_L2 ;; L3) s=11_L3 ;; L4) s=12_L4 ;; L5) s=13_L5 ;; L6) s=14_L6 ;; L7) s=15_L7 ;; esac
            t0=$(min_secs "$RES/$s/layers.tsv" "$RES/${s}_r2/layers.tsv" -- "^$r\$" 0)
            t1=$(min_secs "$RES/$s/layers.tsv" "$RES/${s}_r2/layers.tsv" -- "^$r\$" 1)
            m=$(awk -v a="$t0" -v b="$t1" 'BEGIN { if (a=="NA"||b=="NA") print "NA"; else printf "%.1f", (a+b)/2 }')
            printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$r" "$(row_R "$r")" "$t0" "$t1" "$m" \
                "$(awk -v p="$prev" -v m="$m" 'BEGIN { if (p==""||p=="NA"||m=="NA") print "-"; else printf "%.3f", p/m }')"
            prev=$m
        done
        echo
        echo "== Table 1/2 run(s)"; for s in 17_table12 17_table12_r2; do [ -f "$RES/$s/t12_summary.txt" ] && { echo "[$s]"; cat "$RES/$s/t12_summary.txt"; }; done
        echo
        echo "== peak"; cat "$RES/18_peak/brief.txt" 2> /dev/null
    } > "$RES/SUMMARY.txt"
    cp "$RES/SUMMARY.txt" "$SD/"
    return 0
}

write_brief_ladder() {
    local r s
    {
        echo "BRIEF ladder L1-L7  $(c_now)"
        for r in 1 2 3 4 5 6 7; do s=${ROW_STEPS[$((r - 1))]}; printf '%-6s %s\n' "L$r" "$(st_line "$s")"; done
        echo "disturbed layers: $(for s in "${ROW_STEPS[@]}"; do printf '%s=%s ' "$s" "$(disturbed_count "$s")"; done)"
    } > "$RES/BRIEF_ladder.txt"
}

# ------------------------------------------------------------------ driver
run_one() {
    local s=$1 rc
    if [ "$s" = 19_repeat ]; then
        st_set 19_repeat running "pid $$"
        run_repeats
        st_set 19_repeat "done" "repeats: $(cd "$RES" && find . -maxdepth 1 -name '*_r2' -printf '%f ')"
        return 0
    fi
    step_open "$s"
    case $s in
        00_env) machine_env H200 139000 "${MIN_FREE_GB:-150}" ;;
        02_build) do_build ;;
        06_check_d) do_check_d ;;
        09_L1|09_L1_r2) do_ladder_row L1 ;;
        10_L2|10_L2_r2) do_ladder_row L2 ;;
        11_L3|11_L3_r2) do_ladder_row L3 ;;
        12_L4|12_L4_r2) do_ladder_row L4 ;;
        13_L5|13_L5_r2) do_ladder_row L5 ;;
        14_L6|14_L6_r2) do_ladder_row L6 ;;
        15_L7|15_L7_r2) do_ladder_row L7 ;;
        21_L7_nosse) do_ladder_row L7n ;;
        22_perop_L?) do_ladder_row ${s##*_}p ;;
        17_table12|17_table12_r2) do_table12 ;;
        18_peak) do_peak ;;
        20_summary) do_summary ;;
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
        case $s in 15_L7) write_brief_ladder ;; esac
        if [ $rc -ne 0 ] && [ $rc -ne 10 ]; then
            case "$CRITICAL" in
                *" $s "*) c_log "step $s failed: the session stops here. Fix it, then 'run' resumes at $s."; return 1 ;;
            esac
            c_log "step $s failed: going on with the next step ('run' retries it later)"
        fi
    done
    touch "$RES/SESSION_DONE"
    c_log "session done"
}

case "${1:-}" in
    run) acquire_lock; rm -f "$RES/SESSION_DONE"; run_all ;;
    step) [ -n "${2:-}" ] || { echo "usage: $0 step <name>" >&2; exit 2; }; acquire_lock; run_one "$2" ;;
    status) for s in "${STEPS[@]}"; do printf '%-18s %s\n' "$s" "$(st_line "$s")"; done
            for s in "$RES"/*_r2; do [ -d "$s" ] && printf '%-18s %s\n' "$(basename "$s")" "$(st_line "$(basename "$s")")"; done ;;
    skip) [ -n "${2:-}" ] || exit 2; st_set "$2" skipped "${3:-by hand}"; echo "$2: $(st_line "$2")" ;;
    reset) [ -n "${2:-}" ] && [ -d "$RES/$2" ] || exit 2; n=1; while [ -e "$RES/$2.attempt$n" ]; do n=$((n + 1)); done
           mv "$RES/$2" "$RES/$2.attempt$n"; echo "$2 moved to $2.attempt$n" ;;
    *) sed -n '2,25p' "$0"; exit 2 ;;
esac

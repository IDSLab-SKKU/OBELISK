#!/usr/bin/env bash
# OBELISK entry point.
#
#   ./run.sh build                 # build
#   ./run.sh cascade [task ...]    # encrypted 12-layer inference on the first 256
#                                  # validation inputs (default: sst2)
#   ./run.sh full [task ...]       # the whole validation split: build the extra
#                                  # batches, run every batch, score them together
#   ./run.sh fullval --hosts FILE  # all 30 validation batches of the four tasks
#                                  # under one client key set, dispatched to the GPU
#                                  # hosts listed in FILE, fully logged (fullval/fullval.py)
#   ./run.sh print-env <task>      # the environment cascade sets for <task>
#
# The paper's configuration is the default: GD (scale-exact GELU, bootstrap
# slot-mean tables, LN2 variance prescale), SM2FIX (layer-2 softmax fitted for
# its single pass) and SSE (sparse-secret encapsulation: main secret of Hamming
# weight 4096, bootstrap modulus raise under an ephemeral secret of Hamming
# weight 64). Setting one to 0 turns it off for an ablation. HEAD=1 also runs the pooler and classifier on ciphertext,
# so the client decrypts only the two logits.
#
# Client and server steps are separate processes. The client generates the
# secret key and every evaluation key once, encrypts the input, and decrypts
# each layer's output; each server step loads only the evaluation keys and
# never holds the secret key. SK_LOCK=1 makes the client's key directory
# unreadable (mode 000) while every server step runs, as a check.
#
# Env: GD, SSE, SM2FIX, HEAD, SK_LOCK, BUILD_DIR, CMAKE_ARGS, CMAKE_CUDA_ARCHITECTURES,
#      CUDA_VISIBLE_DEVICES, PYTHON, JOBS
set -uo pipefail

BUILD_DIR=${BUILD_DIR:-build}
PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-$(nproc)}
MODE=${1:-build}; shift || true

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
step() { printf '  %s\n' "$*"; }

# SK_LOCK=1: the client's key directory is unreadable while a server step runs.
LOCKED=""
lock_client_keys() {
    [ "${SK_LOCK:-0}" = 1 ] || return 0
    LOCKED="$1"; chmod 000 "$LOCKED"
    if [ -r "$LOCKED/secret_key.txt" ]; then echo "SK_LOCK: could not lock $LOCKED"; exit 1; fi
}
unlock_client_keys() {
    if [ -n "$LOCKED" ]; then chmod 700 "$LOCKED"; fi
    LOCKED=""
}
trap unlock_client_keys EXIT

# Accuracy + weight-fold contract: the offline fold bakes these same values into
# the plaintext weights, so client and server must agree.
setup_base_env() {
    export OBELISK_BTS1_PRESCALE=${OBELISK_BTS1_PRESCALE:-8}
    export OBELISK_LN2_USCALE=${OBELISK_LN2_USCALE:-10}
    export OBELISK_LN2WIDE_HI3500=${OBELISK_LN2WIDE_HI3500:-1}
    export OBELISK_QKT_COMPLEX=${OBELISK_QKT_COMPLEX:-1}
    export OBELISK_SMV_COMPLEX=${OBELISK_SMV_COMPLEX:-1}
    # Unbiased rounding in Phantom (exact centered ModDown, rounding rescale) and, on layer 2, a
    # real-valued softmax row sum and a paired he_inv bootstrap. Each =0 uses Phantom's fast
    # conversion and floor, or the unpaired layer-2 path.
    export OBELISK_MODDOWN_EXACT=${OBELISK_MODDOWN_EXACT:-1}
    export OBELISK_RESCALE_ROUND=${OBELISK_RESCALE_ROUND:-1}
    export OBELISK_SM2_SIGMA_REAL=${OBELISK_SM2_SIGMA_REAL:-1}
    export OBELISK_SM2_HEINV_PAIR=${OBELISK_SM2_HEINV_PAIR:-1}
}

# The per-task configuration (GD, SM2FIX, SSE and the output pool) for task or
# batch directory $1; sets CONFIG and KEYKIND. Exits if a table is missing.
setup_task_env() {
    local T=$1 B=${1%%_*} f
    # GD (default 1): scale-exact GELU, the bootstrap slot-mean tables and the LN2 variance
    # prescale, with the base task's tables (rte_b256 uses the rte tables).
    unset OBELISK_GELU_EXACT_SCALE OBELISK_BTS1_DC_TABLE OBELISK_LN2_DC_TABLE OBELISK_LN2_VAR_PRESCALE
    CONFIG=base
    if [ "${GD:-1}" = 1 ]; then
        export OBELISK_GELU_EXACT_SCALE=1
        export OBELISK_BTS1_DC_TABLE=server/data/gd_tables/bts1_dc_$B.npy
        export OBELISK_LN2_DC_TABLE=server/data/gd_tables/ln2_dc_$B.npy
        export OBELISK_LN2_VAR_PRESCALE=16
        for f in "$OBELISK_BTS1_DC_TABLE" "$OBELISK_LN2_DC_TABLE"; do
            [ -f "$f" ] || { echo "missing $f"; exit 1; }
        done
        CONFIG="GD"
    fi
    # SM2FIX (default 1): the layer-2 softmax polynomial fitted for the deployed single update pass
    # (degree 11) and the matching layer-2 exp_c rescale, both from training data.
    unset OBELISK_SM2_EXP_COEFFS OBELISK_SM2_EXPC_L2_SCALE
    if [ "${SM2FIX:-1}" = 1 ]; then
        for f in server/data/sm2fix/sm2_exp_coeffs.txt server/data/sm2fix/expc_l2_scale_$B.txt; do
            [ -f "$f" ] || { echo "missing $f"; exit 1; }
        done
        export OBELISK_SM2_EXP_COEFFS=$(cat server/data/sm2fix/sm2_exp_coeffs.txt)
        export OBELISK_SM2_EXPC_L2_SCALE=$(cat server/data/sm2fix/expc_l2_scale_$B.txt)
        CONFIG="$CONFIG + SM2FIX (layer-2 softmax, single-pass fit)"
    fi
    # Paired-bootstrap outputs go to their own memory pool by default: on a 24 GiB card GD or SSE
    # can otherwise run out of memory from pool fragmentation. Predictions do not change;
    # OBELISK_BTS_OUTPUT_POOL=0 keeps every output in the default pool.
    export OBELISK_BTS_OUTPUT_POOL=${OBELISK_BTS_OUTPUT_POOL:-1}
    # SSE (default 1): sparse-secret encapsulation. The main secret has Hamming weight 4096 and the
    # bootstrap raises the modulus under an ephemeral secret of Hamming weight 64; key
    # generation and every layer must agree, so the key records its kind.
    if [ "${SSE:-1}" = 1 ]; then
        export OBELISK_SSE=1; KEYKIND=sse; CONFIG="$CONFIG + SSE (main secret HW 4096, ModRaise secret HW 64)"
    else
        export OBELISK_SSE=0; KEYKIND=sparse
    fi
    # Timing ladder (README.md): a chain override or a different Galois key set needs
    # its own key set, so each override that is set joins the key kind and a cached
    # key set made under other values is not reused. None set: KEYKIND as above.
    local v
    for v in OBELISK_SWEEP_REMAINING OBELISK_SWEEP_ALPHA OBELISK_BTS_KEY_PRUNE \
             OBELISK_BTS_KEY_DROP OBELISK_BTS_KEY_ADD; do
        if [ -n "${!v+x}" ]; then KEYKIND="$KEYKIND,${v#OBELISK_}=${!v}"; fi
    done
}

configure_if_needed() {
    if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
        # shellcheck disable=SC2086  # CMAKE_ARGS is deliberately word-split
        cmake -S . -B "$BUILD_DIR" \
            ${CMAKE_CUDA_ARCHITECTURES:+-DCMAKE_CUDA_ARCHITECTURES=$CMAKE_CUDA_ARCHITECTURES} \
            ${CMAKE_ARGS:-}
    fi
}

case "$MODE" in
    build)
        configure_if_needed
        cmake --build "$BUILD_DIR" -j"$JOBS" --target obelisk
        ;;

    cascade)
        configure_if_needed
        cmake --build "$BUILD_DIR" -j"$JOBS" --target obelisk >/dev/null || {
            echo "build failed"; exit 1; }
        BIN="$BUILD_DIR/bin/obelisk"
        setup_base_env

        TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && TASKS=(sst2)

        for T in "${TASKS[@]}"; do
            D=server/data/$T
            # seconds and PID: two runs of one task started in the same minute
            # would otherwise share the log and read each other's layer rows
            LOG=/tmp/obelisk_${T}_$(date +%m%d_%H%M%S)_$$.log
            T_START=$(date +%s)
            setup_task_env "$T"

            say "OBELISK — encrypted BERT inference on $T"
            step "config : $CONFIG"
            step "device : GPU ${CUDA_VISIBLE_DEVICES:-0}"
            step "log    : $LOG"

            say "[1/4] checking fixtures"
            ok=1
            for f in "$D/folded_12L/pooler_W_folded.npy" "$D/cascade_ref/embedding.npy" \
                     "$D/softmax_exp_c.npy"; do
                if [ -f "$f" ]; then step "ok      $f"
                else step "MISSING $f"; ok=0; fi
            done
            [ $ok -eq 1 ] || { step "run: $PYTHON server/data/generator/provision.py --task $T"; exit 1; }
            mkdir -p "$D/he_chain/ct"
            rm -f "$D/he_chain/head_logits_he.npy"   # a head result always belongs to this run

            say "[2/4] client: keys and input"
            KEYS="$D/he_chain/keys"                   # client only: the secret key
            SK="$KEYS/secret_key.txt"
            KIND="$KEYS/secret_key.kind"              # sse (SSE=1) or sparse (SSE=0)
            EVK="$D/he_chain/eval_keys"               # read by the server steps
            if [ -f "$SK" ] && [ -f "$EVK/manifest.txt" ] && \
               [ "$(cat "$KIND" 2>/dev/null || echo sparse)" = "$KEYKIND" ]; then
                step "reusing $SK ($KEYKIND) and $EVK"
            else
                rm -rf "$KEYS" "$EVK"
                "$BIN" --bert-keygen --task "$T" >>"$LOG" 2>&1
                [ -f "$SK" ] && [ -f "$EVK/manifest.txt" ] || { step "keygen failed — see $LOG"; exit 1; }
                echo "$KEYKIND" > "$KIND"
                step "created $SK ($KEYKIND), stays with the client"
                step "wrote the evaluation keys to $EVK ($(du -sh "$EVK" | cut -f1))"
            fi
            chmod 700 "$KEYS"
            "$BIN" --bert-encrypt-input --task "$T" >>"$LOG" 2>&1 \
                || { step "input encryption failed — see $LOG"; exit 1; }
            step "encrypted the layer-0 input"
            if [ "${SK_LOCK:-0}" = 1 ]; then
                step "SK_LOCK=1: $KEYS is unreadable while each server step runs"
            fi

            say "[3/4] running 12 encrypted layers"
            step "per layer: the server loads the evaluation keys (no secret key) and runs"
            step "attention → bootstrap → FFN → layernorm on ciphertext; the client then"
            step "decrypts the result and compares it against the plaintext reference"
            printf '\n  %-6s %-10s %-10s %-8s %-8s\n' layer elapsed peak keys status
            PEAK=0
            for i in $(seq 0 11); do
                # A layer takes minutes with nothing to print. On a terminal,
                # tick the elapsed time in place so it is visibly alive; the
                # finished row overwrites it.
                L_START=$(date +%s)
                TICK=""
                if [ -t 1 ]; then
                    ( while :; do
                          printf '\r  %-6s %-10s' "$i" "$(( $(date +%s) - L_START ))s ..."
                          sleep 5
                      done ) &
                    TICK=$!
                fi
                # This layer's decrypted outputs must come from this run: drop any earlier copy
                # first, so a failed step or decryption can never be scored with a stale file.
                rm -f "$D/he_chain/layer${i}_server.txt" \
                      "$D/he_chain/layer${i}_he_n.npy" "$D/he_chain/layer${i}_he_a.npy"
                lock_client_keys "$KEYS"
                "$BIN" --bert-step "$i" --task "$T" >>"$LOG" 2>&1; RC=$?
                unlock_client_keys
                if [ $RC -ne 0 ] || [ ! -f "$D/he_chain/layer${i}_server.txt" ]; then
                    [ -n "$TICK" ] && { kill "$TICK" 2>/dev/null; wait "$TICK" 2>/dev/null; }
                    step "layer $i: server step failed — see $LOG"; exit 1
                fi
                "$BIN" --bert-decrypt-layer "$i" --task "$T" >>"$LOG" 2>&1; RC=$?
                if [ ! -f "$D/he_chain/layer${i}_he_n.npy" ] || \
                   [ ! "$D/he_chain/layer${i}_he_n.npy" -nt "$D/he_chain/layer${i}_server.txt" ]; then
                    [ -n "$TICK" ] && { kill "$TICK" 2>/dev/null; wait "$TICK" 2>/dev/null; }
                    step "layer $i: client decryption failed (rc $RC, no output written by this run) — see $LOG"; exit 1
                fi
                if [ "$i" -eq 0 ]; then rm -f "$D/he_chain/ct/input_"*.ctbin
                else rm -f "$D/he_chain/ct/layer$((i-1))_out_"*.ctbin; fi

                read -r SECS GIB KEYSECS < "$D/he_chain/layer${i}_server.txt"
                PEAK=$($PYTHON -c "print(max(float('${PEAK:-0}'), float('${GIB:-0}')))")

                ST=$($PYTHON - "$D" "$i" <<'PYEOF'
import numpy as np, os, sys
d, i = sys.argv[1], int(sys.argv[2])
p = f"{d}/he_chain/layer{i}_he_n.npy"
if not os.path.exists(p): print("MISSING"); raise SystemExit
a = np.load(p)
m = float(np.abs(a).max())
print("DIVERGED" if (m >= 100 or not np.isfinite(a).all()) else "ok")
PYEOF
)
                if [ -n "$TICK" ]; then
                    kill "$TICK" 2>/dev/null; wait "$TICK" 2>/dev/null
                    printf '\r%-48s\r' ""
                fi
                printf '  %-6s %-10s %-10s %-8s %-8s\n' "$i" \
                    "${SECS:-?} s" "${GIB:-?} GiB" "${KEYSECS:-?} s" "$ST"
                [ "$ST" = "ok" ] || { step "layer $i diverged — see $LOG"; exit 1; }
            done
            if [ "${HEAD:-0}" = 1 ]; then
                # HEAD=1: pooler, tanh and classifier on the layer-11 ciphertext; the
                # client decrypts the two logits. Batch directories use the base
                # task's tanh calibration (calibrate_tanh_window.py).
                B=${T%%_*}
                for f in tanh_window.npy tanh_coeffs.npy; do
                    [ -f "$D/$f" ] || cp "server/data/$B/$f" "$D/$f" \
                        || { step "missing server/data/$B/$f"; exit 1; }
                done
                lock_client_keys "$KEYS"
                "$BIN" --bert-head --task "$T" >>"$LOG" 2>&1; RC=$?
                unlock_client_keys
                [ $RC -eq 0 ] && "$BIN" --bert-decrypt-logits --task "$T" >>"$LOG" 2>&1 \
                    || { step "encrypted head failed — see $LOG"; exit 1; }
                rm -f "$D/he_chain/ct/head_logits.ctbin"
                HSECS=$(sed -n 's/.*cls_head elapsed = \([0-9.]*\) s.*/\1/p' "$LOG" | tail -1)
                step "head   ${HSECS:-?} s: pooler, tanh and classifier on ciphertext"
            fi
            rm -f "$D/he_chain/ct/layer11_out_"*.ctbin

            say "[4/4] scoring"
            "$PYTHON" server/data/generator/score_cascade.py --task "$T" 2>&1 \
                | grep -ivE "warning|tqdm|Downloading|cached|Generating|Map:|Loading" \
                | tee -a "$LOG" | sed -n '/accuracy (encrypted)/,$p'

            ELAPSED=$(( $(date +%s) - T_START ))
            # One run processes a full ciphertext batch (256 inputs), so the
            # per-input figure is what a deployment would actually pay.
            AMORT=$($PYTHON -c "print(f'{$ELAPSED/256:.2f}')")
            say "done — $T"
            step "latency           $((ELAPSED / 60)) min total, $((ELAPSED / 12)) s per layer"
            step "                  $AMORT s per input, amortized over the 256-input batch"
            step "memory pool peak  $PEAK GiB (largest server step, without the CUDA context)"
            step "per-layer csv     $D/he_chain/per_layer_results.csv"
            step "full log          $LOG"
            echo
        done
        ;;

    full)
        TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && TASKS=(sst2)
        for T in "${TASKS[@]}"; do
            "$PYTHON" server/data/generator/provision.py --task "$T" --full || exit 1
            BATCHES=("$T")
            for d in server/data/"$T"_b*; do
                [ -d "$d" ] && BATCHES+=("$(basename "$d")")
            done
            "$0" cascade "${BATCHES[@]}" || exit 1
            say "whole validation split — $T (${#BATCHES[@]} batches)"
            "$PYTHON" server/data/generator/score_cascade.py --task "$T" --full 2>&1 \
                | grep -ivE "warning|tqdm|Downloading|cached|Generating|Map:|Loading"
        done
        ;;

    print-env)
        # The environment `cascade` sets for one task or batch directory, as KEY=VALUE
        # lines (fullval/fullval.py passes it to every client and server step).
        [ $# -eq 1 ] || { echo "usage: ./run.sh print-env <task>"; exit 2; }
        setup_base_env
        setup_task_env "$1"
        env | grep '^OBELISK_' | sort
        echo "KEYKIND=$KEYKIND"
        echo "CONFIG=$CONFIG"
        ;;

    fullval)
        # The whole validation split of all four tasks (30 batches) under one client
        # key set, dispatched to GPU hosts; see fullval/fullval.py --help.
        exec "$PYTHON" fullval/fullval.py "$@"
        ;;

    *)
        echo "usage: [GD=1] [SSE=1] [SM2FIX=1] [HEAD=1] [SK_LOCK=1] ./run.sh {build | cascade [task ...] | full [task ...] | fullval --hosts FILE | print-env <task>}"; exit 2 ;;
esac

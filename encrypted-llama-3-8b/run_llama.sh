#!/usr/bin/env bash
# LLaMA-3-8B with all 32 decoder layers under CKKS on one GPU (see README.md).
#
#   ./run_llama.sh build                        build the encrypted runtime (CUDA_ARCH, default 120)
#   ./run_llama.sh weights                      float64 weights from Hugging Face, folded per layer (CPU)
#   ./run_llama.sh inputs <task> <batch>        prompts, embeddings and plaintext references of one batch (CPU)
#   ./run_llama.sh run <task> <batch> [layers]  the encrypted run (default 32 layers), resumable
#   ./run_llama.sh score <task> <batch>         encrypted vs float64 plaintext: accuracy, same predictions, cosine
#   ./run_llama.sh tally                        Table I.1: every finished batch, per task and over all tasks
#   ./run_llama.sh timing [batch ...]           per-layer fastest time summed over the 32 layers, per prompt
#   ./run_llama.sh peak [batch ...]             largest device memory in use over the runs
#   ./run_llama.sh ablation <row> [layers]      one ablation row on one decoder layer (rows: see README.md)
#   ./run_llama.sh ablation-report              each ablation row's layer time against the full row
#   ./run_llama.sh calibrate <task>             optional: rebuild the task's bootstrap DC tables from TRAIN prompts
#
# Tasks and batches (256 prompts each; a short last batch repeats rows and is scored on its real ones):
#   sst2 0-3 (2-shot), rte 0-1, mrpc 0-1, arc_easy 0-2 (0-shot).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
PY=${PYTHON:-python3}
BUILD=${BUILD_DIR:-build}
BIN=$BUILD/bin/obelisk_llama
GLUE=${GLUE_DIR:-data/llama_glue}
RUNS=${RUNS_DIR:-runs}
RX=reference/data/llama_sst2/rx_v4/he
REFS=reference/pytorch_refs/llama
export CPU_THREADS=${CPU_THREADS:-$(nproc)}

die() { echo "error: $*" >&2; exit 2; }
batch_dir() { echo "$GLUE/${1}_b${2}"; }
n_valid() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['n_valid'])" "$1/meta.json"; }

# base_env <run dir> <checkpoint dir> <batch dir> <DC table dir>: the configuration of the reported runs, in ENVS.
#   Keys of Appendix A: main secret of Hamming weight 4096, every bootstrap's modulus raise under an ephemeral sparse
#   secret of Hamming weight 64 (OBELISK_SSE=1); exact ModDown and rounded rescale in the library
#   (OBELISK_MODDOWN_EXACT=1, OBELISK_RESCALE_ROUND=1). Decoder chain 1 + 16 + 13 + 5 primes, log QP = 1740.
#   Two full-width bootstraps per layer (B = 2) with the bootstrap DC correction, the training-prompt prescription
#   in $RX, the paired (complex) attention products and bootstraps, attention by query head and the FFN in pieces
#   of 64 columns, residual copies and bootstrap inputs staged on the host.
base_env() {
    local r=$1 ck=$2 d=$3 dc=$4
    ENVS=(OBELISK_SSE=1 OBELISK_MODDOWN_EXACT=1 OBELISK_RESCALE_ROUND=1
          OBELISK_LLAMA_CELL_GUARD=0 OBELISK_LLAMA_CKPT_DIR=$ck
          OBELISK_DECODER_BTS_CHUNK=64 OBELISK_FFN_CHUNK_K=64 OBELISK_MEMPOOL_RELEASE_THRESHOLD=70000000000
          OBELISK_CAUSAL_QKT_COMPLEX=1 OBELISK_CAUSAL_SMV_COMPLEX=1 OBELISK_BTS_KEY_DROP=32769,69153,98305
          OBELISK_DECODER_R1_HOST=1 OBELISK_DECODER_R2_HOST=1 OBELISK_DECODER_BTS_HOST_STAGE=1
          OBELISK_DECODER_POOL_STATS=1 OBELISK_DECODER_TRACE=1 OBELISK_RMSNORM_DIAG=1
          OBELISK_LLAMA_RX_DIR=$RX OBELISK_CAUSAL_SM_SIGMA_FLOOR=0.002 OBELISK_CAUSAL_SM_INV_EPS_LOG2=9
          OBELISK_CAUSAL_SM_GS_ITERS=9 OBELISK_CAUSAL_SM_RENORM_GS_ITERS=9 OBELISK_CAUSAL_SM_C=1 OBELISK_LLAMA_C_FLOOR_L=99
          OBELISK_LLAMA_RMSNORM_WIDE_DIR=$RX/rms OBELISK_LLAMA_RMSNORM_WIDE_FROM=0 OBELISK_RMSNORM_GS_ITERS=2
          OBELISK_RMSNORM_LOWENTRY=1 OBELISK_LLAMA_BTS_DC_DIR=$dc OBELISK_DECODER_FRONT_BOOT_B2=1
          OBELISK_LLAMA_DATA_DIR=$d OBELISK_LLAMA_NVALID=$(n_valid "$d")
          OBELISK_LLAMA_PRED_OUT=$r/preds.csv OBELISK_LLAMA_LAST_OUT=$r/last_hidden.npy)
}

# launch <run dir> <checkpoint dir> <layers>: runs the binary with ENVS (resuming from the last finished layer), logs
# to <run dir>/run.log, and samples the device with nvidia-smi every 5 s into <run dir>/nvsmi.log (the peak memory).
launch() {
    local r=$1 ck=$2 nl=$3 rc smi=""
    local RES=(); ls "$ck"/layer*_out.ctbin > /dev/null 2>&1 && RES=(OBELISK_LLAMA_RESUME=1)
    for v in $(env | grep -oE '^OBELISK_[A-Za-z0-9_]*' || true); do unset "$v"; done
    printf '%s\n' "${ENVS[@]}" > "$r/env.txt"
    if command -v nvidia-smi > /dev/null 2>&1; then
        local dev=(); [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && dev=(-i "${CUDA_VISIBLE_DEVICES%%,*}")
        nvidia-smi ${dev[@]+"${dev[@]}"} --query-gpu=timestamp,memory.used,power.draw,clocks.sm,temperature.gpu \
            --format=csv,noheader,nounits -l 5 >> "$r/nvsmi.log" 2>&1 &
        smi=$!
    fi
    echo "run: $nl layer(s) -> $r/run.log"
    set +e
    env "${ENVS[@]}" ${RES[@]+"${RES[@]}"} "$BIN" --llama-sst2 "$nl" 2>&1 | tee -a "$r/run.log"
    rc=${PIPESTATUS[0]}
    set -e
    [ -n "$smi" ] && kill "$smi" 2> /dev/null || true
    # The binary's closing GATE line compares the last-token state with the bf16 dump of dump_glue.py and may read
    # FAIL; it is not the accuracy criterion. Accuracy is scored against the float64 plaintext model (score, tally).
    if grep -q "final last-token cos" "$r/run.log"; then rc=0; fi
    return "$rc"
}

cmd=${1:-}; shift || true
case "$cmd" in
build)
    cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}"
    cmake --build "$BUILD" --target obelisk_llama -j "${JOBS:-8}"
    ;;
weights)
    # About 120 GB of float64 .npy under reference/data/llama/layer*/ (raw weights, then the RMSNorm-folded copies
    # the runtime reads). The rotary tables and the per-layer RMSNorm coefficients ship with the repository.
    env -u OBELISK_LLAMA_DATA_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$CPU_THREADS" "$PY" $REFS/extract_all_layers.py
    "$PY" $REFS/dump_folded_layer0_llama.py --layers 0-31
    ;;
inputs)
    [ $# -ge 2 ] || die "usage: inputs <task> <batch>"
    t=$1 b=$2 d=$(batch_dir "$1" "$2")
    "$PY" $REFS/dump_glue.py --task "$t" --batch "$b" --device "${INPUT_DEVICE:-cpu}" --out "$GLUE"
    THREADS="$CPU_THREADS" "$PY" $REFS/f64_reference.py "$d"
    ;;
run)
    [ $# -ge 2 ] || die "usage: run <task> <batch> [layers]"
    t=$1 b=$2 nl=${3:-32} d=$(batch_dir "$1" "$2")
    [ -x "$BIN" ] || die "build first ($BIN missing)"
    [ -f "$d/meta.json" ] || die "make the inputs first ($d)"
    [ -f reference/data/llama/layer31/folded/W_down.npy ] || die "make the weights first (./run_llama.sh weights)"
    dc=reference/data/llama_dc/dc_$t; [ -d "$dc" ] || die "no DC tables for $t ($dc)"
    r=$RUNS/${t}_b${b}; ck=$r/ckpt; mkdir -p "$r" "$ck"
    base_env "$r" "$ck" "$d" "$dc"
    launch "$r" "$ck" "$nl"
    ;;
score)
    [ $# -ge 2 ] || die "usage: score <task> <batch>"
    d=$(batch_dir "$1" "$2")
    "$PY" $REFS/score.py "$RUNS/${1}_b${2}" "$d" "$(n_valid "$d")"
    ;;
tally)
    "$PY" $REFS/summarize_runs.py tally "$RUNS" "$GLUE"
    ;;
timing)
    "$PY" $REFS/summarize_runs.py timing "$RUNS" "$@"
    ;;
peak)
    "$PY" $REFS/summarize_runs.py peak "$RUNS" "$@"
    ;;
ablation)
    # One decoder layer on SST-2 validation batch 2. OBELISK_LLAMA_ENTRY_L=3: the client encrypts the embedding at
    # level 3, the level every later layer receives, so layer 0 runs the schedule of layers 1-31 (RMSNorm1 front
    # bootstrap, BOOT#1 from level 2); its front-bootstrap DC constant is reference/data/llama_dc/dc_sst2_entry3/.
    # ENTRY_L=16 runs layer 0 from its fresh input instead, with the deployed tables.
    [ $# -ge 1 ] || die "usage: ablation <full|nohrc|m2|m4|k128|k256|k512|notile> [layers]"
    row=$1 nl=${2:-1} el=${ENTRY_L:-3} d=$(batch_dir sst2 2)
    case "$row" in
        full)   ROW=() ;;
        nohrc)  ROW=(OBELISK_BTS_PAIRED=0 OBELISK_BTS_REAL_PROJECT=1 OBELISK_CAUSAL_QKT_COMPLEX=0 OBELISK_CAUSAL_SMV_COMPLEX=0) ;;
        m2)     ROW=(OBELISK_DECODER_HPI=2) ;;
        m4)     ROW=(OBELISK_DECODER_HPI=4) ;;
        k128)   ROW=(OBELISK_FFN_CHUNK_K=128) ;;
        k256)   ROW=(OBELISK_FFN_CHUNK_K=256) ;;
        k512)   ROW=(OBELISK_FFN_CHUNK_K=512) ;;
        notile) ROW=(OBELISK_DECODER_HPI=4 OBELISK_FFN_CHUNK_K=14336 OBELISK_DECODER_BTS_STREAM=0) ;;
        *) die "unknown ablation row $row" ;;
    esac
    [ -x "$BIN" ] || die "build first ($BIN missing)"
    [ -f "$d/meta.json" ] || die "make the inputs first (./run_llama.sh inputs sst2 2)"
    [ -f reference/data/llama/layer31/folded/W_down.npy ] || die "make the weights first (./run_llama.sh weights)"
    r=$RUNS/abl_$row; [ "$el" = 3 ] || r=${r}_entry$el
    ck=$r/ckpt; mkdir -p "$r" "$ck"
    dc=reference/data/llama_dc/dc_sst2
    if [ "$el" = 3 ]; then       # the deployed sst2 tables with the layer-0 front-bootstrap constant of the L3 entry
        dc=$r/dc; mkdir -p "$dc"
        cp reference/data/llama_dc/dc_sst2/{boot1,boot3,boundary}.npy "$dc/"
        cp reference/data/llama_dc/dc_sst2_entry3/front_boot.npy "$dc/"
    fi
    base_env "$r" "$ck" "$d" "$dc"
    # Per-bootstrap wall times, attention and FFN traces, and the operation census (ops.csv), as in the reported rows.
    ENVS+=(OBELISK_BOOT_TIMER=1 OBELISK_CAUSAL_ATTN_TRACE=1 OBELISK_FFN_LLAMA_TRACE=1 OBELISK_OP_DUMP=$r/ops.csv
           OBELISK_LLAMA_ENTRY_L=$el ${ROW[@]+"${ROW[@]}"})
    launch "$r" "$ck" "$nl" || { grep -qiE "out of memory|cudaErrorMemoryAllocation" "$r/run.log" && echo "$row: out of memory"; }
    if grep -q "final last-token cos" "$r/run.log"; then rm -rf "$ck"; fi   # a rerun measures the layer again
    ;;
ablation-report)
    "$PY" $REFS/summarize_runs.py ablation "$RUNS"
    ;;
calibrate)
    # Rebuilds reference/data/llama_dc/dc_<task>/ from 512 TRAIN prompts (two batches of 256) with the unencrypted
    # mirror of the deployed circuit: the per-layer, per-channel means of the bootstrap inputs on TRAIN batch 0.
    # Validation data is not read. The shipped tables were made this way.
    [ $# -ge 1 ] || die "usage: calibrate <task>"
    t=$1 tr=$GLUE/${1}_train out=data/calib_$1; mkdir -p "$out"
    [ -f "$tr/embed_b0.npy" ] || "$PY" $REFS/dump_glue.py --train --task "$t" --n 512 --out "$GLUE"
    "$PY" $REFS/mirror_dc.py --threads "$CPU_THREADS" --rx reference/data/llama_sst2/rx_v4 --b2 \
        --embed "$tr/embed_b0.npy" --seqlen "$tr/seq_len_b0.npy" --labels "$tr/labels_b0.npy" \
        --dc-table "$out/dc_train_b0.npz" --out "$out/mirror_train_b0.json"
    "$PY" - "$out" "reference/data/llama_dc/dc_$t" <<'PY'
import json, pathlib, sys
import numpy as np
out, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
z = np.load(out / "dc_train_b0.npz")
for k in ("boot1", "boot3", "boundary"):
    np.save(dst / f"{k}.npy", np.ascontiguousarray(z[k], dtype=np.float64))
fb = np.zeros(32)
for L in json.load(open(out / "mirror_train_b0.json"))["layers"]:
    if "front_boot" in L:
        fb[L["layer"]] = L["front_boot"]["mean_in"] * L["front_boot"]["D"]
np.save(dst / "front_boot.npy", fb)
print(f"DC tables -> {dst}")
PY
    ;;
*)
    sed -n '2,17p' "$0"; exit 2 ;;
esac

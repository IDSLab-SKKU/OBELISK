#!/usr/bin/env bash
# Encrypted calibration of a task's softmax exp_c table on training data (README.md, "Calibration tables").
#
#   server/data/generator/he_calib_on_train.sh <task> <plaintext target> <out.npy>
#   e.g.  server/data/generator/he_calib_on_train.sh sst2 8.8e-3 /tmp/expc_sst2.npy
#
#   1. Plaintext table: calibrate_softmax_exp_c.py on train[0:256] (cascade_calib), each head's
#      row-sum maximum placed at <plaintext target>.
#   2. The same 256 training inputs as an encrypted batch, server/data/<task>_train_b0
#      (dump_batch_fixture.py --split train), starting from the table of step 1.
#   3. Its 12 layers under encryption, with the client and server steps of run.sh and the
#      environment ./run.sh print-env gives for the flags set (GD, SSE, SM2FIX). Before each layer
#      i >= 1 the client re-places that layer's heads from its own decrypted layer i-1 output
#      (patch_expc_he.py): at layer 1 every head at 8.8e-3, at later layers the heads whose row sum
#      would pass 0.7 times the he_inv ceiling.
#   4. The table (build_he_on_train_expc.py): every head of layers 1-11 at 8.8e-3 / (1.5 times its
#      row-sum maximum on the decrypted outputs of step 3); layer 0 from step 1.
#
# Only training data enter. The shipped server/data/<task>/softmax_exp_c.npy is not touched:
# compare <out.npy> with it before replacing it. A rebuilt table is not bit-identical to an earlier
# one, because layers 1-11 are measured on decrypted outputs that carry encryption noise.
# Needs a GPU (12 encrypted layers, as long as one ./run.sh cascade batch), a build (./run.sh build)
# and about 40 GiB under server/data/<task>_train_b0. The decrypted layer outputs stay there; the
# keys and ciphertexts of this calibration run are deleted at the end.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"   # repository root

[ $# -eq 3 ] || { sed -n 3,5p "$0"; exit 2; }
T=$1; TARGET=$2; OUT=$3
BIN=${BUILD_DIR:-build}/bin/obelisk
PY=${PYTHON:-python3}
G=server/data/generator
V=${T}_train_b0
D=server/data/$V
LOG=${LOG:-$D.calib.log}
[ -x "$BIN" ] || { echo "no $BIN: run ./run.sh build first"; exit 1; }

say() { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }

# 1-2: fixtures, the encrypted training batch, and the plaintext starting table
"$PY" $G/provision.py --task "$T" >>"$LOG" 2>&1 || { echo "provision failed, see $LOG"; exit 1; }
"$PY" $G/dump_batch_fixture.py --task "$T" --start 0 --split train >>"$LOG" 2>&1 \
    || { echo "training-batch fixture failed, see $LOG"; exit 1; }
PLAIN=$D/plaintext_softmax_exp_c.npy
"$PY" $G/calibrate_softmax_exp_c.py --task "$T" --target "$TARGET" --out "$PLAIN" >>"$LOG" 2>&1 \
    || { echo "plaintext calibration failed, see $LOG"; exit 1; }
cp "$PLAIN" "$D/softmax_exp_c.npy"
say "plaintext table at target $TARGET -> $PLAIN"

# 3: the cascade's environment for this batch directory (GD / SSE / SM2FIX as set by the caller)
while IFS= read -r line; do
    case $line in OBELISK_*=*) export "${line?}" ;; esac
done < <(./run.sh print-env "$V")
say "environment: $(./run.sh print-env "$V" | sed -n 's/^CONFIG=//p')"

rm -rf "$D/he_chain"; mkdir -p "$D/he_chain/ct"
"$BIN" --bert-keygen --task "$V" >>"$LOG" 2>&1 || { say "key generation failed"; exit 1; }
"$BIN" --bert-encrypt-input --task "$V" >>"$LOG" 2>&1 || { say "input encryption failed"; exit 1; }
for i in $(seq 0 11); do
    if [ "$i" -eq 1 ]; then
        "$PY" $G/patch_expc_he.py --task "$V" --layer 1 --force-all --target 0.0088 >>"$LOG" 2>&1
    elif [ "$i" -ge 2 ]; then
        "$PY" $G/patch_expc_he.py --task "$V" --layer "$i" >>"$LOG" 2>&1
    fi || { say "layer $i: table patch failed"; exit 1; }
    rm -f "$D/he_chain/layer${i}_server.txt" "$D/he_chain/layer${i}_he_n.npy" "$D/he_chain/layer${i}_he_a.npy"
    "$BIN" --bert-step "$i" --task "$V" >>"$LOG" 2>&1 \
        && [ -f "$D/he_chain/layer${i}_server.txt" ] || { say "layer $i: server step failed"; exit 1; }
    "$BIN" --bert-decrypt-layer "$i" --task "$V" >>"$LOG" 2>&1
    [ -f "$D/he_chain/layer${i}_he_n.npy" ] \
        || { say "layer $i: no decrypted output (non-finite or failed), calibration stopped"; exit 1; }
    if [ "$i" -eq 0 ]; then rm -f "$D/he_chain/ct/input_"*.ctbin
    else rm -f "$D/he_chain/ct/layer$((i-1))_out_"*.ctbin; fi
    say "layer $i done"
done

# 4: the table from the decrypted training outputs
"$PY" $G/build_he_on_train_expc.py --base "$T" --variants "$V" --plaintext-l0 "$PLAIN" \
    --out "$OUT" --safety 1.5 2>&1 | tee -a "$LOG" || { say "table build failed"; exit 1; }
rm -rf "$D/he_chain/ct" "$D/he_chain/keys" "$D/he_chain/eval_keys"
say "wrote $OUT; compare it with server/data/$T/softmax_exp_c.npy before replacing the shipped table"

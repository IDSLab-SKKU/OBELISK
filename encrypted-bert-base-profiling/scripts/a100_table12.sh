#!/usr/bin/env bash
# A100 Table 1/2: final configuration, 12 layers, run.sh cascade mrpc, TABLE3 + BOOT_CENSUS (census print set to
# 9 digits by patch_census.py). Runs on the same machine after scripts/a100_chain.sh (Figure 6b) has finished.
# Usage: bash scripts/a100_table12.sh
# Env: as step_common.sh, plus BUILD_DIR (default $TREE/build), T12_OUT (default $TREE/results_a100_t12),
#      WAIT_FOR_FIG6B (1: wait for $OUT/DONE first, as run)
. "$(dirname "${BASH_SOURCE[0]}")/step_common.sh"
. "$(dirname "${BASH_SOURCE[0]}")/parse_t12.sh"
BUILD_DIR=${BUILD_DIR:-$CUR/build}
T=${T12_OUT:-$CUR/results_a100_t12}; mkdir -p "$T"
if [ "${WAIT_FOR_FIG6B:-1}" = 1 ]; then while [ ! -f "$OUT/DONE" ]; do sleep 30; done; fi
[ -f "$OUT/env_R8.sh" ] || rowenv R8
python3 -c 'import numpy' 2>/dev/null || { echo "python3 with numpy is needed (run.sh's divergence check)" >&2; exit 1; }
python3 "$CUR/scripts/patch_census.py" "$CUR/server/1_blocks/bts/src/bts.cu" > "$T/patch.log" 2>&1
export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
cmake --build "$BUILD_DIR" -j64 --target obelisk > "$T/rebuild.log" 2>&1; echo "rc=$?" >> "$T/rebuild.log"
{ cat "$OUT/env_R8.sh"; echo 'export OBELISK_TABLE3=1'; echo 'export OBELISK_BOOT_CENSUS=1'; } > "$T/env_T12.sh"
rm -rf "$H"; mkdir -p "$H/ct"
echo "$(date '+%F %T') t12 start" >> "$T/run.log"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,power.limit --format=csv,noheader > "$T/gpu.txt"
( set +u; source "$T/env_T12.sh"; export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1
  cd "$CUR" && export BUILD_DIR PYTHON=python3 JOBS=4 && exec bash run.sh cascade mrpc ) 2>&1 \
  | while IFS= read -r l; do printf '%(%s)T %s\n' -1 "$l"; done > "$T/t12_cascade.out"
echo "$(date '+%F %T') t12 end" >> "$T/run.log"
lg=$(grep -o '/tmp/obelisk_mrpc_[0-9_]*\.log' "$T/t12_cascade.out" | head -1)
[ -n "$lg" ] && cp "$lg" "$T/t12_steps.log"
mkdir -p "$T/t12_chain"; cp "$H"/layer*_server.txt "$H"/per_layer_results.csv "$H"/results_ct.csv "$T/t12_chain/" 2>/dev/null
du -sb "$H/eval_keys" > "$T/t12_chain/eval_keys_bytes.txt" 2>/dev/null
parse_table3 "$T/t12_steps.log" > "$T/t12_table3.tsv"; parse_census "$T/t12_steps.log" > "$T/t12_census.tsv"
rm -rf "$H"; touch "$T/DONE"

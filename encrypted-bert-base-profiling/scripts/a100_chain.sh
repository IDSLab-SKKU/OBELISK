#!/usr/bin/env bash
# A100: sm_80 build of this tree through run.sh, then scripts/fig6b_a100.sh. scripts/a100_table12.sh waits for it.
# Env: TREE, BUILD_DIR (default $TREE/build), JOBS (64), and the step_common.sh variables.
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD_DIR=${BUILD_DIR:-$TREE/build}
export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
( cd "$TREE" && CMAKE_CUDA_ARCHITECTURES=80 BUILD_DIR="$BUILD_DIR" JOBS=${JOBS:-64} bash run.sh build > "$TREE/build_a100.log" 2>&1; echo "rc=$?" >> "$TREE/build_a100.log" )
grep -q '^rc=0' "$TREE/build_a100.log" && [ -x "$BUILD_DIR/bin/obelisk" ] || { echo "BUILD FAILED (build_a100.log)" >&2; exit 1; }
BIN="$BUILD_DIR/bin/obelisk" bash "$TREE/scripts/fig6b_a100.sh"

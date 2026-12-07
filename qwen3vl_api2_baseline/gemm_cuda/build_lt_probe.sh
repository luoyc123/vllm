#!/usr/bin/env bash
# Compile liblt_probe.so inside the qwen3vl:vllm0.33.0 container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_PATH="${1:-$SCRIPT_DIR/liblt_probe.so}"

g++ -O3 -shared -fPIC \
  -I/opt/cuda-13.0/include \
  "$SCRIPT_DIR/lt_probe.cpp" \
  -o "$OUT_PATH" \
  -L/opt/qwen3vl-venv/lib/python3.12/site-packages/nvidia/cu13/lib \
  -l:libcublasLt.so.13 \
  -Wl,-rpath,/opt/qwen3vl-venv/lib/python3.12/site-packages/nvidia/cu13/lib

echo "Built $OUT_PATH"

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
input=${1:-${INFER_OPS:-}}
: "${input:?provide the infer-ops root or w8a8_kernel.h}"
if [[ "$input" != /* ]]; then input="$PWD/$input"; fi
cd "$(dirname "$0")"
root="$PWD"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
python3 generate.py "$input"
cd build/source
bisheng -O2 -std=c++17 -fPIC -shared -x asc --npu-arch=dav-2201 \
  --cce-disable-asc-reserved-ubuf -I"$ASCEND_HOME_PATH/asc/include" \
  gate34.asc -o libgate34.so -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -lplatform -lascendc_runtime
nm -D libgate34.so | grep ' T run_gate34$'
python3 setup.py build_ext --inplace --force
shopt -s nullglob
extensions=(_gate34_op*.so)
if (( ${#extensions[@]} != 1 )); then
  echo "Expected exactly one _gate34_op extension in build/source" >&2
  exit 1
fi
cp libgate34.so "${extensions[0]}" "$root/"

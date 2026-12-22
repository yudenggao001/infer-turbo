#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
if [[ -n "${1:-}" ]]; then python3 generate_kernel.py "$1"; fi
test -s gate16_kernel.h && test -s qkv17_kernel.h || { echo "Supply path to original w8a8_kernel.h" >&2; exit 1; }
bisheng -O2 -std=c++17 -fPIC -shared -x asc --npu-arch=dav-2201 \
  --cce-disable-asc-reserved-ubuf -I"$ASCEND_HOME_PATH/asc/include" \
  tail20.asc -o libtail20.so -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -lplatform -lascendc_runtime
nm -D libtail20.so | grep ' T run_tail20$'
python3 setup.py build_ext --inplace --force

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
bisheng -O2 -std=c++17 -fPIC -shared -x asc --npu-arch=dav-2201 \
  --cce-disable-asc-reserved-ubuf -I"$ASCEND_HOME_PATH/asc/include" \
  gate18.asc -o libgate18.so -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -lplatform -lascendc_runtime
nm -D libgate18.so | grep ' T run_gate18$'
if [[ ${1:-queue} != raw ]]; then
  python3 setup.py build_ext --inplace --force
fi

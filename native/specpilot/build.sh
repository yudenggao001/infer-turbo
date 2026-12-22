#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=${1:?pass path to infer-ops at a590dfd4fa2026d784ec7f660fb7e039b9468ab7}
kdir="$base/ops/gdn/mega_gdn_mtp_decode/op_kernel"
sha256sum --check --status <(printf '%s  %s\n' a104162d4291886c6914436a566831140e79459ce2033901392cdde7137bf1fb "$kdir/mega_gdn_mtp_decode_opt_kernel.h" 27e27743802cef3f989f3e4d2ac2afb5d46373573acc7f1b4e1e0b0189fac31c "$kdir/mega_gdn_paged_decode_kernel.h")
python3 generate.py "$kdir"
bisheng -O2 -std=c++17 -fPIC -shared -x asc --npu-arch=dav-2201 --cce-disable-asc-reserved-ubuf pilot.asc -o pilot.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lplatform -lascendc_runtime
nm -D pilot.so|grep run_gdn

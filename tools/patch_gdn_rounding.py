"""Match paged MTP's recurrent state to repeated BF16 single-token decode.

Patch a clean infer-ops source tree (a590dfd) in place:
    python patch_gdn_rounding.py /path/to/infer-ops

Or use CANN 9.2.1 opc to rebuild just the 910B BF16 paged kernels in
a new copy of an unpacked infer_ops 0.1.0 wheel (release 0.2.7):
    python patch_gdn_rounding.py /work/pkg --build /work/rounded

The input of --build is the directory containing infer_ops/. Start the
inference process with PYTHONPATH, ASCEND_CUSTOM_OPP_PATH and LD_LIBRARY_PATH
pointing at the copy. The source package and system OPP remain untouched.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from time import monotonic

MTP = "mega_gdn_mtp_decode"
FULL = "mega_gdn_full_decode"
HEADER = "mega_gdn_paged_decode_kernel.h"
BASE = "27e27743802cef3f989f3e4d2ac2afb5d46373573acc7f1b4e1e0b0189fac31c"
TBE = Path("infer_ops/opp/vendors/infer_ops_math/op_impl/ai_core/tbe")
IMPL = TBE / "infer_ops_math_impl"
KERNEL = TBE / "kernel/ascend910b"
BIN = {
    MTP: "MegaGdnMtpDecode_a3e795ef35d6eb062f2d53b8495e76d9",
    FULL: "MegaGdnFullDecode_64f750b1cf9dd69ba3c0007d2140bef4",
}
EXPECTED = {
    f"ascendc/{MTP}/{HEADER}": BASE,
    f"ascendc/{MTP}/mega_gdn_mtp_decode_opt_kernel.h": "a104162d4291886c6914436a566831140e79459ce2033901392cdde7137bf1fb",
    f"ascendc/{MTP}/{MTP}.cpp": "18a57b0ff7071704928129f50f0b01de4e76c046659c9c51392ad3650472f3b8",
    f"ascendc/{FULL}/{FULL}.cpp": "b40b433e44a7bcc82bef6366987c06ab0dd8d7ea795830ce3f1e5042613926bf",
    f"dynamic/{MTP}.py": "a4e1e03584e62289529368b92d02ba759d400ab16a23ed3f3e67ecfbe66a5caa",
    f"dynamic/{FULL}.py": "aea57f0ad58b92cf9e396e0d1eacc5f03e5355a8fa20ae15d51406fbf5291eee",
}

ANCHOR = """    MatVec128<Fla>(predBuf, hDst, qRow, brcVec, accBuf);
    vconv_f322bf16r(roRow, predBuf, 2, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
"""

ROUND = """    // QwenInfer: output uses the FP32 update, as in a one-token call.
    // Carry the checkpoint precision into the next transition. The source
    // of the asynchronous store is read-only until the existing MTE3 fence.
    if constexpr (IsSameType<StateT, bfloat16_t>::value) {
      if (!isLast) {
        auto* saved = reinterpret_cast<__ubuf__ bfloat16_t*>(hSrc);
        // A repeated or omitted page may skip the checkpoint store.
        if (!shouldStore) {
          CastFp32ToState16K<StateT>(saved, hDst);
          pipe_barrier(PIPE_V);
        }
        vconv_bf162f32(hDst, saved, 128, 1, 1, 8, 4);
        vconv_bf162f32(hDst + 8192, saved + 8192, 128, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
      }
    }
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def patch(path, check=False):
    original = path.read_bytes()
    src = original.replace(b"\r\n", b"\n").decode()
    if src.count(ANCHOR + ROUND) == 1:
        src = src.replace(ANCHOR + ROUND, ANCHOR)
    if sha(src.encode()) != BASE or src.count(ANCHOR) != 1:
        raise ValueError(f"Unrecognized paged GDN source: {path}")
    out = src.replace(ANCHOR, ANCHOR + ROUND).encode()
    if b"\r\n" in original:
        out = out.replace(b"\n", b"\r\n")
    if not check and out != original:
        path.write_bytes(out)
    print("Checked" if check else "Patched", path, flush=True)


def read_meta(root, op):
    name = BIN[op]
    folder = root / KERNEL / op
    meta = json.loads((folder / (name + ".json")).read_bytes())
    state = next(t for t in meta["supportInfo"]["inputs"] if t["name"] == "ssmState")
    if state["dtype"] != "bfloat16" or meta["binFileName"] != name:
        raise ValueError(f"Unexpected BF16 specialization for {op}")
    if sha((folder / (name + ".o")).read_bytes()) != meta["sha256"]:
        raise ValueError(f"Binary digest mismatch for {op}")
    return meta


def compile_kernel(root, op):
    name = BIN[op]
    meta = read_meta(root, op)
    folder = root / KERNEL / op
    impl = root / IMPL
    work = root / "build" / op
    out = work / "out"
    out.mkdir(parents=True)
    py = work / (op + ".py")
    driver = (impl / "dynamic" / py.name).read_text(encoding="utf-8")
    # The wheel embeds include paths from its own build machine.
    for key, rel in [(op, "../"), (MTP, "../../mega_gdn_mtp_decode/")]:
        driver = driver.replace(
            f"-I/build/ops/gdn/{op}/op_host/{rel}op_kernel", f"-I{impl}/ascendc/{key}"
        )
    py.write_text(driver, encoding="utf-8")
    spec = {k: meta["supportInfo"][k] for k in ("inputs", "outputs", "attrs")}
    params = {
        "op_type": name.split("_")[0],
        "op_list": [{"bin_filename": name, **spec}],
    }
    param = work / "param.json"
    param.write_text(json.dumps(params, indent=2), encoding="utf-8")
    src = impl / "ascendc" / op / (op + ".cpp")
    command = [
        "opc",
        str(py),
        f"--main_func={op}",
        f"--input_param={param}",
        "--soc_version=Ascend910B1",
        f"--output={out}",
        "--impl_mode=high_performance,optional",
        "--op_mode=dynamic",
        "--simplified_key_mode=0",
        "--optional_input_mode=gen_placeholder",
        "--optional_output_mode=gen_placeholder",
    ]
    start = monotonic()
    print("Compiling", name, flush=True)
    subprocess.run(command, cwd=work, env=dict(os.environ, BUILD_KERNEL_SRC=str(src)), check=True)
    result = json.loads((out / (name + ".json")).read_bytes())
    data = (out / (name + ".o")).read_bytes()
    if sha(data) != result["sha256"] or sha(data) == meta["sha256"]:
        raise ValueError(f"Unexpected compiled binary digest for {op}")
    for key in (
        "binFileName",
        "kernelName",
        "blockDim",
        "magic",
        "opParaSize",
        "parameters",
        "workspace",
        "coreType",
        "kernelList",
    ):
        if meta.get(key) != result.get(key):
            raise ValueError(f"{op}: incompatible {key}")
    # Keep the dispatch keys and package-relative paths from the installed OPP.
    meta["sha256"] = sha(data)
    (folder / (name + ".o")).write_bytes(data)
    (folder / (name + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    read_meta(root, op)
    print(name, meta["sha256"], f"{monotonic() - start:.1f}s", flush=True)


def build(src, dest, check):
    for path, digest in EXPECTED.items():
        if sha((src / IMPL / path).read_bytes()) != digest:
            raise ValueError(f"Unsupported wheel source: {path}")
    for op in BIN:
        read_meta(src, op)
    if check:
        print("Verified both BF16 specializations in", src)
        return
    if dest.is_relative_to(src / "infer_ops") or any(c in str(dest) for c in " \n'\\"):
        raise ValueError("Choose a separate build directory without spaces or quoting")
    if not shutil.which("opc"):
        raise RuntimeError("Load the CANN 9.2.1 environment with opc first")
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copytree(src / "infer_ops", dest / "infer_ops")
    patch(dest / IMPL / "ascendc" / MTP / HEADER)
    for op in BIN:
        compile_kernel(dest, op)
    print("Use", dest, "as the new package root")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="infer-ops source or unpacked wheel root")
    parser.add_argument("--build", type=Path, help="compile the wheel into a fresh directory")
    parser.add_argument("--check", action="store_true", help="verify the input without writing")
    args = parser.parse_args()
    if args.build is None:
        patch(args.root / "ops/gdn" / MTP / "op_kernel" / HEADER, args.check)
    else:
        build(args.root.resolve(), args.build.resolve(), args.check)


if __name__ == "__main__":
    main()

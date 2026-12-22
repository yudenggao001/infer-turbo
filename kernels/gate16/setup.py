# SPDX-License-Identifier: Apache-2.0
"""Build an optional queue-aware torch dispatcher bridge beside libgate16.so."""

import os
from pathlib import Path

import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import NpuExtension

cann = Path(os.environ["ASCEND_HOME_PATH"])
tnpu = Path(torch_npu.__file__).resolve().parent
root = Path(__file__).resolve().parent

setup(
    name="qwen-gate16-experiment",
    version="0.0.1",
    packages=[],
    ext_modules=[
        NpuExtension(
            name="_gate16_op",
            sources=["gate16_op.cpp"],
            include_dirs=[
                str(cann / "include"),
                str(tnpu / "include/third_party/acl/inc"),
            ],
            library_dirs=[str(root), str(cann / "lib64")],
            libraries=["gate16", "ascendcl"],
            extra_compile_args=["-O2", "-g0"],
            extra_link_args=["-Wl,-rpath,$ORIGIN"],
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)

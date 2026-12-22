// SPDX-License-Identifier: Apache-2.0
// Same stream and queue semantics as infer_ops_fused_ext.cpp DispatchAclnn.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_gate16(void*, void*, void*, void*, void*, void*, void*, uint32_t, int32_t);

namespace {
at::Tensor Gate16(const at::Tensor& x, const at::Tensor& w, const at::Tensor& scale,
                  const at::Tensor& token, int64_t formula) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "Gate16 needs NPU");
    const c10::DeviceGuard guard(x.device());
    for (const auto* t : {&x, &w, &scale, &token}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "Expected dense tensors on one NPU");
        auto fmt = at_npu::native::get_npu_format(*t);
        TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Gate16 expects ND");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0, "Unaligned Gate16 input");
    }
    TORCH_CHECK(formula >= -1 && formula <= 2, "Unexpected Gate16 formula");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 5120 && x.size(0) >= 2560 &&
                x.size(0) <= 32768 && x.size(0) % 128 == 0, "Invalid Gate16 row count");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == 68 && w.size(1) == 160 &&
                w.size(2) == 128 && w.size(3) == 32, "Expected packed gate then up");
    TORCH_CHECK(scale.dim() == 1 && scale.size(0) == 8704 && token.dim() == 1 &&
                token.size(0) == x.size(0), "Invalid Gate16 scales");
    TORCH_CHECK(x.scalar_type() == at::kChar && w.scalar_type() == at::kChar &&
                scale.scalar_type() == at::kBFloat16 && token.scalar_type() == at::kFloat,
                "Expected int8/int8/bfloat16/float32");
    auto out = at::empty({x.size(0), formula < 0 ? 8704 : 4352}, x.options().dtype(at::kBFloat16));
    auto scratch = at::empty({20, 3, 128, 128}, x.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=w.data_ptr(), c=scale.data_ptr(), d=token.data_ptr(),
                    y=out.data_ptr(), ws=scratch.data_ptr(), m=x.size(0), formula]() -> int {
        run_gate16(stream, a, b, c, d, y, ws, static_cast<uint32_t>(m), static_cast<int32_t>(formula));
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenGate16");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return out;
}
}
TORCH_LIBRARY(qwen_gate16, m) {
    m.def("run(Tensor x, Tensor w, Tensor scale, Tensor token, int formula) -> Tensor");
}
TORCH_LIBRARY_IMPL(qwen_gate16, PrivateUse1, m) {
    m.impl("run", TORCH_FN(Gate16));
}

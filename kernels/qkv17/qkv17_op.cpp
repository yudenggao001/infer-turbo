// SPDX-License-Identifier: Apache-2.0
// Same stream and queue semantics as infer_ops_fused_ext.cpp DispatchAclnn.
#include <ATen/ATen.h>
#include <tuple>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_qkv17(void*, void*, void*, void*, void*, void*, void*, void*, uint32_t);

namespace {
std::tuple<at::Tensor, at::Tensor> Qkv17(const at::Tensor& x, const at::Tensor& w, const at::Tensor& scale,
                  const at::Tensor& token) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "Qkv17 needs NPU");
    const c10::DeviceGuard guard(x.device());
    for (const auto* t : {&x, &w, &scale, &token}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "Expected dense tensors on one NPU");
        auto fmt = at_npu::native::get_npu_format(*t);
        TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Qkv17 expects ND");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0, "Unaligned Qkv17 input");
    }
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 5120 && x.size(0) > 2432 &&
                x.size(0) <= 32768, "Invalid Qkv17 row count");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == 32 && w.size(1) == 160 &&
                w.size(2) == 128 && w.size(3) == 32, "Expected packed QKV then Z");
    TORCH_CHECK(scale.dim() == 1 && scale.size(0) == 4096 && token.dim() == 1 &&
                token.size(0) == x.size(0), "Invalid Qkv17 scales");
    TORCH_CHECK(x.scalar_type() == at::kChar && w.scalar_type() == at::kChar &&
                scale.scalar_type() == at::kBFloat16 && token.scalar_type() == at::kFloat,
                "Expected int8/int8/bfloat16/float32");
    auto out = at::empty({x.size(0), 2560}, x.options().dtype(at::kBFloat16));
    auto z = at::empty({x.size(0), 1536}, x.options().dtype(at::kBFloat16));
    auto scratch = at::empty({20, 3, 128, 128}, x.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=w.data_ptr(), c=scale.data_ptr(), d=token.data_ptr(),
                    y=out.data_ptr(), g=z.data_ptr(), ws=scratch.data_ptr(), m=x.size(0)]() -> int {
        run_qkv17(stream, a, b, c, d, y, g, ws, static_cast<uint32_t>(m));
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenQkv17");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return std::make_tuple(out, z);
}
}
TORCH_LIBRARY(qwen_qkv17, m) {
    m.def("run(Tensor x, Tensor w, Tensor scale, Tensor token) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_qkv17, PrivateUse1, m) {
    m.impl("run", TORCH_FN(Qkv17));
}

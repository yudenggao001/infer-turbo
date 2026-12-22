// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_mm22(void*, void*, void*, void*, void*, void*, void*,
                         uint32_t, uint32_t, uint32_t, uint32_t);

namespace {
using Tensor = at::Tensor;

void Validate(const Tensor& t, const Tensor& x) {
    TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                t.data_ptr() != nullptr && reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0,
                "MM22 needs aligned contiguous tensors on one device");
    const auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Expected ND storage");
}

Tensor Run(const Tensor& x, const Tensor& w, const Tensor& scale, const Tensor& token, int64_t mode) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && mode >= 0 && mode <= 2,
                "MM22 requires NPU and mode 0..2");
    const c10::DeviceGuard guard(x.device());
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 32 &&
                x.scalar_type() == at::kChar && scale.dim() == 1 &&
                scale.scalar_type() == at::kBFloat16, "Expected INT8 x[1..32,K], BF16 scale[N]");
    TORCH_CHECK((scale.size(0) == 5120 && (x.size(1) == 4352 || x.size(1) == 1536)) ||
                (x.size(1) == 5120 && (scale.size(0) == 4096 || scale.size(0) == 3584)),
                "Unsupported TP4 projection");
    const uint32_t m = x.size(0), n = scale.size(0), k = x.size(1);
    TORCH_CHECK(w.scalar_type() == at::kChar && w.dim() == 4 && w.size(0) == n/128 &&
                w.size(1) == k/32 && w.size(2) == 128 && w.size(3) == 32, "Bad packed weights");
    TORCH_CHECK(token.scalar_type() == at::kFloat && token.dim() == 1 &&
                token.size(0) == m, "Expected FP32 per-token scale[M]");
    Validate(x, x);
    Validate(w, x);
    Validate(scale, x);
    Validate(token, x);
    auto y = at::empty({m, n}, x.options().dtype(at::kBFloat16));
    auto scratch = at::empty({n/256, 2, 32, 128}, x.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=w.data_ptr(), s=scale.data_ptr(), t=token.data_ptr(),
                    d=y.data_ptr(), ws=scratch.data_ptr(), m, n, k, mode]() -> int {
        run_mm22(stream, a, b, s, t, d, ws, m, static_cast<uint32_t>(mode), n, k);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenMm22");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return y;
}
}
TORCH_LIBRARY(qwen_mm22, m) {
    m.def("mm(Tensor x, Tensor w, Tensor scale, Tensor token, int mode) -> Tensor");
}
TORCH_LIBRARY_IMPL(qwen_mm22, PrivateUse1, m) {
    m.impl("mm", TORCH_FN(Run));
}

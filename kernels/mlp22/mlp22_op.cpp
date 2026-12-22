// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_quant22(void*, void*, void*, void*, uint32_t);
extern "C" void run_mlp22(void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t);

namespace {
using Tensor = at::Tensor;
void CheckTensor(const Tensor& t, const Tensor& x) {
    TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                t.data_ptr() != nullptr && reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0,
                "MLP22 requires aligned contiguous tensors on one device");
    auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Expected ND tensor");
}
void CheckX(const Tensor& x) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                x.size(0) >= 1 && x.size(0) <= 10240 && x.size(1) == 4352,
                "Expected [1..10240,4352] BF16");
    CheckTensor(x, x);
}

std::tuple<Tensor, Tensor> Quant(const Tensor& x) {
    const c10::DeviceGuard guard(x.device());
    CheckX(x);
    const uint32_t m = static_cast<uint32_t>(x.size(0));
    auto q = at::empty({m, 4352}, x.options().dtype(at::kChar));
    auto step = at::empty({m}, x.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=q.data_ptr(), c=step.data_ptr(), m]() -> int {
        run_quant22(stream, a, b, c, m);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenMlp22Quant");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return {q, step};
}

std::tuple<Tensor, Tensor, Tensor> Down(const Tensor& x, const Tensor& w, const Tensor& scale,
                                        bool audit) {
    const c10::DeviceGuard guard(x.device());
    CheckX(x);
    CheckTensor(w, x);
    CheckTensor(scale, x);
    TORCH_CHECK(x.size(0) >= 1280, "MLP22 is a prefill-only experiment");
    TORCH_CHECK(w.scalar_type() == at::kChar && w.dim() == 4 && w.size(0) == 40 &&
                w.size(1) == 136 && w.size(2) == 128 && w.size(3) == 32, "Bad packed down weights");
    TORCH_CHECK(scale.scalar_type() == at::kBFloat16 && scale.dim() == 1 && scale.size(0) == 5120,
                "Bad channel scales");
    const uint32_t m = static_cast<uint32_t>(x.size(0));
    // 80 row tiles maximum. A CTA can have three full stripes plus
    // up to two partial stripes, or four full stripes.
    const uint32_t banks = audit ? 5U : 2U;
    auto q = at::empty({20 * banks * 128, 4352}, x.options().dtype(at::kChar));
    auto step = at::empty({20 * banks * 128}, x.options().dtype(at::kFloat));
    auto y = at::empty({m, 5120}, x.options());
    auto scratch = at::empty({20, 3, 128, 128}, x.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=w.data_ptr(), c=scale.data_ptr(), d=q.data_ptr(),
                    e=step.data_ptr(), out=y.data_ptr(), ws=scratch.data_ptr(), m, banks]() -> int {
        run_mlp22(stream, a, b, c, d, e, out, ws, m, banks);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenMlp22Down");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return {y, q, step};
}
}
TORCH_LIBRARY(qwen_mlp22, m) {
    m.def("quant(Tensor x) -> (Tensor, Tensor)");
    m.def("down(Tensor x, Tensor w, Tensor scale, bool audit) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_mlp22, PrivateUse1, m) {
    m.impl("quant", TORCH_FN(Quant));
    m.impl("down", TORCH_FN(Down));
}

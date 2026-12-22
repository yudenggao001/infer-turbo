// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_qk22_pack(void*, void*, void*, void*, void*, void*, uint32_t);
extern "C" void run_qk22_rope(void*, void*, void*, void*, void*, void*, void*, uint32_t);

namespace {
using T = at::Tensor;
void validate(const T& t, c10::Device device) {
    TORCH_CHECK(t.device() == device && device.type() == c10::DeviceType::PrivateUse1,
                "QK22 requires a single NPU");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.is_contiguous() && t.data_ptr() &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % 32U == 0, "Need aligned contiguous BF16");
    auto format = at_npu::native::get_npu_format(t);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW, "Need ND");
}

std::tuple<T, T, T, T> qk22Pack(const T& x) {
    const c10::DeviceGuard guard(x.device());
    validate(x, x.device());
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 3584 && x.size(0) > 0 &&
                x.size(0) <= 32768, "Expected [T,3584]");
    auto n = x.size(0);
    auto q = at::empty({n, 6, 256}, x.options());
    auto k = at::empty({n, 1, 256}, x.options());
    auto v = at::empty_like(k);
    auto g = at::empty_like(q);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=q.data_ptr(), c=k.data_ptr(), d=v.data_ptr(),
                    e=g.data_ptr(), n]() -> int {
        run_qk22_pack(stream, a, b, c, d, e, static_cast<uint32_t>(n));
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenPack22");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return std::make_tuple(q, k, v, g);
}

std::tuple<T, T> qk22Rope(const T& q, const T& k, const T& cos, const T& sin) {
    const c10::DeviceGuard guard(q.device());
    for (auto* t : {&q, &k, &cos, &sin}) validate(*t, q.device());
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(0) <= 32768 &&
                q.size(1) == 6 && q.size(2) == 256, "Expected Q [T,6,256]");
    const auto n = q.size(0);
    TORCH_CHECK(k.dim() == 3 && k.size(0) == n && k.size(1) == 1 && k.size(2) == 256,
                "Expected K [T,1,256]");
    TORCH_CHECK(cos.dim() == 2 && cos.size(0) == 7*n && cos.size(1) == 32 &&
                sin.sizes() == cos.sizes(), "Expected two tables [7*T,32]");
    auto qo = at::empty_like(q);
    auto ko = at::empty_like(k);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=q.data_ptr(), b=k.data_ptr(), c=cos.data_ptr(), d=sin.data_ptr(),
                    e=qo.data_ptr(), f=ko.data_ptr(), n]() -> int {
        run_qk22_rope(stream, a, b, c, d, e, f, static_cast<uint32_t>(n));
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenRope22");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return std::make_tuple(qo, ko);
}
}

TORCH_LIBRARY(qwen_qk22, m) {
    m.def("pack(Tensor x) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("rope(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_qk22, PrivateUse1, m) {
    m.impl("pack", TORCH_FN(qk22Pack));
    m.impl("rope", TORCH_FN(qk22Rope));
}

// SPDX-License-Identifier: Apache-2.0
// Same queue and scratch lifetime as Gate16 and QKV17.
#include <ATen/ATen.h>
#include <tuple>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_tail20(void*, void*, void*, void*, void*, void*, void*, void*, int32_t, int32_t);

namespace {
using at::Tensor;
using Pair = std::tuple<Tensor, Tensor>;

Pair Dispatch(const Tensor& x, const Tensor& w, const Tensor& scale,
              const Tensor& token, int32_t plan, bool debug) {
    const bool gate = plan == 19 || plan == 20;
    const int64_t n = gate ? 8704 : 4096;
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "Tail20 needs NPU");
    const c10::DeviceGuard guard(x.device());
    for (const auto* t : {&x, &w, &scale, &token}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "Expected dense tensors on one NPU");
        auto fmt = at_npu::native::get_npu_format(*t);
        TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Tail20 expects ND");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0, "Unaligned input");
    }
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 5120 && x.size(0) == 2048, "Tail20 needs [2048,5120]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == n / 128 && w.size(1) == 160 &&
                w.size(2) == 128 && w.size(3) == 32, "Invalid packed weight");
    TORCH_CHECK(scale.dim() == 1 && scale.size(0) == n && token.dim() == 1 &&
                token.size(0) == 2048, "Invalid scales");
    TORCH_CHECK(x.scalar_type() == at::kChar && w.scalar_type() == at::kChar &&
                scale.scalar_type() == at::kBFloat16 && token.scalar_type() == at::kFloat,
                "Expected int8/int8/bfloat16/float32");
    const auto opts = x.options().dtype(at::kBFloat16);
    auto out = at::empty({2048, gate ? (debug ? 8704 : 4352) : 2560}, opts);
    auto z = gate ? out : at::empty({2048, 1536}, opts);
    auto scratch = at::empty({20, 3, 128, 128}, x.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=w.data_ptr(), c=scale.data_ptr(), d=token.data_ptr(),
                    y=out.data_ptr(), g=z.data_ptr(), ws=scratch.data_ptr(), plan, debug]() -> int {
        run_tail20(stream, a, b, c, d, y, g, ws, plan, debug ? -1 : 0);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name(gate ? "QwenGate2048" : "QwenQkv2048");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return std::make_tuple(out, z);
}

Tensor Gate(const Tensor& x, const Tensor& w, const Tensor& scale,
            const Tensor& token, int64_t plan, bool debug) {
    TORCH_CHECK(plan == 19 || plan == 20, "Expected gate plan 19 or 20");
    return std::get<0>(Dispatch(x, w, scale, token, static_cast<int32_t>(plan), debug));
}

Pair Qkv(const Tensor& x, const Tensor& w, const Tensor& scale, const Tensor& token, int64_t plan) {
    TORCH_CHECK(plan == 40 || plan == 41, "Expected QKV plan 40 or 41");
    return Dispatch(x, w, scale, token, static_cast<int32_t>(plan), false);
}
}
TORCH_LIBRARY(qwen_tail20, m) {
    m.def("gate(Tensor x, Tensor w, Tensor scale, Tensor token, int plan, bool debug) -> Tensor");
    m.def("qkv(Tensor x, Tensor w, Tensor scale, Tensor token, int plan) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_tail20, PrivateUse1, m) {
    m.impl("gate", TORCH_FN(Gate));
    m.impl("qkv", TORCH_FN(Qkv));
}

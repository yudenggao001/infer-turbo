// SPDX-License-Identifier: Apache-2.0
// Keep the control's queue bridge unchanged.
#include "gate16_op.cpp"

extern "C" void run_gate34(void*, void*, void*, void*, void*, void*, void*, void*, void*,
                            uint32_t, uint32_t);

namespace {
using T = at::Tensor;
std::tuple<T,T,T> Gate34(const T& x, const T& w, const T& scale,
                          const T& token, bool separate) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "Gate34 needs NPU");
    const c10::DeviceGuard guard(x.device());
    for (const auto* t : {&x, &w, &scale, &token}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "Expected dense tensors on one NPU");
        auto fmt = at_npu::native::get_npu_format(*t);
        TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Gate34 expects ND");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0, "Unaligned Gate34 input");
    }
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 5120 && x.size(0) >= 2560 &&
                x.size(0) <= 10240 && x.size(0) % 128 == 0, "Invalid Gate34 row count");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == 68 && w.size(1) == 160 &&
                w.size(2) == 128 && w.size(3) == 32, "Expected packed gate then up");
    TORCH_CHECK(scale.dim() == 1 && scale.size(0) == 8704 && token.dim() == 1 &&
                token.size(0) == x.size(0), "Invalid Gate34 scales");
    TORCH_CHECK(x.scalar_type() == at::kChar && w.scalar_type() == at::kChar &&
                scale.scalar_type() == at::kBFloat16 && token.scalar_type() == at::kFloat,
                "Expected int8/int8/bfloat16/float32");
    const uint32_t m = static_cast<uint32_t>(x.size(0));
    auto out = at::empty({x.size(0), 4352}, x.options().dtype(at::kBFloat16));
    auto q = at::empty({x.size(0), 4352}, x.options());
    auto step = at::empty({x.size(0)}, x.options().dtype(at::kFloat));
    auto scratch = at::empty({20, 3, 128, 128}, x.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=w.data_ptr(), c=scale.data_ptr(), d=token.data_ptr(),
                    y=out.data_ptr(), ws=scratch.data_ptr(), codes=q.data_ptr(),
                    steps=step.data_ptr(), m, separate]() -> int {
        run_gate34(stream, a, b, c, d, y, ws, codes, steps, m, separate ? 1U : 0U);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenGate34");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return {out, q, step};
}
}

TORCH_LIBRARY(qwen_gate34, m) {
    m.def("run(Tensor x, Tensor w, Tensor scale, Tensor token, bool separate) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_gate34, PrivateUse1, m) {
    m.impl("run", TORCH_FN(Gate34));
}

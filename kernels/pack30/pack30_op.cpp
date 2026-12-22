// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_pack30_gdn(void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t);

namespace {
using T = at::Tensor;
void validate(const T& t, c10::Device device) {
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && t.device() == device,
                "PACK30 requires a single NPU");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.data_ptr() &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % 32U == 0, "Need aligned BF16");
    auto format = at_npu::native::get_npu_format(t);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW, "Need ND tensors");
}

std::tuple<T, T, T, T> pack30Gdn(const T& x, const T& ab) {
    const c10::DeviceGuard guard(x.device());
    validate(x, x.device());
    validate(ab, x.device());
    TORCH_CHECK(x.dim() == 3 && x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == 8 &&
                x.size(2) == 4096 && x.is_contiguous(), "Expected dense QKVZ [B=1..8,8,4096]");
    auto batch = x.size(0);
    TORCH_CHECK(ab.dim() == 3 && ab.size(0) == batch && ab.size(1) == 8 && ab.size(2) == 24 &&
                ab.stride(2) == 1 && (ab.stride(1) == 24 || ab.stride(1) == 32) &&
                (batch == 1 || ab.stride(0) == 8 * ab.stride(1)),
                "Expected AB [B,8,24] with row stride 24 or 32");
    const uint32_t rows = static_cast<uint32_t>(batch * 8);
    const uint32_t stride = static_cast<uint32_t>(ab.stride(1));
    auto qkv = at::empty({batch, 8, 2560}, x.options());
    auto z = at::empty({batch, 8, 1536}, x.options());
    auto a = at::empty({batch, 8, 12}, x.options());
    auto b = at::empty({batch, 8, 12}, x.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto run = [stream, src=x.data_ptr(), aux=ab.data_ptr(), q=qkv.data_ptr(), g=z.data_ptr(),
                u=a.data_ptr(), v=b.data_ptr(), rows, stride]() -> int {
        run_pack30_gdn(stream, src, aux, q, g, u, v, rows, stride);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenPack30");
    cmd.SetCustomHandler(run);
    cmd.Run();
    return std::make_tuple(qkv, z, a, b);
}
}  // namespace

TORCH_LIBRARY(qwen_pack30, m) {
    m.def("pack(Tensor qkvz, Tensor ab) -> (Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_pack30, PrivateUse1, m) {
    m.impl("pack", TORCH_FN(pack30Gdn));
}

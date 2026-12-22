// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void run_p2p20(void*, void*, void*, void*, void*, void*, void*,
                         void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, float, uint32_t, uint32_t);
extern "C" void run_p2p20_probe(void*, void*, void*, void*, uint32_t, uint32_t);
namespace {
using Tensor = at::Tensor;
void check_mode(int64_t mode) {
    TORCH_CHECK(mode >= 0 && mode < 192 && (mode & 3) < 3 && ((mode >> 2) & 7) < 6,
                "Invalid P2P20 quantization mode");
}

std::tuple<Tensor, Tensor> probe(const Tensor& x, int64_t mode) {
    check_mode(mode);
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "P2P20 requires NPU");
    const c10::DeviceGuard guard(x.device());
    auto fmt = at_npu::native::get_npu_format(x);
    TORCH_CHECK((fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW) && x.is_contiguous() &&
                x.scalar_type()==at::kBFloat16 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0 &&
                x.dim()==2 && x.size(1)==5120 && x.size(0)>0 && x.size(0)<=512, "Expected [T,5120] BF16");
    auto y = at::empty(x.sizes(), x.options().dtype(at::kChar));
    auto s = at::empty({x.size(0)}, x.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto handler = [stream, a=x.data_ptr(), b=y.data_ptr(), c=s.data_ptr(), n=x.size(0), mode]() -> int {
        run_p2p20_probe(stream, a, b, c, n, mode);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenP2P20Probe");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return {y, s};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> run(const Tensor& x, const Tensor& res, const Tensor& gamma,
                               const Tensor& ipc, const Tensor& gen, int64_t rank,
                               int64_t p0, int64_t p1, int64_t p2, double eps, int64_t mode, bool audit) {
    check_mode(mode);
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "P2P20 requires NPU");
    const c10::DeviceGuard guard(x.device());
    for (const auto* t : {&x, &res, &gamma, &ipc, &gen}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "Expected contiguous on one NPU");
        // infer_ops wraps its symmetric byte allocation via torch::from_blob.
        // This memory has a real device pointer but no torch_npu format metadata.
        if (t != &ipc) {
            auto fmt = at_npu::native::get_npu_format(*t);
            TORCH_CHECK(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW, "Expected ND format");
        }
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0, "Misaligned input");
    }
    TORCH_CHECK(x.dim()==2 && x.size(1)==5120 && x.size(0)>=8 && x.size(0)<=128, "Expected [T,5120]");
    int64_t rows = x.size(0);
    TORCH_CHECK(rows%4==0, "Shard requires T divisible by four");
    int64_t local = rows/4;
    TORCH_CHECK(res.dim()==2 && res.size(0)==local && res.size(1)==5120, "Bad residual shard");
    TORCH_CHECK(gamma.dim()==1 && gamma.size(0)==5120, "Bad gamma");
    for (const auto* t : {&x, &res, &gamma}) {
        TORCH_CHECK(t->scalar_type()==at::kBFloat16, "Expected BF16");
    }
    TORCH_CHECK(gen.scalar_type()==at::kLong && gen.numel()==384 &&
                ipc.scalar_type()==at::kByte && ipc.dim()==1 && ipc.storage_offset()==0 &&
                ipc.numel()==3*3956736LL && ipc.data_ptr()!=nullptr, "Bad ring");
    TORCH_CHECK(rank>=0 && rank<4 && eps>0.0, "Bad TP rank or norm epsilon");
    for (auto p : {p0,p1,p2}) {
        TORCH_CHECK(p > 0 && p % 32 == 0, "Bad peer mapping");
    }
    auto y = at::empty(x.sizes(), x.options().dtype(at::kChar));
    auto scale = at::empty({rows}, x.options().dtype(at::kFloat));
    auto debug = at::empty({audit ? local : 0, int64_t{5120}}, x.options());
    auto out = at::empty_like(res);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    uint32_t grid = rows/4;
    auto handler = [=, a=x.data_ptr(), b=res.data_ptr(), c=gamma.data_ptr(), d=ipc.data_ptr(),
                     e=gen.data_ptr(), f=y.data_ptr(), g=out.data_ptr(), sc=scale.data_ptr(),
                     dbg=audit ? debug.data_ptr() : nullptr]() -> int {
        run_p2p20(stream, a, b, c, d, e, f, sc, g, dbg, reinterpret_cast<void*>(p0),
                   reinterpret_cast<void*>(p1), reinterpret_cast<void*>(p2),
                   rank, rows, static_cast<float>(eps), grid, mode);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("QwenP2P20Shard");
    cmd.SetCustomHandler(handler);
    cmd.Run();
    return {y, scale, out, debug};
}
}
TORCH_LIBRARY(qwen_p2p20, m) {
    m.def("run(Tensor x, Tensor residual, Tensor gamma, Tensor(a!) ipc, Tensor(b!) gen, "
          "int rank, int p0, int p1, int p2, float eps, int mode, bool audit) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("probe(Tensor x, int mode) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen_p2p20, PrivateUse1, m) {
    m.impl("run", TORCH_FN(run));
    m.impl("probe", TORCH_FN(probe));
}

// SPDX-License-Identifier: Apache-2.0
// A private pair of 96 KiB UB banks per vector sub-block. Each bank is
// shared in time by two-row quantization and one 64x128 output epilogue.
// Requires kernel_operator.h and c_api/asc_simd.h. No TPipe allocator.
#pragma once
namespace qwen_mlp22 {
constexpr uint32_t K22 = 4352U;
constexpr uint32_t Pair22 = 2U * K22;
constexpr uint32_t Bank22 = 96U * 1024U;
constexpr uint32_t Work22 = 2048U;
constexpr uint32_t Stripe22 = 40U;
static_assert(10U * Pair22 + 4U * Work22 <= Bank22);
static_assert(2U * Bank22 == 192U * 1024U);

// One contiguous segment per CTA for a whole row stripe. The terminal
// remainder may wrap at most once. Separate storage is used even for
// different CTAs projecting disjoint columns of the same 128 input rows.
__aicore__ inline uint32_t Segment22(uint32_t idx, uint32_t striped, uint32_t base) {
    return idx < striped ? idx / Stripe22 :
        striped / Stripe22 + ((base % Stripe22) + idx - striped) / Stripe22;
}

__aicore__ inline uint32_t Row22(uint32_t segment, uint32_t bid, uint32_t banks) {
    return (bid * banks + segment % banks) * 128U;
}

__aicore__ inline void Quant22(__gm__ bfloat16_t* x, __gm__ int8_t* q, __gm__ float* s,
                               uint32_t src, uint32_t dst, uint32_t m, uint32_t& pass) {
    using namespace AscendC;
    if (src >= m) return;
    constexpr uint32_t H = K22;
    const uint32_t rows = src + 1U < m ? 2U : 1U;
    const uint32_t n = rows * H;
    const uint32_t bank = pass++ & 1U;
    const uint32_t off = bank * Bank22;
    const auto e = static_cast<event_t>(bank);
    LocalTensor<bfloat16_t> bf(TPosition::VECCALC, off, Pair22);
    LocalTensor<float> v(TPosition::VECCALC, off + 2U * Pair22, Pair22);
    LocalTensor<float> t(TPosition::VECCALC, off + 6U * Pair22, Pair22);
    LocalTensor<float> w(TPosition::VECCALC, off + 10U * Pair22, Work22);
    GlobalTensor<bfloat16_t> input;
    GlobalTensor<int8_t> codes;
    GlobalTensor<float> steps;
    input.SetGlobalBuffer(x);
    codes.SetGlobalBuffer(q);
    steps.SetGlobalBuffer(s);
    auto stage = w[1088];
    auto peak = w[1216];
    auto step = w[1224];
    auto full = w[1232];
    auto inv = w[1240];
    auto brc = w[1248];
    auto integers = t.ReinterpretCast<int32_t>();
    auto low = bf.ReinterpretCast<half>();
    auto out = t.ReinterpretCast<int8_t>();
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, e);
    DataCopy(bf, input[src * H], n);
    asc_sync_notify(PIPE_MTE2, PIPE_V, e);
    asc_sync_wait(PIPE_MTE2, PIPE_V, e);
    // The preceding low-level output conversion may leave a count mask.
    asc_set_mask_norm();
    asc_set_vector_mask(~0ULL, ~0ULL);

    // Fold 4352 -> 544 -> 512 -> 64 -> 1. The last 32 values of
    // each 544-element row are folded into its first 32 lanes.
    Cast(v, bf, RoundMode::CAST_NONE, n);
    Duplicate(full, 127.0f, 8);
    Duplicate(peak, 1.0f, 8);
    PipeBarrier<PIPE_V>();
    Abs(t, v, n);
    PipeBarrier<PIPE_V>();
    BlockReduceMax(w, t, rows * 68U, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams merge(1, 1, 1, 68, 68, 68);
    Max(w, w, w[512], 32, rows, merge);
    PipeBarrier<PIPE_V>();
    BlockReduceMax(stage, w, 8, 64, 1, 1, 8);
    if (rows == 2U) BlockReduceMax(stage[64], w[544], 8, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak, stage, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    // Same mul.mul127.fp32.raw arithmetic as the 5120-wide P2P20
    // selector. A separate 4352-wide gate is mandatory before use.
    Muls(step, peak, 1.0f / 127.0f, 8);
    Div(inv, full, peak, 8);
    PipeBarrier<PIPE_V>();
    Brcb(brc, inv, 1, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams scalar(1, 1, 0, 8, 8, 0);
    Mul(v, v, brc, 64, 68, scalar);
    if (rows == 2U) Mul(v[H], v[H], brc[8], 64, 68, scalar);
    PipeBarrier<PIPE_V>();
    Cast(integers, v, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(v, integers, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(low, v, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(out, low, RoundMode::CAST_RINT, n);
    asc_set_mask_norm();
    asc_set_vector_mask(~0ULL, ~0ULL);
    asc_sync_notify(PIPE_V, PIPE_MTE3, e);
    asc_sync_wait(PIPE_V, PIPE_MTE3, e);
    DataCopy(codes[dst * H], out, n);
    const DataCopyExtParams copy{1, rows * 4U, 0, 0, 0};
    DataCopyPad(steps[dst], step, copy);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, e);
}
} // namespace qwen_mlp22

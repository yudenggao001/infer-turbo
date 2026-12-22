// SPDX-License-Identifier: Apache-2.0
// Short-row TP4 kernels adapted from infer-ops' W8A8 instruction sequence.
// Original DeepGEMM Ascend arch22 quant_matmul.hpp, Copyright (c) 2026 DeepSeek,
// MIT license. See LICENSE.DeepGEMM, LICENSE.infer-ops and NOTICE.infer-ops.
#pragma once
#include <c_api/asc_simd.h>

namespace mm22 {
constexpr uint32_t BN = 128, BK = 256, BM = 32, Stages = 8;
constexpr uint32_t Tile = BM * BN;

// Exactly two complete 128-column output panels per AIC and two AIVs.
// Mode 0: retain A, finish one column before the next.
// Mode 1: retain A, alternate columns on each K tile to share L0A.
// Mode 2: as mode 1, but load A in 256-byte segments with the weight stream.
template<uint32_t N, uint32_t K, uint32_t Mode>
__aicore__ inline void Cube(__gm__ int8_t* x, __gm__ int8_t* w,
                            __gm__ int32_t* scratch, uint32_t m) {
    constexpr bool Pair = Mode != 0;
    constexpr uint32_t Panels = K / BK;
    static_assert(K % BK == 0 && N % (2 * BN) == 0 && N / (2 * BN) <= 20);
    static_assert(BM*K + Stages*BK*BN <= 512*1024 && 2*BK*BN <= 64*1024);
    static_assert(2 * Tile * sizeof(int32_t) <= 128*1024);
    AscendC::GlobalTensor<int8_t> weight;
    weight.SetGlobalBuffer(w);
    weight.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    w = weight.GetPhyAddr(0);
    asc_set_l0c_copy_params(1, 0, 0);
    const uint32_t am = m <= 16 ? 16 : 32;
    const uint32_t skew = block_idx * (Panels == 6 ? 1 : 3) % Panels;
    for (uint32_t i = 0; i < Stages; ++i)
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (uint32_t i = 0; i < (Pair ? 4U : 2U); ++i)
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));

    auto a1 = reinterpret_cast<__cbuf__ int8_t*>(0);
    for (uint32_t t = 0; t < 2 * Panels; ++t) {
        const uint32_t side = Pair ? (t & 1) : (t >= Panels);
        const uint32_t p = Pair ? (t / 2) : (t - side * Panels);
        const uint32_t off = (p + skew < Panels ? p + skew : p + skew - Panels) * BK;
        const uint32_t slot = t % Stages;
        const auto e1 = static_cast<event_t>(slot);
        auto b1 = reinterpret_cast<__cbuf__ int8_t*>(BM*K + slot*BN*BK);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, e1);
        asc_copy_gm2l1(b1, w + (block_idx * 2 + side) * BN*K + off * BN, BN*BK);
        if constexpr (Mode == 2) {
            if (side == 0)
                asc_copy_gm2l1_nd2nz(a1 + off*am, x + off, 1, m, BK, 0, K, am, 1, 1);
        } else if (t == 0) {
            asc_copy_gm2l1_nd2nz(a1, x, 1, m, K, 0, K, am, 1, 1);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, e1);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, e1);

        const uint32_t as = Pair ? (p & 1) : (t & 1);
        const auto ea = static_cast<event_t>(2 + as);
        const auto eb = static_cast<event_t>(t & 1);
        auto a0 = reinterpret_cast<__ca__ int8_t*>(as*BM*BK);
        auto b0 = reinterpret_cast<__cb__ int8_t*>((t & 1)*BN*BK);
        asc_sync_wait(PIPE_M, PIPE_MTE1, eb);
        if (!Pair || side == 0) {
            if constexpr (Pair) asc_sync_wait(PIPE_M, PIPE_MTE1, ea);
            for (uint32_t r = 0; r < am / 16; ++r)
                asc_copy_l12l0a(a0 + r*(BK/32)*512, a1 + off*am, r, BK/32, am/16, 0);
        }
        asc_copy_l12l0b(b0, b1, 0, (BK/32)*(BN/16), 1, 0);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, e1);
        asc_sync_notify(PIPE_MTE1, PIPE_M, eb);
        asc_sync_wait(PIPE_MTE1, PIPE_M, eb);
        auto acc = reinterpret_cast<__cc__ int32_t*>(side * Tile * sizeof(int32_t));
        if (p && am == 16) asc_sync_pipe(PIPE_M);
        asc_mmad(acc, a0, b0, am, BK, BN, asc_unit_flag_mode::DISABLE, false, false, p == 0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, eb);
        if constexpr (Pair) {
            if (side == 1) asc_sync_notify(PIPE_M, PIPE_MTE1, ea);
        }
        if (p + 1 == Panels) {
            const auto ef = static_cast<event_t>(side);
            asc_sync_notify(PIPE_M, PIPE_FIX, ef);
            asc_sync_wait(PIPE_M, PIPE_FIX, ef);
            asc_copy_l0c2gm(scratch + side*Tile, acc, BN, m, BN, am, 0,
                           asc_quant_mode::NoQuant, 0, false, true);
            asc_sync_block_arrive(PIPE_FIX, side);
        }
    }
    for (uint32_t i = 0; i < Stages; ++i)
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (uint32_t i = 0; i < (Pair ? 4U : 2U); ++i)
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
}

// One channel/token prefetch per sub-block and disjoint UB buffers for the
// two scratch panels. No read-modify-write or inter-core accumulation.
template<uint32_t N>
__aicore__ inline void Vector(__gm__ bfloat16_t* scale, __gm__ float* token,
                              __gm__ bfloat16_t* out, __gm__ int32_t* scratch, uint32_t m) {
    constexpr uint32_t Rows = BM / 2, Cells = Rows * BN;
    const uint32_t halfRows = (m + 1) / 2;
    const uint32_t i = asc_get_sub_block_id() * halfRows;
    const uint32_t nr = i < m ? min(halfRows, m - i) : 0;
    const uint32_t j = block_idx * 2 * BN;
    if (!nr) {
        asc_sync_block_wait(PIPE_MTE2, 0);
        asc_sync_block_wait(PIPE_MTE2, 1);
        return;
    }
    auto row = reinterpret_cast<__ubuf__ float*>(0);
    auto broadcast = row + Rows;
    auto channel = broadcast + Rows*8;
    auto raw = reinterpret_cast<__ubuf__ bfloat16_t*>(channel + 2*BN);
    auto data = reinterpret_cast<__ubuf__ int32_t*>(raw + 2*BN);
    static_assert(Rows*9*4 + BN*12 + 2*Cells*10 <= 192*1024);
    asc_copy_gm2ub_align(raw, scale + j, 2 * BN * sizeof(bfloat16_t));
    asc_copy_gm2ub_align(row, token + i, nr * sizeof(float));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_bfloat162float(channel, raw, 2 * BN);
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t*>(broadcast),
             reinterpret_cast<__ubuf__ uint32_t*>(row), 1, 8, (nr + 7) / 8);
    for (uint32_t s = 0; s < 2; ++s) {
        const auto e = static_cast<event_t>(s);
        auto in = data + s * (Cells * 10 / 4);
        auto val = reinterpret_cast<__ubuf__ float*>(in + Cells);
        auto bf = reinterpret_cast<__ubuf__ bfloat16_t*>(val + Cells);
        asc_sync_block_wait(PIPE_MTE2, s);
        asc_copy_gm2ub_align(in, scratch + s*Tile + i*BN, nr*BN*sizeof(int32_t));
        asc_sync_notify(PIPE_MTE2, PIPE_V, e);
        asc_sync_wait(PIPE_MTE2, PIPE_V, e);
        asc_int322float_rn(val, in, nr*BN);
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);
        asc_sync_pipe(PIPE_V);
        for (uint32_t x = 0; x < BN; x += 64)
            asc_mul(val + x, val + x, channel + s*BN + x, nr, 1, 1, 1, BN/8, BN/8, 0);
        asc_sync_pipe(PIPE_V);
        for (uint32_t x = 0; x < BN; x += 64)
            asc_mul(val + x, val + x, broadcast, nr, 1, 1, 0, BN/8, BN/8, 1);
        asc_sync_pipe(PIPE_V);
        asc_float2bfloat16_rn(bf, val, nr*BN);
        asc_sync_notify(PIPE_V, PIPE_MTE3, e);
        asc_sync_wait(PIPE_V, PIPE_MTE3, e);
        asc_copy_ub2gm_align(out + i*N + j + s*BN, bf, nr, BN*2, 0, 0, 0, (N-BN)*2);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, e);
    }
    for (uint32_t s = 0; s < 2; ++s)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
}

template<uint32_t N, uint32_t K>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR token,
                           GM_ADDR y, GM_ADDR ws, uint32_t m, uint32_t mode) {
    asc_init();
    auto scratch = reinterpret_cast<__gm__ int32_t*>(ws) + block_idx * 2 * Tile;
    if ASC_IS_AIC {
        auto a = reinterpret_cast<__gm__ int8_t*>(x);
        auto b = reinterpret_cast<__gm__ int8_t*>(w);
        if (mode == 0) Cube<N,K,0>(a, b, scratch, m);
        else if (mode == 1) Cube<N,K,1>(a, b, scratch, m);
        else Cube<N,K,2>(a, b, scratch, m);
    }
    if ASC_IS_AIV {
        Vector<N>(reinterpret_cast<__gm__ bfloat16_t*>(scale),
                  reinterpret_cast<__gm__ float*>(token),
                  reinterpret_cast<__gm__ bfloat16_t*>(y), scratch, m);
    }
}
} // namespace mm22

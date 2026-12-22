// SPDX-License-Identifier: Apache-2.0
// Included in qwen_p2p20 after the original BlockGammaAddRmsNorm definition.
// mode bits [1:0] scalar scale, [4:2] rescaling, [5] half intermediate,
// [7:6] behavior at zero. Both device tests call the very same function.
__aicore__ inline void QuantizeRounded(
    AscendC::LocalTensor<bfloat16_t>& bf,
    AscendC::LocalTensor<float>& val,
    AscendC::LocalTensor<float>& tmp,
    AscendC::LocalTensor<float>& work,
    AscendC::LocalTensor<bfloat16_t>& packed,
    uint32_t mode)
{
    constexpr uint32_t kH = 5120U;
    constexpr uint8_t reps = kH / 64U;
    const AscendC::BinaryRepeatParams scalarRight(1, 1, 1, 8, 8, 0);
    const AscendC::BrcbRepeatParams broadcast(1, 8);
    auto peak = work[768];
    auto divBy = work[776];
    auto scale = work[928];
    auto maxSafe = work[936];
    auto stepSafe = work[944];
    const uint32_t scaleMethod = mode & 3U;
    const uint32_t normalize = (mode >> 2U) & 7U;
    const uint32_t zero = mode >> 6U;
    // Re-read the rounded value for both the absolute maximum and the codes.
    AscendC::Cast(val, bf, AscendC::RoundMode::CAST_NONE, kH);
    AscendC::PipeBarrier<PIPE_V>();
    AbsMax(val, tmp, work);
    if (scaleMethod == 0U) {
        AscendC::Div(scale, peak, work[784], 8);
    } else if (scaleMethod == 1U) {
        AscendC::Muls(scale, peak, 1.0f / 127.0f, 8);
    } else {
        AscendC::Div(divBy, work[784], peak, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(scale, work[792], divBy, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    if (zero == 1U) {
        // A selectable policy for runtimes returning scale=1 on zero rows.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(3);
        if (peak.GetValue(0) == 0.0f) {
            AscendC::Duplicate(scale, 1.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    // Preserve the returned scale including zero. Only the code denominator
    // may be guarded. Raw mode leaves zero behavior to the vector instructions.
    const float floorValue = zero == 2U ? 0.0f : 1.17549435e-38f;
    AscendC::Maxs(maxSafe, peak, normalize == 2U ? 127.0f * floorValue : floorValue, 8);
    AscendC::Maxs(stepSafe, scale, floorValue, 8);
    AscendC::PipeBarrier<PIPE_V>();
    if (normalize == 1U) {
        AscendC::Div(divBy, work[792], stepSafe, 8);
    } else if (normalize == 2U) {
        AscendC::Div(divBy, work[784], maxSafe, 8);
    } else if (normalize == 5U) {
        AscendC::Div(divBy, work[792], maxSafe, 8);
    } else if (normalize == 0U) {
        AscendC::Adds(divBy, stepSafe, 0.0f, 8);
    } else {
        AscendC::Adds(divBy, maxSafe, 0.0f, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(work[800], divBy, 1, broadcast);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(work[864], work[800], 1, broadcast);
    AscendC::PipeBarrier<PIPE_V>();
    if (normalize == 4U) {
        AscendC::Muls(val, val, 127.0f, kH);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (normalize == 0U || normalize == 3U || normalize == 4U) {
        AscendC::Div(val, val, work[864], 64, reps, scalarRight);
    } else {
        AscendC::Mul(val, val, work[864], 64, reps, scalarRight);
    }
    AscendC::PipeBarrier<PIPE_V>();
    if (normalize == 3U || normalize == 5U) {
        AscendC::Muls(val, val, 127.0f, kH);
        AscendC::PipeBarrier<PIPE_V>();
    }
    // Values on opposite sides of an INT8 midpoint may collapse into the
    // same FP16 representation. Keep the FP32 rounding path independent.
    auto halfRow = bf.ReinterpretCast<half>();
    auto bytes = packed.ReinterpretCast<int8_t>();
    auto payload = packed.ReinterpretCast<float>();
    if (!(mode & 32U)) {
        auto rounded = tmp.ReinterpretCast<int32_t>();
        AscendC::Cast(rounded, val, AscendC::RoundMode::CAST_RINT, kH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(val, rounded, AscendC::RoundMode::CAST_NONE, kH);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Cast(halfRow, val, AscendC::RoundMode::CAST_NONE, kH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(bytes, halfRow, AscendC::RoundMode::CAST_RINT, kH);
    AscendC::Adds(payload[kH / 4U], scale, 0.0f, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

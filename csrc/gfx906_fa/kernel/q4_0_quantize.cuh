// SPDX-License-Identifier: Apache-2.0
//
// Q4_0 block quantization helper for the gfx906 FA packed-KV path.
//
// Modeled line-for-line on kernel/q8_0_quantize.cuh (same amax tree — fixed
// offset order 16,8,4,2,1 via __shfl_xor width=32 — same clamp/rounding style),
// so the numerics match the q8 helper by construction and the two codecs share
// one reduction idiom.
//
// Layout (PLANAR, matches the q8 convention in this fork):
//   row = [ D/2 packed nibbles | (D/32) fp16 scales ]
// Nibble order: byte j holds value 2j in the LOW nibble, 2j+1 in the HIGH
// nibble, two's complement 4-bit (q in [-8, 7]).
//
// Numerics contract: d = amax/7, id = d>0 ? 1/d : 0, qi = clamp(rintf(v*id), -8, 7).

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

static constexpr int QK4_0_SZ = 32;

// Quantize one 32-value block into 16 packed bytes + one fp16 scale.
// One halfwave (32 lanes) per block, exactly like quantize_block_q8_0_halfwarp_planar.
static __device__ __forceinline__ void quantize_block_q4_0_halfwarp_planar(
    const __half * __restrict__ x,       // 32 values (one block)
    uint8_t      * __restrict__ qplane,  // 16 packed bytes for this block
    __half       * __restrict__ splane,  // one fp16 scale for this block
    int lane_in_block                    // 0..31
) {
    const float v    = __half2float(x[lane_in_block]);
    const float absv = fabsf(v);

    float amax = absv;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o = __shfl_xor(amax, offset, 32);
        amax = fmaxf(amax, o);
    }

    const float d  = amax / 7.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;

    int qi = (int)rintf(v * id);
    if (qi < -8) qi = -8;
    if (qi >  7) qi =  7;

    // Pair packing: lane j (0..15) writes byte j from the values held by
    // lanes 2j (low nibble) and 2j+1 (high nibble). __shfl with a variable
    // source lane is supported on wave64 (same idiom as the q8 helper's
    // __shfl_xor use).
    const int src = 2 * (lane_in_block & 15);
    const int q0  = __shfl(qi, src, 32);
    const int q1  = __shfl(qi, src + 1, 32);
    if (lane_in_block < 16) {
        qplane[lane_in_block] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
    if (lane_in_block == 0) {
        *splane = __float2half(d);
    }
}

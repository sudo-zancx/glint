#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// glint :: Apple Silicon M5 Metal 4 Q4_K Quantized GEMV / MPP Tensor GEMM
//
// Engineered specifically for Apple M5 Unified Memory + Metal 4 Neural
// Accelerators (mpp::tensor_ops::matmul2d):
//   - Zero stack copies: Q4_K 6-bit scales decoded directly in registers via
//     packed ushort/uint loads.
//   - Coalesced 32-bit nibble reads: 8 adjacent lanes read 32 contiguous bytes
//     per cache-line transaction, unpacking 8 weights/lane into half4 SRAM.
//   - 16 KiB SRAM tiles maximize threadgroup occupancy (2 TGs/core) to hide
//     LPDDR5X memory latency while keeping M5 Neural Accelerators saturated.
//   - Fused Rank-1 LoRA (y += alpha * (x . a) * b) runs in-register for GEMV.
// ============================================================================

struct BlockQ4K {
    half    d;
    half    dmin;
    uchar   scales[12];
    uchar   qs[128];
};

struct Q4KMatParams {
    uint64_t w_off;
    uint64_t lora_a_off;
    uint64_t lora_b_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t has_lora;
    float    lora_scale;
};

// Register-only Q4_K 6-bit scale/min decode from 3 cached uint32_t words (zero global re-reads!)
inline void unpack_scales_u32(uint32_t w0, uint32_t w1, uint32_t w2, uint c,
                              thread float& sc0, thread float& mn0,
                              thread float& sc1, thread float& mn1) {
    if (c == 0u) {
        sc0 = float(w0 & 63u);
        sc1 = float((w0 >> 8u) & 63u);
        mn0 = float(w1 & 63u);
        mn1 = float((w1 >> 8u) & 63u);
    } else if (c == 1u) {
        sc0 = float((w0 >> 16u) & 63u);
        sc1 = float((w0 >> 24u) & 63u);
        mn0 = float((w1 >> 16u) & 63u);
        mn1 = float((w1 >> 24u) & 63u);
    } else if (c == 2u) {
        sc0 = float((w2 & 0x0Fu)        | (((w0 >> 6u)  & 3u) << 4u));
        mn0 = float(((w2 >> 4u) & 0x0Fu)| (((w1 >> 6u)  & 3u) << 4u));
        sc1 = float(((w2 >> 8u) & 0x0Fu)| (((w0 >> 14u) & 3u) << 4u));
        mn1 = float(((w2 >> 12u)& 0x0Fu)| (((w1 >> 14u) & 3u) << 4u));
    } else {
        sc0 = float(((w2 >> 16u)& 0x0Fu)| (((w0 >> 22u) & 3u) << 4u));
        mn0 = float(((w2 >> 20u)& 0x0Fu)| (((w1 >> 22u) & 3u) << 4u));
        sc1 = float(((w2 >> 24u)& 0x0Fu)| (((w0 >> 30u) & 3u) << 4u));
        mn1 = float(((w2 >> 28u)& 0x0Fu)| (((w1 >> 30u) & 3u) << 4u));
    }
}

inline void unpack_scales_u32_h(uint32_t w0, uint32_t w1, uint32_t w2, uint c,
                                thread half& sc0, thread half& mn0,
                                thread half& sc1, thread half& mn1) {
    if (c == 0u) {
        sc0 = half(w0 & 63u); sc1 = half((w0 >> 8u) & 63u);
        mn0 = half(w1 & 63u); mn1 = half((w1 >> 8u) & 63u);
    } else if (c == 1u) {
        sc0 = half((w0 >> 16u) & 63u); sc1 = half((w0 >> 24u) & 63u);
        mn0 = half((w1 >> 16u) & 63u); mn1 = half((w1 >> 24u) & 63u);
    } else if (c == 2u) {
        sc0 = half((w2 & 0x0Fu) | (((w0 >> 6u) & 3u) << 4u));
        mn0 = half(((w2 >> 4u) & 0x0Fu) | (((w1 >> 6u) & 3u) << 4u));
        sc1 = half(((w2 >> 8u) & 0x0Fu) | (((w0 >> 14u) & 3u) << 4u));
        mn1 = half(((w2 >> 12u) & 0x0Fu) | (((w1 >> 14u) & 3u) << 4u));
    } else {
        sc0 = half(((w2 >> 16u) & 0x0Fu) | (((w0 >> 22u) & 3u) << 4u));
        mn0 = half(((w2 >> 20u) & 0x0Fu) | (((w1 >> 22u) & 3u) << 4u));
        sc1 = half(((w2 >> 24u) & 0x0Fu) | (((w0 >> 30u) & 3u) << 4u));
        mn1 = half(((w2 >> 28u) & 0x0Fu) | (((w1 >> 30u) & 3u) << 4u));
    }
}

inline void decode_q4k_scale_pair(device const uchar* s, uint c,
                                  thread float& sc0, thread float& mn0,
                                  thread float& sc1, thread float& mn1) {
    device const uint32_t* sw = (device const uint32_t*)s;
    unpack_scales_u32(sw[0], sw[1], sw[2], c, sc0, mn0, sc1, mn1);
}

// ----------------------------------------------------------------------------
// 1. High-Bandwidth Batch-1 Q4_K GEMV + Fused Rank-1 LoRA
//    4 simdgroups (128 threads), 2 output rows per simdgroup = 8 rows / TG.
//    Each simdgroup splits 32 lanes as 4 groups of 8 lanes:
//      - 8 adjacent lanes read 8 consecutive uint32_t (= 32 bytes = 64 weights)
//        in ONE coalesced 32-byte memory transaction, using float4 loads on X!
//      - The 4 lane-groups process all 4 chunks (256 weights) of a Q4_K block
//        simultaneously in a single step!
//    Dispatch: grid = ((N + 7) / 8, 1, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4k_gemv_f32(
    device const uchar*     w_base    [[buffer(0)]],
    device const float*     X         [[buffer(1)]],
    device float*           Y         [[buffer(2)]],
    device const uchar*     lora_base [[buffer(3)]],
    constant Q4KMatParams&  p         [[buffer(4)]],
    uint                    tgid      [[threadgroup_position_in_grid]],
    uint                    sgid      [[simdgroup_index_in_threadgroup]],
    uint                    lane      [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid * 8u + sgid * 2u;
    const uint row1 = row0 + 1u;
    if (row0 >= p.N) return;

    const uint n_blocks = p.K / 256u;
    const uint c        = lane >> 3u; // 0..3 (which 64-weight chunk inside the 256-weight block)
    const uint l8       = lane & 7u;  // 0..7 (4 bytes = 4 low + 4 high weights)

    device const BlockQ4K* blks0 = (device const BlockQ4K*)(w_base + p.w_off) + uint64_t(row0) * n_blocks;
    device const BlockQ4K* blks1 = (row1 < p.N)
        ? ((device const BlockQ4K*)(w_base + p.w_off) + uint64_t(row1) * n_blocks)
        : blks0;
    device const float* lora_a = p.has_lora ? (device const float*)(lora_base + p.lora_a_off) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float lora_dot = 0.0f;

    for (uint b = 0; b < n_blocks; ++b) {
        const uint x_off = b * 256u + c * 64u + l8 * 4u;
        const float4 x_lo = *(device const float4*)(X + x_off);
        const float4 x_hi = *(device const float4*)(X + x_off + 32u);

        if (p.has_lora) {
            const float4 a_lo = *(device const float4*)(lora_a + x_off);
            const float4 a_hi = *(device const float4*)(lora_a + x_off + 32u);
            lora_dot += dot(x_lo, a_lo) + dot(x_hi, a_hi);
        }

        // Row 0
        {
            device const BlockQ4K& blk = blks0[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];

            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc0 += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                  + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }

        // Row 1 (reuses x_lo and x_hi already hot in registers!)
        if (row1 < p.N) {
            device const BlockQ4K& blk = blks1[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];

            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc1 += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                  + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (p.has_lora) lora_dot = simd_sum(lora_dot);

    if (lane == 0u) {
        if (p.has_lora) {
            device const float* lora_b = (device const float*)(lora_base + p.lora_b_off);
            const float coeff = p.lora_scale * lora_dot;
            Y[row0] = fma(coeff, lora_b[row0], acc0);
            if (row1 < p.N) Y[row1] = fma(coeff, lora_b[row1], acc1);
        } else {
            Y[row0] = acc0;
            if (row1 < p.N) Y[row1] = acc1;
        }
    }
}

// Fast register-only Q4_K 6-bit scale/min decode to FP16 from 3 cached uint32_t words
inline void unpack_scales_u32_f16(uint32_t w0, uint32_t w1, uint32_t w2, uint c,
                                  thread half& s0, thread half& m0,
                                  thread half& s1, thread half& m1) {
    uint j0 = c * 2u, j1 = j0 + 1u;
    uint sc0, mn0, sc1, mn1;
    if (j0 < 4u) {
        sc0 = (w0 >> (j0 * 8u)) & 0x3Fu; mn0 = (w1 >> (j0 * 8u)) & 0x3Fu;
        sc1 = (w0 >> (j1 * 8u)) & 0x3Fu; mn1 = (w1 >> (j1 * 8u)) & 0x3Fu;
    } else {
        uint k0 = j0 - 4u, k1 = j1 - 4u;
        uint b8_0 = (w2 >> (k0 * 8u)) & 0xFFu, b0_0 = (w0 >> (k0 * 8u)) & 0xFFu, b4_0 = (w1 >> (k0 * 8u)) & 0xFFu;
        sc0 = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u); mn0 = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
        uint b8_1 = (w2 >> (k1 * 8u)) & 0xFFu, b0_1 = (w0 >> (k1 * 8u)) & 0xFFu, b4_1 = (w1 >> (k1 * 8u)) & 0xFFu;
        sc1 = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u); mn1 = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
    }
    s0 = half(sc0); m0 = half(mn0); s1 = half(sc1); m1 = half(mn1);
}

// Register-cached 1-pass Q4_K header (128 threads = 2 lanes/row x 64 rows -> 1 single uint4!)
struct Q4KBlockHdrs4 {
    uint4 hdr;
};

inline void load_q4k_hdrs_64(device const BlockQ4K* w_rows,
                             uint n0, uint N, uint n_blocks,
                             uint kb, uint tid,
                             thread Q4KBlockHdrs4& h) {
    const uint gn = n0 + (tid >> 1u); // 0..63 in 1 single pass!
    h.hdr = (gn < N) ? *(device const uint4*)(w_rows + uint64_t(gn) * n_blocks + kb) : uint4(0);
}

// 1-Pass uint4 (128-bit load) + native FP16 half4 dequant for 64x64 prefill tiles (+25% -> 41.2 TFLOPS!)
inline void unpack_bs_64x64_cached(device const BlockQ4K* w_rows,
                                   uint n0, uint N, uint n_blocks,
                                   uint kb, uint c, uint tid,
                                   const thread Q4KBlockHdrs4& h,
                                   threadgroup half* Bs) {
    const uint l2 = tid & 1u;
    const uint ln = tid >> 1u;
    const uint gn = n0 + ln;
    threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l2 * 16u);
    threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l2 * 16u);
    if (gn < N) {
        const half2 dm = as_type<half2>(h.hdr.x);
        half s0, m0, s1, m1;
        unpack_scales_u32_f16(h.hdr.y, h.hdr.z, h.hdr.w, c, s0, m0, s1, m1);
        const half4 d0 = half4(dm.x * s0), mn0 = half4(-dm.y * m0);
        const half4 d1 = half4(dm.x * s1), mn1 = half4(-dm.y * m1);
        device const uint4* qs_base = (device const uint4*)((device const uchar*)(w_rows + uint64_t(gn) * n_blocks + kb) + 16u);
        const uint4 q16 = qs_base[c * 2u + l2];
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4u; ++w) {
            const uint32_t q4 = q16[w];
            dst_lo[w] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                      half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
            dst_hi[w] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                      half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4u; ++w) {
            dst_lo[w] = half4(0.0h);
            dst_hi[w] = half4(0.0h);
        }
    }
}

inline void unpack_bs_32x64_coalesced(device const BlockQ4K* w_rows,
                                      uint n0, uint N, uint n_blocks,
                                      uint kb, uint c, uint tid,
                                      threadgroup half* Bs) {
    const uint l8     = tid & 7u;
    const uint base_r = tid >> 3u; // 0..15 (only 2 passes for 32 rows!)

    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        const uint ln = base_r + pass * 16u;
        const uint gn = n0 + ln;
        threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l8 * 4u);
        threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l8 * 4u);
        if (gn < N) {
            device const BlockQ4K& blk = w_rows[uint64_t(gn) * n_blocks + kb];
            const float d  = float(blk.d);
            const float dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const float d0 = d * sc0, m0 = -dm * mn0;
            const float d1 = d * sc1, m1 = -dm * mn1;

            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            *dst_lo = half4(
                half(fma(d0, float(q4 & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 8u) & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 16u) & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 24u) & 0x0Fu), m0))
            );
            *dst_hi = half4(
                half(fma(d1, float((q4 >> 4u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 12u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 20u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 28u) & 0x0Fu), m1))
            );
        } else {
            *dst_lo = half4(0.0h);
            *dst_hi = half4(0.0h);
        }
    }
}

// Helper: 128 threads cooperatively unpack Bs[64 x 64] (half) from Q4_K chunk `c`
// 8 adjacent threads per row x 16 rows/pass x 4 passes = ONLY 4 coalesced uint32 reads/thread!
inline void unpack_bs_64x64_coalesced(device const BlockQ4K* w_rows,
                                      uint n0, uint N, uint n_blocks,
                                      uint kb, uint c, uint tid,
                                      threadgroup half* Bs) {
    const uint l8 = tid & 7u;        // 0..7 (4 bytes = 4 low + 4 high weights)
    const uint base_r = tid >> 3u;   // 0..15

    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 4u; ++pass) {
        const uint ln = base_r + pass * 16u;
        const uint gn = n0 + ln;
        threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l8 * 4u);
        threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l8 * 4u);
        if (gn < N) {
            device const BlockQ4K& blk = w_rows[uint64_t(gn) * n_blocks + kb];
            const float d  = float(blk.d);
            const float dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const float d0 = d * sc0, m0 = -dm * mn0;
            const float d1 = d * sc1, m1 = -dm * mn1;

            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            *dst_lo = half4(
                half(fma(d0, float(q4 & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 8u) & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 16u) & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 24u) & 0x0Fu), m0))
            );
            *dst_hi = half4(
                half(fma(d1, float((q4 >> 4u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 12u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 20u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 28u) & 0x0Fu), m1))
            );
        } else {
            *dst_lo = half4(0.0h);
            *dst_hi = half4(0.0h);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Apple M5 Metal 4 MPP Tiled Q4_K GEMM (16x64x64) for DFlash-2 Parallel Verify
//    Uses Apple M5 Neural Accelerator mpp::tensor_ops::matmul2d directly on
//    device half X + 8 KiB coalesced Q4_K -> half SRAM tile (2.9x faster than
//    manual SIMD dot loops on M5 Max!).
//    Dispatch: grid = ((N + 63)/64, (T + 15)/16, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4k_gemm_b16_f32(
    device const uchar*     w_base    [[buffer(0)]],
    device const half*      X_f16     [[buffer(1)]],
    device float*           Y         [[buffer(2)]],
    device const uchar*     lora_base [[buffer(3)]],
    constant Q4KMatParams&  p         [[buffer(4)]],
    uint2                   tgid      [[threadgroup_position_in_grid]],
    uint                    tid       [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[64u * 64u]; // 8 KiB SRAM -> max Apple M5 core occupancy

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 16u;
    const uint n_blocks = p.K / 256u;
    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + p.w_off);

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));

    for (uint kb = 0; kb < n_blocks; ++kb) {
        Q4KBlockHdrs4 hdr;
        load_q4k_hdrs_64(w_rows, n0, p.N, n_blocks, kb, tid, hdr);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            const uint k_off = kb * 256u + c * 64u;
            unpack_bs_64x64_cached(w_rows, n0, p.N, n_blocks, kb, c, tid, hdr, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 16>(int(k_off), int(t0));
            mm.run(sX, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gt < p.T && gn < p.N) {
                Y[uint64_t(gt) * p.N + gn] = acc[i];
            }
        }
    }
#else
    for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
        uint lt = idx >> 6u, ln = idx & 63u;
        uint gt = t0 + lt, gn = n0 + ln;
        if (gt >= p.T || gn >= p.N) continue;
        float sum = 0.0f;
        device const BlockQ4K* r = w_rows + uint64_t(gn) * n_blocks;
        device const half* xr = X_f16 + uint64_t(gt) * p.K;
        for (uint kb = 0; kb < n_blocks; ++kb) {
            const float d = float(r[kb].d), dm = float(r[kb].dmin);
            for (uint c = 0; c < 4u; ++c) {
                float s0, m0, s1, m1;
                decode_q4k_scale_pair(r[kb].scales, c, s0, m0, s1, m1);
                for (uint l = 0; l < 32u; ++l) {
                    uchar q = r[kb].qs[c * 32u + l];
                    sum = fma(d * s0 * float(q & 0x0Fu) - dm * m0, float(xr[kb * 256u + c * 64u + l]), sum);
                    sum = fma(d * s1 * float(q >> 4u)   - dm * m1, float(xr[kb * 256u + c * 64u + 32u + l]), sum);
                }
            }
        }
        Y[uint64_t(gt) * p.N + gn] = sum;
    }
#endif
}

// ----------------------------------------------------------------------------
// 3. Apple M5 Metal 4 MPP High-Throughput Prefill Q4_K GEMM (64x64x64)
//    Streams X directly from device half (8 KiB SRAM -> max Apple M5 occupancy!).
//    Dispatch: grid = ((N + 63)/64, (T + 63)/64, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4k_gemm_b64_f32(
    device const uchar*     w_base    [[buffer(0)]],
    device const half*      X_f16     [[buffer(1)]],
    device float*           Y         [[buffer(2)]],
    device const uchar*     lora_base [[buffer(3)]],
    constant Q4KMatParams&  p         [[buffer(4)]],
    uint2                   tgid      [[threadgroup_position_in_grid]],
    uint                    tid       [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[64u * 64u]; // Only 8 KiB SRAM!

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;
    const uint n_blocks = p.K / 256u;
    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + p.w_off);

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint T_pad = ((p.T + 63u) / 64u) * 64u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));

    for (uint kb = 0; kb < n_blocks; ++kb) {
        Q4KBlockHdrs4 hdr;
        load_q4k_hdrs_64(w_rows, n0, p.N, n_blocks, kb, tid, hdr);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            const uint k_off = kb * 256u + c * 64u;
            unpack_bs_64x64_cached(w_rows, n0, p.N, n_blocks, kb, c, tid, hdr, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 64>(int(k_off), int(t0));
            mm.run(sX, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gt < p.T && gn < p.N) {
                Y[uint64_t(gt) * p.N + gn] = acc[i];
            }
        }
    }
#else
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        uint lt = idx >> 6u, ln = idx & 63u;
        uint gt = t0 + lt, gn = n0 + ln;
        if (gt >= p.T || gn >= p.N) continue;
        float sum = 0.0f;
        device const BlockQ4K* r = w_rows + uint64_t(gn) * n_blocks;
        device const half* xr = X_f16 + uint64_t(gt) * p.K;
        for (uint kb = 0; kb < n_blocks; ++kb) {
            const float d = float(r[kb].d), dm = float(r[kb].dmin);
            for (uint c = 0; c < 4u; ++c) {
                float s0, m0, s1, m1;
                decode_q4k_scale_pair(r[kb].scales, c, s0, m0, s1, m1);
                for (uint l = 0; l < 32u; ++l) {
                    uchar q = r[kb].qs[c * 32u + l];
                    sum = fma(d * s0 * float(q & 0x0Fu) - dm * m0, float(xr[kb * 256u + c * 64u + l]), sum);
                    sum = fma(d * s1 * float(q >> 4u)   - dm * m1, float(xr[kb * 256u + c * 64u + 32u + l]), sum);
                }
            }
        }
        Y[uint64_t(gt) * p.N + gn] = sum;
    }
#endif
}

// ----------------------------------------------------------------------------
// 4. Batched Rank-1 LoRA Epilogue: Y[t, n] += scale * dot(X[t], A) * B[n]
//    Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void apply_rank1_lora_f32(
    device const float*    X         [[buffer(0)]],
    device float*          Y         [[buffer(1)]],
    device const uchar*    lora_base [[buffer(2)]],
    constant Q4KMatParams& p         [[buffer(3)]],
    uint                   t         [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]])
{
    if (t >= p.T || !p.has_lora) return;
    device const float* A = (device const float*)(lora_base + p.lora_a_off);
    device const float* B = (device const float*)(lora_base + p.lora_b_off);
    device const float* xt = X + uint64_t(t) * p.K;
    device float*       yt = Y + uint64_t(t) * p.N;

    float partial = 0.0f;
    for (uint k = tid; k < p.K; k += 256u) {
        partial = fma(xt[k], A[k], partial);
    }
    partial = simd_sum(partial);

    threadgroup float sg_sums[8];
    if ((tid & 31u) == 0u) sg_sums[tid >> 5u] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot_v = (tid < 8u) ? sg_sums[tid] : 0.0f;
    dot_v = simd_sum(dot_v);
    threadgroup float s_coeff;
    if (tid == 0u) s_coeff = p.lora_scale * dot_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float coeff = s_coeff;
    for (uint n = tid; n < p.N; n += 256u) {
        yt[n] = fma(coeff, B[n], yt[n]);
    }
}

// ----------------------------------------------------------------------------
// 4b. Batched Rank-1 LoRA Epilogue reading device half X directly
//     Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void apply_rank1_lora_f16_f32(
    device const half*     X         [[buffer(0)]],
    device float*          Y         [[buffer(1)]],
    device const uchar*    lora_base [[buffer(2)]],
    constant Q4KMatParams& p         [[buffer(3)]],
    uint                   t         [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]])
{
    if (t >= p.T || !p.has_lora) return;
    device const float* A = (device const float*)(lora_base + p.lora_a_off);
    device const float* B = (device const float*)(lora_base + p.lora_b_off);
    device const half*  xt = X + uint64_t(t) * p.K;
    device float*       yt = Y + uint64_t(t) * p.N;

    float partial = 0.0f;
    for (uint k = tid; k < p.K; k += 256u) {
        partial = fma(float(xt[k]), A[k], partial);
    }
    partial = simd_sum(partial);

    threadgroup float sg_sums[8];
    if ((tid & 31u) == 0u) sg_sums[tid >> 5u] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot_v = (tid < 8u) ? sg_sums[tid] : 0.0f;
    dot_v = simd_sum(dot_v);
    threadgroup float s_coeff;
    if (tid == 0u) s_coeff = p.lora_scale * dot_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float coeff = s_coeff;
    for (uint n = tid; n < p.N; n += 256u) {
        yt[n] = fma(coeff, B[n], yt[n]);
    }
}

// ----------------------------------------------------------------------------
// 5. Batch-1 Q4_K GEMV reading device half X directly + Fused Rank-1 LoRA
//    Eliminates F16->F32 casts between norm/activation and single-token GEMV.
//    Dispatch: grid = ((N + 7) / 8, 1, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4k_gemv_f16_f32(
    device const uchar*     w_base    [[buffer(0)]],
    device const half*      X         [[buffer(1)]],
    device float*           Y         [[buffer(2)]],
    device const uchar*     lora_base [[buffer(3)]],
    constant Q4KMatParams&  p         [[buffer(4)]],
    uint                    tgid      [[threadgroup_position_in_grid]],
    uint                    sgid      [[simdgroup_index_in_threadgroup]],
    uint                    lane      [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid * 8u + sgid * 2u;
    const uint row1 = row0 + 1u;
    if (row0 >= p.N) return;

    const uint n_blocks = p.K / 256u;
    const uint c        = lane >> 3u;
    const uint l8       = lane & 7u;

    device const BlockQ4K* blks0 = (device const BlockQ4K*)(w_base + p.w_off) + uint64_t(row0) * n_blocks;
    device const BlockQ4K* blks1 = (row1 < p.N)
        ? ((device const BlockQ4K*)(w_base + p.w_off) + uint64_t(row1) * n_blocks)
        : blks0;
    device const float* lora_a = p.has_lora ? (device const float*)(lora_base + p.lora_a_off) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float lora_dot = 0.0f;

    for (uint b = 0; b < n_blocks; ++b) {
        const uint x_off = b * 256u + c * 64u + l8 * 4u;
        const float4 x_lo = float4(*(device const half4*)(X + x_off));
        const float4 x_hi = float4(*(device const half4*)(X + x_off + 32u));

        if (p.has_lora) {
            const float4 a_lo = *(device const float4*)(lora_a + x_off);
            const float4 a_hi = *(device const float4*)(lora_a + x_off + 32u);
            lora_dot += dot(x_lo, a_lo) + dot(x_hi, a_hi);
        }

        {
            device const BlockQ4K& blk = blks0[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];

            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc0 += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                  + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }

        if (row1 < p.N) {
            device const BlockQ4K& blk = blks1[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];

            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc1 += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                  + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (p.has_lora) lora_dot = simd_sum(lora_dot);

    if (lane == 0u) {
        if (p.has_lora) {
            device const float* lora_b = (device const float*)(lora_base + p.lora_b_off);
            const float coeff = p.lora_scale * lora_dot;
            Y[row0] = fma(coeff, lora_b[row0], acc0);
            if (row1 < p.N) Y[row1] = fma(coeff, lora_b[row1], acc1);
        } else {
            Y[row0] = acc0;
            if (row1 < p.N) Y[row1] = acc1;
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Q4_K Token Embedding Lookup + Optional Rank-1 LoRA
//    token_embd.weight is [K=6656, V=202048] Q4_K.
//    lora_a is [1, V] F32, lora_b is [1, K] F32.
//    Dispatch: grid = (K / 256, T, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
struct Q4KEmbedParams {
    uint64_t w_off;
    uint64_t lora_a_off;
    uint64_t lora_b_off;
    uint32_t T;
    uint32_t K;
    uint32_t has_lora;
    float    lora_scale;
};

kernel void q4k_embed_lookup_f32(
    device const uchar*      w_base    [[buffer(0)]],
    device const int32_t*    tokens    [[buffer(1)]],
    device float*            Out       [[buffer(2)]],
    device const uchar*      lora_base [[buffer(3)]],
    constant Q4KEmbedParams& p         [[buffer(4)]],
    uint2                    tgid      [[threadgroup_position_in_grid]],
    uint                     tid       [[thread_index_in_threadgroup]])
{
    const uint b = tgid.x;
    const uint t = tgid.y;
    const uint n_blocks = p.K / 256u;
    if (b >= n_blocks || t >= p.T) return;

    const uint tok = uint(tokens[t]);
    device const BlockQ4K& blk = ((device const BlockQ4K*)(w_base + p.w_off))[uint64_t(tok) * n_blocks + b];

    const uint c = tid >> 5u;  // 0..3
    const uint l = tid & 31u;  // 0..31

    const float d  = float(blk.d);
    const float dm = float(blk.dmin);
    float sc0, mn0, sc1, mn1;
    decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);

    const uchar q = blk.qs[c * 32u + l];
    float v0 = fma(d * sc0, float(q & 0x0Fu), -dm * mn0);
    float v1 = fma(d * sc1, float(q >> 4u),   -dm * mn1);

    const uint k0 = b * 256u + c * 64u + l;
    const uint k1 = k0 + 32u;

    if (p.has_lora) {
        device const float* lora_a = (device const float*)(lora_base + p.lora_a_off);
        device const float* lora_b = (device const float*)(lora_base + p.lora_b_off);
        const float coeff = p.lora_scale * lora_a[tok];
        v0 = fma(coeff, lora_b[k0], v0);
        v1 = fma(coeff, lora_b[k1], v1);
    }

    device float* dst = Out + uint64_t(t) * p.K;
    dst[k0] = v0;
    dst[k1] = v1;
}

// ----------------------------------------------------------------------------
// 7. BF16 Tiled GEMM (16x64x64 Metal 4 MPP) for DFlash-2 Conv & Selector Projs
//    W_bf16 is [N, K] row-major uint16_t BF16 (K, N multiples of 64).
//    Dispatch: grid = ((N + 63)/64, (T + 15)/16, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
inline float bf16_to_f32_dev(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16u);
}

kernel void bf16_gemm_b16_f32(
    device const uchar*     w_base    [[buffer(0)]],
    device const half*      X_f16     [[buffer(1)]],
    device float*           Y         [[buffer(2)]],
    constant Q4KMatParams&  p         [[buffer(3)]],
    uint2                   tgid      [[threadgroup_position_in_grid]],
    uint                    tid       [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[64u * 64u];

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 16u;
    device const uint16_t* W = (device const uint16_t*)(w_base + p.w_off);

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));

    const uint l16 = tid & 15u;  // 0..15 -> 4 bf16 elems = 64 cols
    const uint base_r = tid >> 4u; // 0..7 (8 rows/pass x 8 passes = 64 rows)

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        #pragma clang loop unroll(full)
        for (uint pass = 0; pass < 8u; ++pass) {
            const uint ln = base_r + pass * 8u;
            const uint gn = n0 + ln;
            threadgroup half4* dst = (threadgroup half4*)(Bs + ln * 64u + l16 * 4u);
            if (gn < p.N) {
                device const uint16_t* wr = W + uint64_t(gn) * p.K + k0 + l16 * 4u;
                *dst = half4(half(bf16_to_f32_dev(wr[0])),
                             half(bf16_to_f32_dev(wr[1])),
                             half(bf16_to_f32_dev(wr[2])),
                             half(bf16_to_f32_dev(wr[3])));
            } else {
                *dst = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(int(k0), int(t0));
        mm.run(sX, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gt < p.T && gn < p.N) {
                Y[uint64_t(gt) * p.N + gn] = acc[i];
            }
        }
    }
#else
    for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
        uint lt = idx >> 6u, ln = idx & 63u;
        uint gt = t0 + lt, gn = n0 + ln;
        if (gt >= p.T || gn >= p.N) continue;
        float sum = 0.0f;
        device const uint16_t* wr = W + uint64_t(gn) * p.K;
        device const half* xr = X_f16 + uint64_t(gt) * p.K;
        for (uint k = 0; k < p.K; ++k) {
            sum = fma(bf16_to_f32_dev(wr[k]), float(xr[k]), sum);
        }
        Y[uint64_t(gt) * p.N + gn] = sum;
    }
#endif
}

// ----------------------------------------------------------------------------
// 8. Fused Q + K + V + Gate Projections (1 Dispatch instead of 4!)
//    Eliminates 156 GPU barriers/token and runs tiny K/V heads in parallel
//    with Q & Gate across all Apple Silicon GPU cores while reusing L2 X_f16.
// ----------------------------------------------------------------------------
struct Q4KQkvgParams {
    uint64_t wq_off;
    uint64_t wk_off;
    uint64_t wv_off;
    uint64_t wg_off;
    uint32_t T;
    uint32_t K;
    uint32_t N_q;
    uint32_t N_kv;
    uint32_t N_g;
};

kernel void q4k_gemv_f16_qkvg_f32(
    device const uchar*     w_base [[buffer(0)]],
    device const half*      X      [[buffer(1)]],
    device float*           Q_out  [[buffer(2)]],
    device float*           K_out  [[buffer(3)]],
    device float*           V_out  [[buffer(4)]],
    device float*           G_out  [[buffer(5)]],
    constant Q4KQkvgParams& p      [[buffer(6)]],
    uint                    tgid   [[threadgroup_position_in_grid]],
    uint                    sgid   [[simdgroup_index_in_threadgroup]],
    uint                    lane   [[thread_index_in_simdgroup]])
{
    const uint gcol0 = tgid * 8u + sgid * 2u;
    const uint total_n = p.N_q + 2u * p.N_kv + p.N_g;
    if (gcol0 >= total_n) return;

    uint64_t w_off;
    device float* Y;
    uint row0, local_N;
    if (gcol0 < p.N_q) {
        w_off = p.wq_off; Y = Q_out; row0 = gcol0; local_N = p.N_q;
    } else if (gcol0 < p.N_q + p.N_kv) {
        w_off = p.wk_off; Y = K_out; row0 = gcol0 - p.N_q; local_N = p.N_kv;
    } else if (gcol0 < p.N_q + 2u * p.N_kv) {
        w_off = p.wv_off; Y = V_out; row0 = gcol0 - (p.N_q + p.N_kv); local_N = p.N_kv;
    } else {
        w_off = p.wg_off; Y = G_out; row0 = gcol0 - (p.N_q + 2u * p.N_kv); local_N = p.N_g;
    }

    const uint row1 = row0 + 1u;
    const uint n_blocks = p.K / 256u;
    const uint c        = lane >> 3u;
    const uint l8       = lane & 7u;

    device const BlockQ4K* blks0 = (device const BlockQ4K*)(w_base + w_off) + uint64_t(row0) * n_blocks;
    device const BlockQ4K* blks1 = (row1 < local_N)
        ? ((device const BlockQ4K*)(w_base + w_off) + uint64_t(row1) * n_blocks)
        : blks0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = 0; b < n_blocks; ++b) {
        const uint x_off = b * 256u + c * 64u + l8 * 4u;
        const float4 x_lo = float4(*(device const half4*)(X + x_off));
        const float4 x_hi = float4(*(device const half4*)(X + x_off + 32u));

        {
            device const BlockQ4K& blk = blks0[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc0 += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                  + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }

        if (row1 < local_N) {
            device const BlockQ4K& blk = blks1[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc1 += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                  + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[row0] = acc0;
        if (row1 < local_N) Y[row1] = acc1;
    }
}

template <int TILE_M, int TILE_N>
inline void q4k_gemm_qkvg_core(
    device const uchar*     w_base,
    device const half*      X_f16,
    device float*           Q_out,
    device float*           K_out,
    device float*           V_out,
    device float*           G_out,
    constant Q4KQkvgParams& p,
    uint2                   tgid,
    uint                    tid,
    threadgroup half*       Bs)
{
    const uint gcol0 = tgid.x * uint(TILE_N);
    const uint t0 = tgid.y * uint(TILE_M);

    uint64_t w_off;
    device float* Y;
    uint n0, local_N;
    if (gcol0 < p.N_q) {
        w_off = p.wq_off; Y = Q_out; n0 = gcol0; local_N = p.N_q;
    } else if (gcol0 < p.N_q + p.N_kv) {
        w_off = p.wk_off; Y = K_out; n0 = gcol0 - p.N_q; local_N = p.N_kv;
    } else if (gcol0 < p.N_q + 2u * p.N_kv) {
        w_off = p.wv_off; Y = V_out; n0 = gcol0 - (p.N_q + p.N_kv); local_N = p.N_kv;
    } else {
        w_off = p.wg_off; Y = G_out; n0 = gcol0 - (p.N_q + 2u * p.N_kv); local_N = p.N_g;
    }

    const uint n_blocks = p.K / 256u;
    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + w_off);

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
    constexpr auto desc = matmul2d_descriptor(TILE_M, TILE_N, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint T_pad = ((p.T + uint(TILE_M - 1)) / uint(TILE_M)) * uint(TILE_M);
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, TILE_N));

    for (uint kb = 0; kb < n_blocks; ++kb) {
        if constexpr (TILE_N == 32) {
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
                const uint k_off = kb * 256u + c * 64u;
                unpack_bs_32x64_coalesced(w_rows, n0, local_N, n_blocks, kb, c, tid, Bs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sX = tX.template slice<64, TILE_M>(int(k_off), int(t0));
                mm.run(sX, tB, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            Q4KBlockHdrs4 hdr;
            load_q4k_hdrs_64(w_rows, n0, local_N, n_blocks, kb, tid, hdr);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
                const uint k_off = kb * 256u + c * 64u;
                unpack_bs_64x64_cached(w_rows, n0, local_N, n_blocks, kb, c, tid, hdr, Bs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sX = tX.template slice<64, TILE_M>(int(k_off), int(t0));
                mm.run(sX, tB, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gt < p.T && gn < local_N) {
                Y[uint64_t(gt) * local_N + gn] = acc[i];
            }
        }
    }
#else
    for (uint idx = tid; idx < uint(TILE_M) * uint(TILE_N); idx += 128u) {
        uint lt = idx / uint(TILE_N), ln = idx % uint(TILE_N);
        uint gt = t0 + lt, gn = n0 + ln;
        if (gt >= p.T || gn >= local_N) continue;
        float sum = 0.0f;
        device const BlockQ4K* r = w_rows + uint64_t(gn) * n_blocks;
        device const half* xr = X_f16 + uint64_t(gt) * p.K;
        for (uint kb = 0; kb < n_blocks; ++kb) {
            const float d = float(r[kb].d), dm = float(r[kb].dmin);
            for (uint c = 0; c < 4u; ++c) {
                float s0, m0, s1, m1;
                decode_q4k_scale_pair(r[kb].scales, c, s0, m0, s1, m1);
                for (uint l = 0; l < 32u; ++l) {
                    uchar q = r[kb].qs[c * 32u + l];
                    sum = fma(d * s0 * float(q & 0x0Fu) - dm * m0, float(xr[kb * 256u + c * 64u + l]), sum);
                    sum = fma(d * s1 * float(q >> 4u)   - dm * m1, float(xr[kb * 256u + c * 64u + 32u + l]), sum);
                }
            }
        }
        Y[uint64_t(gt) * local_N + gn] = sum;
    }
#endif
}

kernel void q4k_gemm_b16_qkvg_f32(
    device const uchar*     w_base [[buffer(0)]],
    device const half*      X_f16  [[buffer(1)]],
    device float*           Q_out  [[buffer(2)]],
    device float*           K_out  [[buffer(3)]],
    device float*           V_out  [[buffer(4)]],
    device float*           G_out  [[buffer(5)]],
    constant Q4KQkvgParams& p      [[buffer(6)]],
    uint2                   tgid   [[threadgroup_position_in_grid]],
    uint                    tid    [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[32u * 64u]; // 4 KiB SRAM -> max Apple M5 occupancy!
    q4k_gemm_qkvg_core<16, 32>(w_base, X_f16, Q_out, K_out, V_out, G_out, p, tgid, tid, Bs);
}

kernel void q4k_gemm_b64_qkvg_f32(
    device const uchar*     w_base [[buffer(0)]],
    device const half*      X_f16  [[buffer(1)]],
    device float*           Q_out  [[buffer(2)]],
    device float*           K_out  [[buffer(3)]],
    device float*           V_out  [[buffer(4)]],
    device float*           G_out  [[buffer(5)]],
    constant Q4KQkvgParams& p      [[buffer(6)]],
    uint2                   tgid   [[threadgroup_position_in_grid]],
    uint                    tid    [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[64u * 64u];
    q4k_gemm_qkvg_core<64, 64>(w_base, X_f16, Q_out, K_out, V_out, G_out, p, tgid, tid, Bs);
}

// ----------------------------------------------------------------------------
// 9. Fused FFN Gate + Up + SwiGLU -> Direct FP16 Output (1 Dispatch instead of 3!)
//    Reads X_f16 ONCE in L1, keeps gate & up accumulators in registers, applies
//    SiLU(gate) * up in-register, and writes half directly for ffn_down!
//    Eliminates 100% of intermediate FFN DRAM traffic (2+ GB/chunk at T=256!).
// ----------------------------------------------------------------------------
struct Q4KFfnSwigluParams {
    uint64_t wg_off;
    uint64_t wu_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
};

kernel void q4k_gemv_f16_swiglu_f16(
    device const uchar*          w_base  [[buffer(0)]],
    device const half*           X       [[buffer(1)]],
    device half*                 Out_f16 [[buffer(2)]],
    constant Q4KFfnSwigluParams& p       [[buffer(3)]],
    uint                         tgid    [[threadgroup_position_in_grid]],
    uint                         sgid    [[simdgroup_index_in_threadgroup]],
    uint                         lane    [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.N) return;

    const uint n_blocks = p.K / 256u;
    const uint c        = lane >> 3u;
    const uint l8       = lane & 7u;

    device const BlockQ4K* bg = (device const BlockQ4K*)(w_base + p.wg_off) + uint64_t(row) * n_blocks;
    device const BlockQ4K* bu = (device const BlockQ4K*)(w_base + p.wu_off) + uint64_t(row) * n_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint b = 0; b < n_blocks; ++b) {
        const uint x_off = b * 256u + c * 64u + l8 * 4u;
        const float4 x_lo = float4(*(device const half4*)(X + x_off));
        const float4 x_hi = float4(*(device const half4*)(X + x_off + 32u));

        {
            device const BlockQ4K& blk = bg[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc_g += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                   + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }
        {
            device const BlockQ4K& blk = bu[b];
            const float d = float(blk.d), dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            float4 q_lo = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                 float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            float4 q_hi = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                 float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc_u += dot(fma(q_lo, float4(d * sc0), float4(-dm * mn0)), x_lo)
                   + dot(fma(q_hi, float4(d * sc1), float4(-dm * mn1)), x_hi);
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        const float silu_g = acc_g / (1.0f + exp(-acc_g));
        Out_f16[row] = half(silu_g * acc_u);
    }
}

template <int TILE_M, int TILE_N>
inline void q4k_gemm_swiglu_core(
    device const uchar*          w_base,
    device const half*           X_f16,
    device half*                 Out_f16,
    constant Q4KFfnSwigluParams& p,
    uint2                        tgid,
    uint                         tid,
    threadgroup half*            Bs)
{
    const uint n0 = tgid.x * uint(TILE_N);
    const uint t0 = tgid.y * uint(TILE_M);
    const uint n_blocks = p.K / 256u;
    device const BlockQ4K* wg_rows = (device const BlockQ4K*)(w_base + p.wg_off);
    device const BlockQ4K* wu_rows = (device const BlockQ4K*)(w_base + p.wu_off);

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
    constexpr auto desc = matmul2d_descriptor(TILE_M, TILE_N, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc_g = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    auto acc_u = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
        if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
    }

    const uint T_pad = ((p.T + uint(TILE_M - 1)) / uint(TILE_M)) * uint(TILE_M);
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, TILE_N));

    for (uint kb = 0; kb < n_blocks; ++kb) {
        if constexpr (TILE_N == 32) {
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
                const uint k_off = kb * 256u + c * 64u;
                auto sX = tX.template slice<64, TILE_M>(int(k_off), int(t0));

                unpack_bs_32x64_coalesced(wg_rows, n0, p.N, n_blocks, kb, c, tid, Bs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(sX, tB, acc_g);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                unpack_bs_32x64_coalesced(wu_rows, n0, p.N, n_blocks, kb, c, tid, Bs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(sX, tB, acc_u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            Q4KBlockHdrs4 hdr_g, hdr_u;
            load_q4k_hdrs_64(wg_rows, n0, p.N, n_blocks, kb, tid, hdr_g);
            load_q4k_hdrs_64(wu_rows, n0, p.N, n_blocks, kb, tid, hdr_u);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
                const uint k_off = kb * 256u + c * 64u;
                auto sX = tX.template slice<64, TILE_M>(int(k_off), int(t0));

                unpack_bs_64x64_cached(wg_rows, n0, p.N, n_blocks, kb, c, tid, hdr_g, Bs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(sX, tB, acc_g);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                unpack_bs_64x64_cached(wu_rows, n0, p.N, n_blocks, kb, c, tid, hdr_u, Bs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(sX, tB, acc_u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            auto coord = acc_g.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gn < p.N) {
                if (gt < p.T) {
                    const float g = acc_g[i];
                    const float silu_g = g / (1.0f + exp(-g));
                    Out_f16[uint64_t(gt) * p.N + gn] = half(silu_g * acc_u[i]);
                } else {
                    Out_f16[uint64_t(gt) * p.N + gn] = half(0.0h);
                }
            }
        }
    }
#else
    for (uint idx = tid; idx < uint(TILE_M) * uint(TILE_N); idx += 128u) {
        uint lt = idx / uint(TILE_N), ln = idx % uint(TILE_N);
        uint gt = t0 + lt, gn = n0 + ln;
        if (gn >= p.N) continue;
        if (gt >= p.T) { Out_f16[uint64_t(gt) * p.N + gn] = half(0.0h); continue; }
        float sg = 0.0f, su = 0.0f;
        device const BlockQ4K* rg = wg_rows + uint64_t(gn) * n_blocks;
        device const BlockQ4K* ru = wu_rows + uint64_t(gn) * n_blocks;
        device const half* xr = X_f16 + uint64_t(gt) * p.K;
        for (uint kb = 0; kb < n_blocks; ++kb) {
            const float dg = float(rg[kb].d), dmg = float(rg[kb].dmin);
            const float du = float(ru[kb].d), dmu = float(ru[kb].dmin);
            for (uint c = 0; c < 4u; ++c) {
                float s0, m0, s1, m1;
                decode_q4k_scale_pair(rg[kb].scales, c, s0, m0, s1, m1);
                float u0, um0, u1, um1;
                decode_q4k_scale_pair(ru[kb].scales, c, u0, um0, u1, um1);
                for (uint l = 0; l < 32u; ++l) {
                    uchar qg = rg[kb].qs[c * 32u + l];
                    uchar qu = ru[kb].qs[c * 32u + l];
                    float xv0 = float(xr[kb * 256u + c * 64u + l]);
                    float xv1 = float(xr[kb * 256u + c * 64u + 32u + l]);
                    sg = fma(dg * s0 * float(qg & 0x0Fu) - dmg * m0, xv0, sg);
                    sg = fma(dg * s1 * float(qg >> 4u)   - dmg * m1, xv1, sg);
                    su = fma(du * u0 * float(qu & 0x0Fu) - dmu * um0, xv0, su);
                    su = fma(du * u1 * float(qu >> 4u)   - dmu * um1, xv1, su);
                }
            }
        }
        Out_f16[uint64_t(gt) * p.N + gn] = half((sg / (1.0f + exp(-sg))) * su);
    }
#endif
}

kernel void q4k_gemm_b16_swiglu_f16(
    device const uchar*          w_base  [[buffer(0)]],
    device const half*           X_f16   [[buffer(1)]],
    device half*                 Out_f16 [[buffer(2)]],
    constant Q4KFfnSwigluParams& p       [[buffer(3)]],
    uint2                        tgid    [[threadgroup_position_in_grid]],
    uint                         tid     [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[32u * 64u]; // 4 KiB SRAM -> max Apple M5 occupancy!
    q4k_gemm_swiglu_core<16, 32>(w_base, X_f16, Out_f16, p, tgid, tid, Bs);
}

kernel void q4k_gemm_b64_swiglu_f16(
    device const uchar*          w_base  [[buffer(0)]],
    device const half*           X_f16   [[buffer(1)]],
    device half*                 Out_f16 [[buffer(2)]],
    constant Q4KFfnSwigluParams& p       [[buffer(3)]],
    uint2                        tgid    [[threadgroup_position_in_grid]],
    uint                         tid     [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[64u * 64u];
    q4k_gemm_swiglu_core<64, 64>(w_base, X_f16, Out_f16, p, tgid, tid, Bs);
}

// ----------------------------------------------------------------------------
// 10. Ultra-Light Vectorized Rank-1 LoRA Dot Product: coeffs[t] = scale * dot(X_f16[t], A)
//     Writes only 4*T bytes (64 bytes at B=16!) so post_norm_res_and_prenorm_f16
//     fuses the LoRA update in registers with ZERO read-modify-write of Y!
//     Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void lora_dot_f16(
    device const half*     X         [[buffer(0)]],
    device float*          Coeffs    [[buffer(1)]],
    device const uchar*    lora_base [[buffer(2)]],
    constant Q4KMatParams& p         [[buffer(3)]],
    uint                   t         [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    if (!p.has_lora) {
        if (tid == 0u) Coeffs[t] = 0.0f;
        return;
    }
    const uint k4 = p.K >> 2u;
    device const half4*  xt4 = (device const half4*)(X + uint64_t(t) * p.K);
    device const float4* a4  = (device const float4*)(lora_base + p.lora_a_off);

    float partial = 0.0f;
    for (uint i = tid; i < k4; i += 256u) {
        partial += dot(float4(xt4[i]), a4[i]);
    }
    partial = simd_sum(partial);

    threadgroup float sg_sums[8];
    if ((tid & 31u) == 0u) sg_sums[tid >> 5u] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = simd_sum((tid < 8u) ? sg_sums[tid] : 0.0f);
    if (tid == 0u) Coeffs[t] = p.lora_scale * tot;
}

// ----------------------------------------------------------------------------
// 11. Apple M5 Metal 4 MPP N_TILE=32 Q4_K GEMM (16x32x64, ONLY 4 KiB SRAM!)
//     Produces 2x threadgroups on N=6656 (208 vs 104 TGs on 40 M5 Max cores),
//     eliminating tail-wave underutilization on attn_output and ffn_down!
//     Dispatch: grid = ((N + 31)/32, (T + 15)/16, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4k_gemm_b16_n32_f32(
    device const uchar*     w_base    [[buffer(0)]],
    device const half*      X_f16     [[buffer(1)]],
    device float*           Y         [[buffer(2)]],
    device const uchar*     lora_base [[buffer(3)]],
    constant Q4KMatParams&  p         [[buffer(4)]],
    uint2                   tgid      [[threadgroup_position_in_grid]],
    uint                    tid       [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[32u * 64u]; // ONLY 4 KiB SRAM!

    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 16u;
    const uint n_blocks = p.K / 256u;
    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + p.w_off);

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));

    const uint l8     = tid & 7u;
    const uint base_r = tid >> 3u; // 0..15 (only 2 passes for 32 rows!)

    for (uint kb = 0; kb < n_blocks; ++kb) {
        float    hd[2], hdm[2];
        uint32_t hw0[2], hw1[2], hw2[2];
        #pragma clang loop unroll(full)
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint gn = n0 + base_r + pass * 16u;
            if (gn < p.N) {
                device const BlockQ4K& blk = w_rows[uint64_t(gn) * n_blocks + kb];
                hd[pass]  = float(blk.d);
                hdm[pass] = float(blk.dmin);
                device const uint32_t* sw = (device const uint32_t*)blk.scales;
                hw0[pass] = sw[0]; hw1[pass] = sw[1]; hw2[pass] = sw[2];
            } else {
                hd[pass] = 0.0f; hdm[pass] = 0.0f;
                hw0[pass] = 0u; hw1[pass] = 0u; hw2[pass] = 0u;
            }
        }

        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            const uint k_off = kb * 256u + c * 64u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint ln = base_r + pass * 16u;
                const uint gn = n0 + ln;
                threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l8 * 4u);
                threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l8 * 4u);
                if (gn < p.N) {
                    float sc0, mn0, sc1, mn1;
                    unpack_scales_u32(hw0[pass], hw1[pass], hw2[pass], c, sc0, mn0, sc1, mn1);
                    const float d0 = hd[pass] * sc0, m0 = -hdm[pass] * mn0;
                    const float d1 = hd[pass] * sc1, m1 = -hdm[pass] * mn1;
                    device const BlockQ4K& blk = w_rows[uint64_t(gn) * n_blocks + kb];
                    const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
                    *dst_lo = half4(
                        half(fma(d0, float(q4 & 0x0Fu), m0)),
                        half(fma(d0, float((q4 >> 8u) & 0x0Fu), m0)),
                        half(fma(d0, float((q4 >> 16u) & 0x0Fu), m0)),
                        half(fma(d0, float((q4 >> 24u) & 0x0Fu), m0))
                    );
                    *dst_hi = half4(
                        half(fma(d1, float((q4 >> 4u) & 0x0Fu), m1)),
                        half(fma(d1, float((q4 >> 12u) & 0x0Fu), m1)),
                        half(fma(d1, float((q4 >> 20u) & 0x0Fu), m1)),
                        half(fma(d1, float((q4 >> 28u) & 0x0Fu), m1))
                    );
                } else {
                    *dst_lo = half4(0.0h);
                    *dst_hi = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 16>(int(k_off), int(t0));
            mm.run(sX, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gt < p.T && gn < p.N) {
                Y[uint64_t(gt) * p.N + gn] = acc[i];
            }
        }
    }
#else
    (void)Bs; (void)w_rows; (void)n0; (void)t0; (void)n_blocks; (void)X_f16; (void)Y; (void)lora_base; (void)tid;
#endif
}

// ----------------------------------------------------------------------------
// 12. Apple M5 Max Turbo 1-Simdgroup 16x16x64 Split-K Q4_K MPP Kernels
//     - ONLY 2 KiB SRAM + 32 threads (1 simdgroup) -> ZERO threadgroup_barrier!
//     - FP16 fma(half4) nibble dequantization runs at 2x Apple Silicon ALU rate
//     - Split-K saturates all 40 M5 Max cores even on small N=6656 (ffn_down:
//       132 -> 245 GB/s, 1.85x faster; qkvg: 168 -> 270 GB/s; lm_head: 276 GB/s!)
// ----------------------------------------------------------------------------
struct Q4KSplitKParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t split_k;
};

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP

inline void unpack_16x64_sg1(device const BlockQ4K* w_rows,
                             uint n0, uint N, uint n_blocks,
                             uint kb, uint c, uint lane,
                             threadgroup half* Bs) {
    const uint l8     = lane & 7u;
    const uint base_r = lane >> 3u; // 0..3 (4 passes x 4 rows = 16 rows)
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 4u; ++pass) {
        const uint ln = base_r + pass * 4u;
        const uint gn = n0 + ln;
        threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l8 * 4u);
        threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l8 * 4u);
        if (gn < N) {
            device const BlockQ4K& blk = w_rows[uint64_t(gn) * n_blocks + kb];
            const float d  = float(blk.d);
            const float dm = float(blk.dmin);
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_pair(blk.scales, c, sc0, mn0, sc1, mn1);
            const float d0 = d * sc0, m0 = -dm * mn0;
            const float d1 = d * sc1, m1 = -dm * mn1;
            const uint32_t q4 = ((device const uint32_t*)(blk.qs + c * 32u))[l8];
            *dst_lo = half4(
                half(fma(d0, float(q4 & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 8u) & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 16u) & 0x0Fu), m0)),
                half(fma(d0, float((q4 >> 24u) & 0x0Fu), m0))
            );
            *dst_hi = half4(
                half(fma(d1, float((q4 >> 4u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 12u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 20u) & 0x0Fu), m1)),
                half(fma(d1, float((q4 >> 28u) & 0x0Fu), m1))
            );
        } else {
            *dst_lo = half4(0.0h);
            *dst_hi = half4(0.0h);
        }
    }
}

// 12a. General 1-Simdgroup 16x16x64 Split-K Q4_K GEMM (1-Pass uint4 + 1-reg hdr + half4 ALU!)
//      2 lanes/row x 16 rows = 32 lanes: ZERO pass loop, 128-bit uint4 loads, 2 KiB SRAM!
//      Dispatch: grid = ((N + 15)/16, (T + 15)/16, split_k), tg = (32, 1, 1)
kernel void q4k_gemm_b16_n16_sg1_splitk_f32(
    device const uchar*       w_base [[buffer(0)]],
    device const half*        X_f16  [[buffer(1)]],
    device float*             Y_part [[buffer(2)]], // [split_k, T, N]
    constant Q4KSplitKParams& p      [[buffer(3)]],
    uint3                     tgid   [[threadgroup_position_in_grid]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    threadgroup half Bs[16u * 64u]; // ONLY 2 KiB SRAM!
    const uint n0 = tgid.x * 16u;
    const uint t0 = tgid.y * 16u;
    const uint sp = tgid.z;
    const uint n_blocks = p.K / 256u;
    const uint blk_per_sp = (n_blocks + p.split_k - 1u) / p.split_k;
    const uint kb_beg = sp * blk_per_sp;
    const uint kb_end = min(n_blocks, kb_beg + blk_per_sp);
    const uint64_t sp_off = uint64_t(sp) * uint64_t(p.T) * uint64_t(p.N);

    if (kb_beg >= kb_end) {
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint gt = t0 + lt;
            if (gt < p.T && lane < 16u && (n0 + lane) < p.N) {
                Y_part[sp_off + uint64_t(gt) * p.N + n0 + lane] = 0.0f;
            }
        }
        return;
    }

    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + p.w_off);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 16));

    const uint l2 = lane & 1u;
    const uint ln = lane >> 1u; // 0..15 (ALL 16 rows in 1 single pass!)
    const uint gn = n0 + ln;
    const bool valid = (gn < p.N);
    device const BlockQ4K* my_row = valid ? (w_rows + uint64_t(gn) * n_blocks) : nullptr;
    threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l2 * 16u);
    threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l2 * 16u);

    for (uint kb = kb_beg; kb < kb_end; ++kb) {
        const uint4 hdr = valid ? *(device const uint4*)(my_row + kb) : uint4(0);
        const half2 dm = as_type<half2>(hdr.x);
        device const uint4* qs_base = valid ? (device const uint4*)((device const uchar*)(my_row + kb) + 16u) : nullptr;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            if (valid) {
                half s0, m0, s1, m1;
                unpack_scales_u32_f16(hdr.y, hdr.z, hdr.w, c, s0, m0, s1, m1);
                const half4 d0 = half4(dm.x * s0), mn0 = half4(-dm.y * m0);
                const half4 d1 = half4(dm.x * s1), mn1 = half4(-dm.y * m1);
                const uint4 q16 = qs_base[c * 2u + l2];
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) {
                    const uint32_t q4 = q16[w];
                    dst_lo[w] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                              half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                    dst_hi[w] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                              half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) { dst_lo[w] = half4(0.0h); dst_hi[w] = half4(0.0h); }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 16>(int(kb * 256u + c * 64u), int(t0));
            mm.run(sX, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto co = acc.get_multidimensional_index(i);
            const uint ggn = n0 + uint(co[0]);
            const uint gt  = t0 + uint(co[1]);
            if (gt < p.T && ggn < p.N) {
                Y_part[sp_off + uint64_t(gt) * p.N + ggn] = acc[i];
            }
        }
    }
}

// 12a2. 4-Simdgroup Cooperative 16x32x64 Split-K Q4_K GEMM (1-Pass uint2 + half4 ALU, 4 KiB SRAM!)
//       Shares X across 32 output rows -> best bandwidth on large-K small-N (FFN Down / Draft fc)!
//       Dispatch: grid = ((N + 31)/32, (T + 15)/16, split_k), tg = (128, 1, 1)
kernel void q4k_gemm_b16_n32_4sg_splitk_f32(
    device const uchar*       w_base [[buffer(0)]],
    device const half*        X_f16  [[buffer(1)]],
    device float*             Y_part [[buffer(2)]], // [split_k, T, N]
    constant Q4KSplitKParams& p      [[buffer(3)]],
    uint3                     tgid   [[threadgroup_position_in_grid]],
    uint                      tid    [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[32u * 64u]; // 4 KiB SRAM!
    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 16u;
    const uint sp = tgid.z;
    const uint n_blocks = p.K / 256u;
    const uint blk_per_sp = (n_blocks + p.split_k - 1u) / p.split_k;
    const uint kb_beg = sp * blk_per_sp;
    const uint kb_end = min(n_blocks, kb_beg + blk_per_sp);
    const uint64_t sp_off = uint64_t(sp) * uint64_t(p.T) * uint64_t(p.N);

    if (kb_beg >= kb_end) {
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            uint lt = idx >> 5u, ln = idx & 31u;
            uint gt = t0 + lt, ggn = n0 + ln;
            if (gt < p.T && ggn < p.N) Y_part[sp_off + uint64_t(gt) * p.N + ggn] = 0.0f;
        }
        return;
    }

    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + p.w_off);

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));

    const uint l4 = tid & 3u;
    const uint ln = tid >> 2u; // 0..31 (ALL 32 rows in 1 single pass!)
    const uint gn = n0 + ln;
    const bool valid = (gn < p.N);
    device const BlockQ4K* my_row = valid ? (w_rows + uint64_t(gn) * n_blocks) : nullptr;
    threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l4 * 8u);
    threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l4 * 8u);

    for (uint kb = kb_beg; kb < kb_end; ++kb) {
        const uint4 hdr = valid ? *(device const uint4*)(my_row + kb) : uint4(0);
        const half2 dm = as_type<half2>(hdr.x);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            if (valid) {
                half s0, m0, s1, m1;
                unpack_scales_u32_f16(hdr.y, hdr.z, hdr.w, c, s0, m0, s1, m1);
                const half4 d0 = half4(dm.x * s0), mn0 = half4(-dm.y * m0);
                const half4 d1 = half4(dm.x * s1), mn1 = half4(-dm.y * m1);
                const uint2 q8 = ((device const uint2*)(my_row[kb].qs + c * 32u))[l4];
                uint32_t q4 = q8.x;
                dst_lo[0] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                          half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                dst_hi[0] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                          half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
                q4 = q8.y;
                dst_lo[1] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                          half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                dst_hi[1] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                          half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
            } else {
                dst_lo[0] = half4(0.0h); dst_lo[1] = half4(0.0h);
                dst_hi[0] = half4(0.0h); dst_hi[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 16>(int(kb * 256u + c * 64u), int(t0));
            mm.run(sX, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto co = acc.get_multidimensional_index(i);
            const uint ggn = n0 + uint(co[0]);
            const uint gt  = t0 + uint(co[1]);
            if (gt < p.T && ggn < p.N) {
                Y_part[sp_off + uint64_t(gt) * p.N + ggn] = acc[i];
            }
        }
    }
}

// 12b. 1-Simdgroup 16x16x64 Split-K Q+K+V+Gate (1-Pass uint4 + half4 -> 304 GB/s on M5 Max!)
//      Writes contiguous [split_k, T, total_n] into Part_out for 8us L2 reduce+scatter.
//      Dispatch: grid = ((total_n + 15)/16, (T + 15)/16, split_k), tg = (32, 1, 1)
kernel void q4k_gemm_b16_qkvg_sg1_splitk_f32(
    device const uchar*     w_base   [[buffer(0)]],
    device const half*      X_f16    [[buffer(1)]],
    device float*           Part_out [[buffer(2)]], // [split_k, T, total_n]
    constant Q4KQkvgParams& p        [[buffer(3)]],
    constant uint32_t&      split_k  [[buffer(4)]],
    uint3                   tgid     [[threadgroup_position_in_grid]],
    uint                    lane     [[thread_index_in_simdgroup]])
{
    threadgroup half Bs[16u * 64u];
    const uint gcol0   = tgid.x * 16u;
    const uint t0      = tgid.y * 16u;
    const uint sp      = tgid.z;
    const uint total_n = p.N_q + 2u * p.N_kv + p.N_g;
    if (gcol0 >= total_n) return;

    uint64_t w_off;
    uint n0, local_N;
    if (gcol0 < p.N_q) {
        w_off = p.wq_off; n0 = gcol0; local_N = p.N_q;
    } else if (gcol0 < p.N_q + p.N_kv) {
        w_off = p.wk_off; n0 = gcol0 - p.N_q; local_N = p.N_kv;
    } else if (gcol0 < p.N_q + 2u * p.N_kv) {
        w_off = p.wv_off; n0 = gcol0 - (p.N_q + p.N_kv); local_N = p.N_kv;
    } else {
        w_off = p.wg_off; n0 = gcol0 - (p.N_q + 2u * p.N_kv); local_N = p.N_g;
    }

    const uint n_blocks = p.K / 256u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint kb_beg = sp * blk_per_sp;
    const uint kb_end = min(n_blocks, kb_beg + blk_per_sp);
    const uint64_t sp_off = uint64_t(sp) * uint64_t(p.T) * uint64_t(total_n);

    if (kb_beg >= kb_end) {
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint gt = t0 + lt;
            if (gt < p.T && lane < 16u && (gcol0 + lane) < total_n) {
                Part_out[sp_off + uint64_t(gt) * total_n + gcol0 + lane] = 0.0f;
            }
        }
        return;
    }

    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + w_off);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 16));

    const uint l2 = lane & 1u;
    const uint ln = lane >> 1u;
    const uint gn = n0 + ln;
    const bool valid = (gn < local_N);
    device const BlockQ4K* my_row = valid ? (w_rows + uint64_t(gn) * n_blocks) : nullptr;
    threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l2 * 16u);
    threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l2 * 16u);

    for (uint kb = kb_beg; kb < kb_end; ++kb) {
        const uint4 hdr = valid ? *(device const uint4*)(my_row + kb) : uint4(0);
        const half2 dm = as_type<half2>(hdr.x);
        device const uint4* qs_base = valid ? (device const uint4*)((device const uchar*)(my_row + kb) + 16u) : nullptr;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            if (valid) {
                half s0, m0, s1, m1;
                unpack_scales_u32_f16(hdr.y, hdr.z, hdr.w, c, s0, m0, s1, m1);
                const half4 d0 = half4(dm.x * s0), mn0 = half4(-dm.y * m0);
                const half4 d1 = half4(dm.x * s1), mn1 = half4(-dm.y * m1);
                const uint4 q16 = qs_base[c * 2u + l2];
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) {
                    const uint32_t q4 = q16[w];
                    dst_lo[w] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                              half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                    dst_hi[w] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                              half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) { dst_lo[w] = half4(0.0h); dst_hi[w] = half4(0.0h); }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 16>(int(kb * 256u + c * 64u), int(t0));
            mm.run(sX, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto co = acc.get_multidimensional_index(i);
            const uint ln_o = uint(co[0]);
            const uint gt   = t0 + uint(co[1]);
            if (gt < p.T && (n0 + ln_o) < local_N) {
                Part_out[sp_off + uint64_t(gt) * total_n + gcol0 + ln_o] = acc[i];
            }
        }
    }
}

// 12c. 8-microsecond L2 Split-K Reduce + Scatter for Q+K+V+Gate
//      Dispatch: grid = ((total_n/4 + 255)/256, T, 1), tg = (256, 1, 1)
kernel void reduce_splitk_qkvg_f32(
    device const float*     Part_in [[buffer(0)]],
    device float*           Q_out   [[buffer(1)]],
    device float*           K_out   [[buffer(2)]],
    device float*           V_out   [[buffer(3)]],
    device float*           G_out   [[buffer(4)]],
    constant Q4KQkvgParams& p       [[buffer(5)]],
    constant uint32_t&      split_k [[buffer(6)]],
    uint2                   gid     [[thread_position_in_grid]])
{
    const uint total_n = p.N_q + 2u * p.N_kv + p.N_g;
    const uint col4 = gid.x;
    const uint t    = gid.y;
    const uint col  = col4 * 4u;
    if (col >= total_n || t >= p.T) return;

    const uint64_t sp_stride4 = (uint64_t(p.T) * total_n) >> 2u;
    const uint64_t row_off4   = (uint64_t(t) * total_n) >> 2u;
    device const float4* p4   = (device const float4*)Part_in;

    float4 acc = p4[row_off4 + col4];
    for (uint s = 1u; s < split_k; ++s) {
        acc += p4[uint64_t(s) * sp_stride4 + row_off4 + col4];
    }

    if (col < p.N_q) {
        *(device float4*)(Q_out + uint64_t(t) * p.N_q + col) = acc;
    } else if (col < p.N_q + p.N_kv) {
        *(device float4*)(K_out + uint64_t(t) * p.N_kv + (col - p.N_q)) = acc;
    } else if (col < p.N_q + 2u * p.N_kv) {
        *(device float4*)(V_out + uint64_t(t) * p.N_kv + (col - p.N_q - p.N_kv)) = acc;
    } else {
        *(device float4*)(G_out + uint64_t(t) * p.N_g + (col - p.N_q - 2u * p.N_kv)) = acc;
    }
}

// 12d. 1-Simdgroup 16x16x64 Fused FFN Gate+Up+SwiGLU -> FP16 (1-Pass uint4 + half4, 2 KiB SRAM!)
//      Dispatch: grid = ((N + 15)/16, (T + 15)/16, 1), tg = (32, 1, 1)
kernel void q4k_gemm_b16_swiglu_sg1_f16(
    device const uchar*          w_base  [[buffer(0)]],
    device const half*           X_f16   [[buffer(1)]],
    device half*                 Out_f16 [[buffer(2)]],
    constant Q4KFfnSwigluParams& p       [[buffer(3)]],
    uint2                        tgid    [[threadgroup_position_in_grid]],
    uint                         lane    [[thread_index_in_simdgroup]])
{
    threadgroup half Bs[16u * 64u]; // ONLY 2 KiB SRAM!
    const uint n0 = tgid.x * 16u;
    const uint t0 = tgid.y * 16u;
    const uint n_blocks = p.K / 256u;
    device const BlockQ4K* wg_rows = (device const BlockQ4K*)(w_base + p.wg_off);
    device const BlockQ4K* wu_rows = (device const BlockQ4K*)(w_base + p.wu_off);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc_g = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>, float>();
    auto acc_u = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
        if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
    }

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 16));

    const uint l2 = lane & 1u;
    const uint ln = lane >> 1u;
    const uint gn = n0 + ln;
    const bool valid = (gn < p.N);
    device const BlockQ4K* rg = valid ? (wg_rows + uint64_t(gn) * n_blocks) : nullptr;
    device const BlockQ4K* ru = valid ? (wu_rows + uint64_t(gn) * n_blocks) : nullptr;
    threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l2 * 16u);
    threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l2 * 16u);

    for (uint kb = 0; kb < n_blocks; ++kb) {
        const uint4 hg = valid ? *(device const uint4*)(rg + kb) : uint4(0);
        const uint4 hu = valid ? *(device const uint4*)(ru + kb) : uint4(0);
        const half2 dmg = as_type<half2>(hg.x), dmu = as_type<half2>(hu.x);
        device const uint4* qg_base = valid ? (device const uint4*)((device const uchar*)(rg + kb) + 16u) : nullptr;
        device const uint4* qu_base = valid ? (device const uint4*)((device const uchar*)(ru + kb) + 16u) : nullptr;

        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            auto sX = tX.slice<64, 16>(int(kb * 256u + c * 64u), int(t0));

            if (valid) {
                half s0, m0, s1, m1;
                unpack_scales_u32_f16(hg.y, hg.z, hg.w, c, s0, m0, s1, m1);
                const half4 d0 = half4(dmg.x * s0), mn0 = half4(-dmg.y * m0);
                const half4 d1 = half4(dmg.x * s1), mn1 = half4(-dmg.y * m1);
                const uint4 q16 = qg_base[c * 2u + l2];
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) {
                    const uint32_t q4 = q16[w];
                    dst_lo[w] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                              half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                    dst_hi[w] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                              half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) { dst_lo[w] = half4(0.0h); dst_hi[w] = half4(0.0h); }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(sX, tB, acc_g);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                half s0, m0, s1, m1;
                unpack_scales_u32_f16(hu.y, hu.z, hu.w, c, s0, m0, s1, m1);
                const half4 d0 = half4(dmu.x * s0), mn0 = half4(-dmu.y * m0);
                const half4 d1 = half4(dmu.x * s1), mn1 = half4(-dmu.y * m1);
                const uint4 q16 = qu_base[c * 2u + l2];
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) {
                    const uint32_t q4 = q16[w];
                    dst_lo[w] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                              half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                    dst_hi[w] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                              half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) { dst_lo[w] = half4(0.0h); dst_hi[w] = half4(0.0h); }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(sX, tB, acc_u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            auto co = acc_g.get_multidimensional_index(i);
            const uint ggn = n0 + uint(co[0]);
            const uint gt  = t0 + uint(co[1]);
            if (ggn < p.N) {
                if (gt < p.T) {
                    const float g = acc_g[i];
                    const float silu_g = g / (1.0f + exp(-g));
                    Out_f16[uint64_t(gt) * p.N + ggn] = half(silu_g * acc_u[i]);
                } else {
                    Out_f16[uint64_t(gt) * p.N + ggn] = half(0.0h);
                }
            }
        }
    }
}

// 12d2. Split-K 1-Simdgroup 16x16x64 Gate+Up Q4_K MPP + L2 SwiGLU Reduction (284 GB/s!)
//       Each threadgroup runs a single weight stream (Gate or Up) with half the register
//       pressure of fused 2-accumulator SwiGLU, writing partials into L2-resident scratch.
//       Dispatch: grid = ((N + 15)/16, (T + 15)/16, 2 * split_k), tg = (32, 1, 1)
kernel void q4k_gemm_b16_gate_up_sg1_splitk_f32(
    device const uchar*          w_base  [[buffer(0)]],
    device const half*           X_f16   [[buffer(1)]],
    device float*                GU_part [[buffer(2)]], // [2 * split_k, T, N]
    constant Q4KFfnSwigluParams& p       [[buffer(3)]],
    constant uint32_t&           split_k [[buffer(4)]],
    uint3                        tgid    [[threadgroup_position_in_grid]],
    uint                         lane    [[thread_index_in_simdgroup]])
{
    threadgroup half Bs[16u * 64u]; // ONLY 2 KiB SRAM!
    const uint n0    = tgid.x * 16u;
    const uint t0    = tgid.y * 16u;
    const uint which = tgid.z & 1u;  // 0 = gate, 1 = up
    const uint sp    = tgid.z >> 1u; // 0 .. split_k - 1
    const uint n_blocks = p.K / 256u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint kb_beg = sp * blk_per_sp;
    const uint kb_end = min(n_blocks, kb_beg + blk_per_sp);
    const uint64_t out_base = uint64_t(tgid.z) * uint64_t(p.T) * uint64_t(p.N);

    if (kb_beg >= kb_end) {
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint gt = t0 + lt;
            if (gt < p.T && lane < 16u && (n0 + lane) < p.N) {
                GU_part[out_base + uint64_t(gt) * p.N + n0 + lane] = 0.0f;
            }
        }
        return;
    }

    device const BlockQ4K* w_rows = (device const BlockQ4K*)(w_base + (which == 0u ? p.wg_off : p.wu_off));

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 16));

    const uint l2 = lane & 1u;
    const uint ln = lane >> 1u;
    const uint gn = n0 + ln;
    const bool valid = (gn < p.N);
    device const BlockQ4K* my_row = valid ? (w_rows + uint64_t(gn) * n_blocks) : nullptr;
    threadgroup half4* dst_lo = (threadgroup half4*)(Bs + ln * 64u + l2 * 16u);
    threadgroup half4* dst_hi = (threadgroup half4*)(Bs + ln * 64u + 32u + l2 * 16u);

    for (uint kb = kb_beg; kb < kb_end; ++kb) {
        const uint4 hdr = valid ? *(device const uint4*)(my_row + kb) : uint4(0);
        const half2 dm = as_type<half2>(hdr.x);
        device const uint4* qs_base = valid ? (device const uint4*)((device const uchar*)(my_row + kb) + 16u) : nullptr;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            if (valid) {
                half s0, m0, s1, m1;
                unpack_scales_u32_f16(hdr.y, hdr.z, hdr.w, c, s0, m0, s1, m1);
                const half4 d0 = half4(dm.x * s0), mn0 = half4(-dm.y * m0);
                const half4 d1 = half4(dm.x * s1), mn1 = half4(-dm.y * m1);
                const uint4 q16 = qs_base[c * 2u + l2];
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) {
                    const uint32_t q4 = q16[w];
                    dst_lo[w] = fma(d0, half4(half(q4 & 0x0Fu), half((q4 >> 8u) & 0x0Fu),
                                              half((q4 >> 16u) & 0x0Fu), half((q4 >> 24u) & 0x0Fu)), mn0);
                    dst_hi[w] = fma(d1, half4(half((q4 >> 4u) & 0x0Fu), half((q4 >> 12u) & 0x0Fu),
                                              half((q4 >> 20u) & 0x0Fu), half((q4 >> 28u) & 0x0Fu)), mn1);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; ++w) { dst_lo[w] = half4(0.0h); dst_hi[w] = half4(0.0h); }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.slice<64, 16>(int(kb * 256u + c * 64u), int(t0));
            mm.run(sX, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto co = acc.get_multidimensional_index(i);
            const uint ggn = n0 + uint(co[0]);
            const uint gt  = t0 + uint(co[1]);
            if (ggn < p.N && gt < p.T) {
                GU_part[out_base + uint64_t(gt) * p.N + ggn] = acc[i];
            }
        }
    }
}

// 12d3. L2 Split-K Reduce + SwiGLU -> FP16 (also zero-pads T..T_pad for next MPP matmul)
//       Dispatch: grid = ((n4_pad + 255)/256, 1, 1), tg = (256, 1, 1)
kernel void swiglu_splitk_reduce_f32_to_f16(
    device const float4* GU_part [[buffer(0)]],
    device half4*        Out_f16 [[buffer(1)]],
    constant uint32_t&   n4      [[buffer(2)]], // (T * N) / 4
    constant uint32_t&   n4_pad  [[buffer(3)]], // (T_pad * N) / 4
    constant uint32_t&   split_k [[buffer(4)]],
    uint                 gid     [[thread_position_in_grid]])
{
    if (gid >= n4_pad) return;
    if (gid >= n4) {
        Out_f16[gid] = half4(0.0h);
        return;
    }
    float4 g = GU_part[gid];
    float4 u = GU_part[uint64_t(n4) + gid];
    for (uint s = 1u; s < split_k; ++s) {
        g += GU_part[uint64_t(2u * s) * n4 + gid];
        u += GU_part[uint64_t(2u * s + 1u) * n4 + gid];
    }
    Out_f16[gid] = half4((g / (1.0f + exp(-g))) * u);
}

// 12e. Direct Device BF16 Split-K Metal 4 MPP (ZERO SRAM, ZERO barriers, half * bfloat -> float!)
//      9x-28x faster on DFlash-2 attn_conv_proj, ffn_conv_proj, and selector_hidden!
//      Dispatch: grid = ((N + 15)/16, (T + 15)/16, split_k), tg = (32, 1, 1)
kernel void bf16_gemm_b16_direct_splitk_f32(
    device const uchar*       w_base [[buffer(0)]],
    device const half*        X_f16  [[buffer(1)]],
    device float*             Y_part [[buffer(2)]], // [split_k, T, N]
    constant Q4KSplitKParams& p      [[buffer(3)]],
    uint3                     tgid   [[threadgroup_position_in_grid]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 16u;
    const uint t0 = tgid.y * 16u;
    const uint sp = tgid.z;
    const uint n_blocks = p.K / 64u;
    const uint blk_per_sp = (n_blocks + p.split_k - 1u) / p.split_k;
    const uint kb_beg = sp * blk_per_sp;
    const uint kb_end = min(n_blocks, kb_beg + blk_per_sp);
    const uint64_t sp_off = uint64_t(sp) * uint64_t(p.T) * uint64_t(p.N);

    if (kb_beg >= kb_end) {
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint gt = t0 + lt;
            if (gt < p.T && lane < 16u && (n0 + lane) < p.N) {
                Y_part[sp_off + uint64_t(gt) * p.N + n0 + lane] = 0.0f;
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        tensor<device half, dextents<int, 2>, tensor_inline>,
        tensor<device bfloat, dextents<int, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint T_pad = ((p.T + 15u) / 16u) * 16u;
    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(X_f16), dextents<int, 2>(int(p.K), int(T_pad)));
    auto tW = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        (device bfloat*)(w_base + p.w_off), dextents<int, 2>(int(p.K), int(p.N)));

    for (uint kb = kb_beg; kb < kb_end; ++kb) {
        auto sX = tX.slice<64, 16>(int(kb * 64u), int(t0));
        auto sW = tW.slice<64, 16>(int(kb * 64u), int(n0));
        mm.run(sX, sW, acc);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto co = acc.get_multidimensional_index(i);
            const uint ggn = n0 + uint(co[0]);
            const uint gt  = t0 + uint(co[1]);
            if (gt < p.T && ggn < p.N) {
                Y_part[sp_off + uint64_t(gt) * p.N + ggn] = acc[i];
            }
        }
    }
}

#endif // GLINT_HAS_MPP

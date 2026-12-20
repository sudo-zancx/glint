#include <metal_stdlib>
using namespace metal;

#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// glint :: Fused QK-Norm + RoPE (NORM & NEOX) + Apple Metal 4 MPP GQA-16
//          FlashAttention-2 + Zero-Barrier 4-Way SIMD Split-K FA2 +
//          Sigmoid Attention Output Gate (Muse Glimmer 1.5 & DFlash-2)
// ============================================================================

struct AttnParams {
    uint64_t k_cache_off;  // byte offset of layer K cache (FP16)
    uint64_t v_cache_off;  // byte offset of layer V cache (FP16)
    uint64_t q_norm_off;   // byte offset of attn_q_norm [head_dim] F32
    uint64_t k_norm_off;   // byte offset of attn_k_norm [head_dim] F32
    uint32_t T;            // query tokens in current step (1, 16, or prefill chunk)
    uint32_t pos0;         // sequence position of query token 0
    uint32_t n_head;       // 32 (or 0 for K/V-only DFlash-2 injection)
    uint32_t n_head_kv;    // 2 (target) or 8 (DFlash-2)
    uint32_t head_dim;     // 128
    uint32_t kv_cap;       // ring buffer capacity for SWA (power-of-2: 4096), max_ctx for Global
    uint32_t swa_window;   // 2048 if SWA, 0 if Global
    uint32_t is_causal;    // 1 for target Muse Glimmer, 0 for DFlash-2 bidirectional block
    uint32_t rope_type;    // 0 = NORM (SWA Muse Glimmer), 1 = NEOX (DFlash-2), 2 = NoPE (Global Muse Glimmer)
    uint32_t num_splits;   // Split-K partitions (1 for short ctx / SWA, 16 for long Global)
    float    rope_base;    // 500000.0
    float    rms_eps;      // 1e-5
    float    kq_scale;     // 1 / sqrt(128)
};

inline uint swa_slot(uint pos, uint swa_window, uint kv_cap) {
    if (swa_window == 0u) return pos;
    return ((kv_cap & (kv_cap - 1u)) == 0u) ? (pos & (kv_cap - 1u)) : (pos % kv_cap);
}

// ----------------------------------------------------------------------------
// 1. Fused QK-RMSNorm + RoPE (NORM or NEOX) + FP16 KV Cache Ring Write
//    Dispatch: grid = (n_head + n_head_kv, T, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void qk_norm_rope_write_kv_f32(
    device float*        Q         [[buffer(0)]],
    device const float*  K_in      [[buffer(1)]],
    device const float*  V_in      [[buffer(2)]],
    device uchar*        kv_base   [[buffer(3)]],
    device const uchar*  w_base    [[buffer(4)]],
    constant AttnParams& p         [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 tid       [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || tid >= p.head_dim) return;

    const uint pos = p.pos0 + t;
    const uint half_d = p.head_dim >> 1u;

    if (h < p.n_head) {
        device float* qh = Q + uint64_t(t) * (p.n_head * p.head_dim) + h * p.head_dim;
        device const float* qw = (device const float*)(w_base + p.q_norm_off);

        float v = qh[tid];
        float ss = simd_sum(v * v);
        threadgroup float sg[4];
        if ((tid & 31u) == 0u) sg[tid >> 5u] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 4u) ? sg[tid] : 0.0f;
        tot = simd_sum(tot);
        threadgroup float inv_rms;
        if (tid == 0u) inv_rms = rsqrt(tot / float(p.head_dim) + p.rms_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float buf[128];
        buf[tid] = v * inv_rms * qw[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p.rope_type == 2u) {
            // NoPE (Muse Glimmer 1.5 global attention layers skip RoPE)
            qh[tid] = buf[tid];
        } else if (tid < half_d) {
            float freq = pow(p.rope_base, -2.0f * float(tid) / float(p.head_dim));
            float ang  = float(pos) * freq;
            float c = cos(ang), s = sin(ang);
            if (p.rope_type == 0u) {
                // LLAMA_ROPE_TYPE_NORM: consecutive pairs [2*i, 2*i+1] (Muse Glimmer 1.5 SWA)
                float x0 = buf[2u * tid];
                float x1 = buf[2u * tid + 1u];
                qh[2u * tid]      = x0 * c - x1 * s;
                qh[2u * tid + 1u] = x0 * s + x1 * c;
            } else {
                // LLAMA_ROPE_TYPE_NEOX: split-half pairs [i, i + head_dim/2] (DFlash-2)
                float x0 = buf[tid];
                float x1 = buf[tid + half_d];
                qh[tid]          = x0 * c - x1 * s;
                qh[tid + half_d] = x0 * s + x1 * c;
            }
        }
    } else {
        const uint kvh = h - p.n_head;
        if (kvh >= p.n_head_kv) return;
        device const float* kh = K_in + uint64_t(t) * (p.n_head_kv * p.head_dim) + kvh * p.head_dim;
        device const float* vh = V_in + uint64_t(t) * (p.n_head_kv * p.head_dim) + kvh * p.head_dim;
        device const float* kw = (device const float*)(w_base + p.k_norm_off);

        float v = kh[tid];
        float ss = simd_sum(v * v);
        threadgroup float sg[4];
        if ((tid & 31u) == 0u) sg[tid >> 5u] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 4u) ? sg[tid] : 0.0f;
        tot = simd_sum(tot);
        threadgroup float inv_rms;
        if (tid == 0u) inv_rms = rsqrt(tot / float(p.head_dim) + p.rms_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float buf[128];
        buf[tid] = v * inv_rms * kw[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint slot = swa_slot(pos, p.swa_window, p.kv_cap);
        const uint64_t kv_stride = uint64_t(p.n_head_kv) * p.head_dim;
        device half* k_dst = (device half*)(kv_base + p.k_cache_off) + uint64_t(slot) * kv_stride + kvh * p.head_dim;
        device half* v_dst = (device half*)(kv_base + p.v_cache_off) + uint64_t(slot) * kv_stride + kvh * p.head_dim;

        if (p.rope_type == 2u) {
            // NoPE (Muse Glimmer 1.5 global attention layers skip RoPE)
            k_dst[tid] = half(buf[tid]);
        } else if (tid < half_d) {
            float freq = pow(p.rope_base, -2.0f * float(tid) / float(p.head_dim));
            float ang  = float(pos) * freq;
            float c = cos(ang), s = sin(ang);
            if (p.rope_type == 0u) {
                float x0 = buf[2u * tid];
                float x1 = buf[2u * tid + 1u];
                k_dst[2u * tid]      = half(x0 * c - x1 * s);
                k_dst[2u * tid + 1u] = half(x0 * s + x1 * c);
            } else {
                float x0 = buf[tid];
                float x1 = buf[tid + half_d];
                k_dst[tid]          = half(x0 * c - x1 * s);
                k_dst[tid + half_d] = half(x0 * s + x1 * c);
            }
        }
        v_dst[tid] = half(vh[tid]);
    }
}

// ----------------------------------------------------------------------------
// 2. Zero-Barrier 4-Simdgroup Vectorized FlashAttention-2 (head_dim = 128)
//    Each simdgroup (32 lanes x float4 = 128 dims) computes full Q.K dot in
//    ONE simd_sum with ZERO threadgroup_barrier inside the KV loop!
//    4 simdgroups process 4 KV positions in parallel, then merge once at exit.
//    Dispatch: grid = (n_head, T, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
inline void store_attn_vec4(device float* dst, uint64_t off, float4 v) {
    *(device float4*)(dst + off) = v;
}

inline void store_attn_vec4(device half* dst, uint64_t off, float4 v) {
    *(device half4*)(dst + off) = half4(v);
}

template <typename OutT>
inline void flash_attn_core_128(
    device const float*  Q,
    device const uchar*  kv_base,
    device const float*  Gate,
    device OutT*         Out,
    constant AttnParams& p,
    uint32_t             has_gate,
    uint2                tgid,
    uint                 sgid,
    uint                 lane,
    threadgroup float*   tg_m,
    threadgroup float*   tg_l,
    threadgroup float4*  tg_o)
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head || t >= p.T) return;

    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kvh   = h / gqa_ratio;
    const uint q_pos = p.pos0 + t;

    const uint kv_end   = p.is_causal ? (q_pos + 1u) : (p.pos0 + p.T);
    const uint kv_start = (p.swa_window > 0u && kv_end > p.swa_window) ? (kv_end - p.swa_window) : 0u;

    const uint64_t q_off = uint64_t(t) * (p.n_head * 128u) + h * 128u;
    const float4 q4 = *(device const float4*)(Q + q_off + lane * 4u) * p.kq_scale;

    const uint64_t kv_stride = uint64_t(p.n_head_kv) * 128u;
    device const half* K_cache = (device const half*)(kv_base + p.k_cache_off);
    device const half* V_cache = (device const half*)(kv_base + p.v_cache_off);

    float  m_sg = -INFINITY;
    float  l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    for (uint k_pos = kv_start + sgid; k_pos < kv_end; k_pos += 4u) {
        const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
        const uint64_t off = uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u;

        const float4 k4 = float4(*(device const half4*)(K_cache + off));
        const float  sc = simd_sum(dot(q4, k4));
        const float4 v4 = float4(*(device const half4*)(V_cache + off));

        const float m_new = max(m_sg, sc);
        const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        const float beta  = exp(sc - m_new);

        o_sg = fma(o_sg, float4(alpha), float4(beta) * v4);
        l_sg = fma(l_sg, alpha, beta);
        m_sg = m_new;
    }

    // Merge 4 simdgroups via tiny 2 KiB threadgroup scratch
    if (lane == 0u) {
        tg_m[sgid] = m_sg;
        tg_l[sgid] = l_sg;
    }
    tg_o[sgid * 32u + lane] = o_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float l_all = 0.0f;
        float4 o_all = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - m_all);
                l_all = fma(w, tg_l[s], l_all);
                o_all = fma(float4(w), tg_o[s * 32u + lane], o_all);
            }
        }
        float4 res = (l_all > 0.0f) ? (o_all / l_all) : float4(0.0f);
        if (has_gate != 0u) {
            const float4 g4 = *(device const float4*)(Gate + q_off + lane * 4u);
            const float4 sig = float4(1.0f) / (float4(1.0f) + exp(-g4));
            res *= sig;
        }
        store_attn_vec4(Out, q_off + lane * 4u, res);
    }
}

kernel void flash_attn_gated_gqa_f32(
    device const float*  Q         [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device const float*  Gate      [[buffer(2)]],
    device float*        Out       [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant uint32_t&   has_gate  [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 sgid      [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float4 tg_o[4 * 32];
    flash_attn_core_128<float>(Q, kv_base, Gate, Out, p, has_gate, tgid, sgid, lane, tg_m, tg_l, tg_o);
}

kernel void flash_attn_gated_gqa_f16(
    device const float*  Q         [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device const float*  Gate      [[buffer(2)]],
    device half*         Out       [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant uint32_t&   has_gate  [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 sgid      [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float4 tg_o[4 * 32];
    flash_attn_core_128<half>(Q, kv_base, Gate, Out, p, has_gate, tgid, sgid, lane, tg_m, tg_l, tg_o);
}

// ----------------------------------------------------------------------------
// 3. Split-K FlashAttention-2 for Long Global Contexts (4k - 131k tokens)
//    Stage 1: grid = (n_head, T, num_splits), threadgroup = (128, 1, 1)
//    Stage 2: grid = (n_head, T, 1),          threadgroup = (32, 1, 1)
//    Saturates all 40 M5 Max GPU cores even at T=1 or T=16!
// ----------------------------------------------------------------------------
kernel void flash_attn_splitk_part_f32(
    device const float*  Q         [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device float*        Part_O    [[buffer(2)]], // [T, n_head, num_splits, 128]
    device float*        Part_ML   [[buffer(3)]], // [T, n_head, num_splits, 2] (m, l)
    constant AttnParams& p         [[buffer(4)]],
    uint3                tgid      [[threadgroup_position_in_grid]],
    uint                 sgid      [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint h  = tgid.x;
    const uint t  = tgid.y;
    const uint sp = tgid.z;
    if (h >= p.n_head || t >= p.T || sp >= p.num_splits) return;

    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kvh   = h / gqa_ratio;
    const uint q_pos = p.pos0 + t;

    const uint kv_end   = p.is_causal ? (q_pos + 1u) : (p.pos0 + p.T);
    const uint kv_start = (p.swa_window > 0u && kv_end > p.swa_window) ? (kv_end - p.swa_window) : 0u;
    const uint kv_total = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;

    const uint chunk = (kv_total + p.num_splits - 1u) / p.num_splits;
    const uint sp_beg = kv_start + sp * chunk;
    const uint sp_end = min(kv_end, sp_beg + chunk);

    const uint64_t q_off = uint64_t(t) * (p.n_head * 128u) + h * 128u;
    const float4 q4 = *(device const float4*)(Q + q_off + lane * 4u) * p.kq_scale;

    const uint64_t kv_stride = uint64_t(p.n_head_kv) * 128u;
    device const half* K_cache = (device const half*)(kv_base + p.k_cache_off);
    device const half* V_cache = (device const half*)(kv_base + p.v_cache_off);

    float  m_sg = -INFINITY;
    float  l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    for (uint k_pos = sp_beg + sgid; k_pos < sp_end; k_pos += 4u) {
        const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
        const uint64_t off = uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u;

        const float4 k4 = float4(*(device const half4*)(K_cache + off));
        const float  sc = simd_sum(dot(q4, k4));
        const float4 v4 = float4(*(device const half4*)(V_cache + off));

        const float m_new = max(m_sg, sc);
        const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        const float beta  = exp(sc - m_new);

        o_sg = fma(o_sg, float4(alpha), float4(beta) * v4);
        l_sg = fma(l_sg, alpha, beta);
        m_sg = m_new;
    }

    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float4 tg_o[4 * 32];

    if (lane == 0u) {
        tg_m[sgid] = m_sg;
        tg_l[sgid] = l_sg;
    }
    tg_o[sgid * 32u + lane] = o_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float l_all = 0.0f;
        float4 o_all = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - m_all);
                l_all = fma(w, tg_l[s], l_all);
                o_all = fma(float4(w), tg_o[s * 32u + lane], o_all);
            }
        }
        const uint64_t idx = (uint64_t(t) * p.n_head + h) * p.num_splits + sp;
        *(device float4*)(Part_O + idx * 128u + lane * 4u) = o_all;
        if (lane == 0u) {
            Part_ML[idx * 2u + 0u] = m_all;
            Part_ML[idx * 2u + 1u] = l_all;
        }
    }
}

kernel void flash_attn_splitk_reduce_f16(
    device const float*  Part_O    [[buffer(0)]],
    device const float*  Part_ML   [[buffer(1)]],
    device const float*  Gate      [[buffer(2)]],
    device half*         Out       [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant uint32_t&   has_gate  [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head || t >= p.T) return;

    const uint64_t base_idx = (uint64_t(t) * p.n_head + h) * p.num_splits;

    float m_all = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        if (Part_ML[(base_idx + sp) * 2u + 1u] > 0.0f) {
            m_all = max(m_all, Part_ML[(base_idx + sp) * 2u + 0u]);
        }
    }

    float  l_all = 0.0f;
    float4 o_all = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float l_sp = Part_ML[(base_idx + sp) * 2u + 1u];
        if (l_sp > 0.0f) {
            const float m_sp = Part_ML[(base_idx + sp) * 2u + 0u];
            const float w = exp(m_sp - m_all);
            l_all = fma(w, l_sp, l_all);
            o_all = fma(float4(w), *(device const float4*)(Part_O + (base_idx + sp) * 128u + lane * 4u), o_all);
        }
    }

    const uint64_t q_off = uint64_t(t) * (p.n_head * 128u) + h * 128u;
    float4 res = (l_all > 0.0f) ? (o_all / l_all) : float4(0.0f);
    if (has_gate != 0u) {
        const float4 g4 = *(device const float4*)(Gate + q_off + lane * 4u);
        const float4 sig = float4(1.0f) / (float4(1.0f) + exp(-g4));
        res *= sig;
    }
    *(device half4*)(Out + q_off + lane * 4u) = half4(res);
}

// ----------------------------------------------------------------------------
// 4. Apple Metal 4 MPP GQA-16 FlashAttention-2 (head_dim = 128, 16 Q : 1 KV)
//    Processes ALL 16 GQA query heads of token `t` together against shared
//    32-token K/V tiles in 15.25 KiB SRAM using M5 Neural Accelerators:
//      - 16x reduction in KV DRAM traffic vs per-head FlashAttention-2!
//      - S[16x32] = Q[16x128] @ K[32x128]^T on MPP matmul2d
//      - O[16x128] += P[16x32] @ V[32x128] on MPP matmul2d
//    Dispatch: grid = (n_head_kv, T, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
#if defined(GLINT_HAS_MPP) && GLINT_HAS_MPP

kernel void flash_attn_gqa16_mpp_f16(
    device const float*  Q         [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device const float*  Gate      [[buffer(2)]],
    device half*         Out       [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant uint32_t&   has_gate  [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 sgid      [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint kvh = tgid.x;
    const uint t   = tgid.y;
    if (kvh >= p.n_head_kv || t >= p.T) return;

    const uint q_pos    = p.pos0 + t;
    const uint kv_end   = p.is_causal ? (q_pos + 1u) : (p.pos0 + p.T);
    const uint kv_start = (p.swa_window > 0u && kv_end > p.swa_window) ? (kv_end - p.swa_window) : 0u;

    threadgroup half  Qs[16u * 128u];  // 4 KiB
    threadgroup half  KVs[32u * 128u]; // 8 KiB (reused for K then V)
    threadgroup float Ss[16u * 32u];   // 2 KiB
    threadgroup half  Ps[16u * 32u];   // 1 KiB
    threadgroup float tg_alpha[16];
    threadgroup float tg_inv_l[16];

    const uint64_t q_base = uint64_t(t) * (p.n_head * 128u) + uint64_t(kvh * 16u) * 128u;

    // 1. Load all 16 GQA query heads (pre-scaled by kq_scale) into 4 KiB SRAM
    #pragma clang loop unroll(full)
    for (uint r = sgid; r < 16u; r += 4u) {
        const float4 q4 = *(device const float4*)(Q + q_base + uint64_t(r) * 128u + lane * 4u) * p.kq_scale;
        *(threadgroup half4*)(Qs + r * 128u + lane * 4u) = half4(q4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto tQ  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Qs,  dextents<int, 2>(128, 16));
    auto tKV = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(KVs, dextents<int, 2>(128, 32));
    auto tP  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Ps,  dextents<int, 2>(32, 16));

    auto sQ0 = tQ.slice<64, 16>(0, 0);
    auto sQ1 = tQ.slice<64, 16>(64, 0);
    auto sK0 = tKV.slice<64, 32>(0, 0);
    auto sK1 = tKV.slice<64, 32>(64, 0);

    auto acc_o0 = mm_pv.template get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        decltype(sK0), float>();
    auto acc_o1 = mm_pv.template get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        decltype(sK1), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) acc_o0[i] = 0.0f;
        if (acc_o1.is_valid_element(i)) acc_o1[i] = 0.0f;
    }

    float m_row[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_row[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const uint64_t kv_stride = uint64_t(p.n_head_kv) * 128u;
    device const half* K_cache = (device const half*)(kv_base + p.k_cache_off);
    device const half* V_cache = (device const half*)(kv_base + p.v_cache_off);

    for (uint k0 = kv_start; k0 < kv_end; k0 += 32u) {
        // 2a. Load K tile [32 x 128] into KVs
        #pragma clang loop unroll(full)
        for (uint r = sgid; r < 32u; r += 4u) {
            const uint k_pos = k0 + r;
            half4 k4 = half4(0.0h);
            if (k_pos < kv_end) {
                const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
                k4 = *(device const half4*)(K_cache + uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u);
            }
            *(threadgroup half4*)(KVs + r * 128u + lane * 4u) = k4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. S[16 x 32] = Q[16 x 128] @ K[32 x 128]^T on M5 Neural Accelerators
        auto acc_s = mm_qk.template get_destination_cooperative_tensor<
            decltype(sQ0), decltype(sK0), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) acc_s[i] = 0.0f;
        }
        mm_qk.run(sQ0, sK0, acc_s);
        mm_qk.run(sQ1, sK1, acc_s);

        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) {
                auto coord = acc_s.get_multidimensional_index(i);
                Ss[uint(coord[1]) * 32u + uint(coord[0])] = acc_s[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Load V tile [32 x 128] into KVs (reusing dead K SRAM!)
        #pragma clang loop unroll(full)
        for (uint r = sgid; r < 32u; r += 4u) {
            const uint k_pos = k0 + r;
            half4 v4 = half4(0.0h);
            if (k_pos < kv_end) {
                const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
                v4 = *(device const half4*)(V_cache + uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u);
            }
            *(threadgroup half4*)(KVs + r * 128u + lane * 4u) = v4;
        }

        // 2d. Online softmax across all 16 GQA rows (4 rows/simdgroup, 1 lane/key!)
        const bool valid_k = (k0 + lane) < kv_end;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint m = sgid * 4u + r;
            const float sc = valid_k ? Ss[m * 32u + lane] : -INFINITY;
            const float rmax = simd_max(sc);
            const float m_new = max(m_row[r], rmax);
            const float alpha = (l_row[r] > 0.0f) ? exp(m_row[r] - m_new) : 0.0f;
            const float pv = valid_k ? exp(sc - m_new) : 0.0f;
            const float rsum = simd_sum(pv);
            l_row[r] = fma(l_row[r], alpha, rsum);
            m_row[r] = m_new;
            Ps[m * 32u + lane] = half(pv);
            if (lane == 0u) tg_alpha[m] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. Rescale running O accumulators in registers + MPP P[16x32] @ V[32x128]
        if (k0 > kv_start) {
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
                if (acc_o0.is_valid_element(i)) {
                    const float a = tg_alpha[uint(acc_o0.get_multidimensional_index(i)[1])];
                    acc_o0[i] *= a;
                    acc_o1[i] *= a;
                }
            }
        }
        mm_pv.run(tP, sK0, acc_o0);
        mm_pv.run(tP, sK1, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final normalization + fused sigmoid output gate -> FP16
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint m = sgid * 4u + r;
            tg_inv_l[m] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) {
            auto coord = acc_o0.get_multidimensional_index(i);
            const uint d0 = uint(coord[0]);
            const uint m  = uint(coord[1]);
            const uint64_t idx0 = q_base + uint64_t(m) * 128u + d0;
            const uint64_t idx1 = idx0 + 64u;
            float v0 = acc_o0[i] * tg_inv_l[m];
            float v1 = acc_o1[i] * tg_inv_l[m];
            if (has_gate != 0u) {
                const float g0 = Gate[idx0];
                const float g1 = Gate[idx1];
                v0 *= 1.0f / (1.0f + exp(-g0));
                v1 *= 1.0f / (1.0f + exp(-g1));
            }
            Out[idx0] = half(v0);
            Out[idx1] = half(v1);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Split-K Apple Metal 4 MPP GQA-16 FlashAttention-2 (Long Global Decode)
//    Stage 1: grid = (n_head_kv, T, num_splits), threadgroup = (128, 1, 1)
//    Stage 2: existing flash_attn_splitk_reduce_f16 merges partitions!
//    16x less KV DRAM bandwidth at 19k-131k context for T=1..16!
// ----------------------------------------------------------------------------
kernel void flash_attn_gqa16_mpp_splitk_part_f32(
    device const float*  Q         [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device float*        Part_O    [[buffer(2)]], // [T, n_head, num_splits, 128]
    device float*        Part_ML   [[buffer(3)]], // [T, n_head, num_splits, 2]
    constant AttnParams& p         [[buffer(4)]],
    uint3                tgid      [[threadgroup_position_in_grid]],
    uint                 sgid      [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint kvh = tgid.x;
    const uint t   = tgid.y;
    const uint sp  = tgid.z;
    if (kvh >= p.n_head_kv || t >= p.T || sp >= p.num_splits) return;

    const uint q_pos    = p.pos0 + t;
    const uint kv_end   = p.is_causal ? (q_pos + 1u) : (p.pos0 + p.T);
    const uint kv_start = (p.swa_window > 0u && kv_end > p.swa_window) ? (kv_end - p.swa_window) : 0u;
    const uint kv_total = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;

    const uint chunk  = (kv_total + p.num_splits - 1u) / p.num_splits;
    const uint sp_beg = kv_start + sp * chunk;
    const uint sp_end = min(kv_end, sp_beg + chunk);

    if (sp_beg >= sp_end) {
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const uint h = kvh * 16u + sgid * 4u + r;
                const uint64_t idx = (uint64_t(t) * p.n_head + h) * p.num_splits + sp;
                Part_ML[idx * 2u + 0u] = -INFINITY;
                Part_ML[idx * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    threadgroup half  Qs[16u * 128u];
    threadgroup half  KVs[32u * 128u];
    threadgroup float Ss[16u * 32u];
    threadgroup half  Ps[16u * 32u];
    threadgroup float tg_alpha[16];

    const uint64_t q_base = uint64_t(t) * (p.n_head * 128u) + uint64_t(kvh * 16u) * 128u;
    #pragma clang loop unroll(full)
    for (uint r = sgid; r < 16u; r += 4u) {
        const float4 q4 = *(device const float4*)(Q + q_base + uint64_t(r) * 128u + lane * 4u) * p.kq_scale;
        *(threadgroup half4*)(Qs + r * 128u + lane * 4u) = half4(q4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto tQ  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Qs,  dextents<int, 2>(128, 16));
    auto tKV = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(KVs, dextents<int, 2>(128, 32));
    auto tP  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Ps,  dextents<int, 2>(32, 16));

    auto sQ0 = tQ.slice<64, 16>(0, 0);
    auto sQ1 = tQ.slice<64, 16>(64, 0);
    auto sK0 = tKV.slice<64, 32>(0, 0);
    auto sK1 = tKV.slice<64, 32>(64, 0);

    auto acc_o0 = mm_pv.template get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        decltype(sK0), float>();
    auto acc_o1 = mm_pv.template get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        decltype(sK1), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) acc_o0[i] = 0.0f;
        if (acc_o1.is_valid_element(i)) acc_o1[i] = 0.0f;
    }

    float m_row[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_row[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const uint64_t kv_stride = uint64_t(p.n_head_kv) * 128u;
    device const half* K_cache = (device const half*)(kv_base + p.k_cache_off);
    device const half* V_cache = (device const half*)(kv_base + p.v_cache_off);

    for (uint k0 = sp_beg; k0 < sp_end; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint r = sgid; r < 32u; r += 4u) {
            const uint k_pos = k0 + r;
            half4 k4 = half4(0.0h);
            if (k_pos < sp_end) {
                const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
                k4 = *(device const half4*)(K_cache + uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u);
            }
            *(threadgroup half4*)(KVs + r * 128u + lane * 4u) = k4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc_s = mm_qk.template get_destination_cooperative_tensor<
            decltype(sQ0), decltype(sK0), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) acc_s[i] = 0.0f;
        }
        mm_qk.run(sQ0, sK0, acc_s);
        mm_qk.run(sQ1, sK1, acc_s);

        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) {
                auto coord = acc_s.get_multidimensional_index(i);
                Ss[uint(coord[1]) * 32u + uint(coord[0])] = acc_s[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = sgid; r < 32u; r += 4u) {
            const uint k_pos = k0 + r;
            half4 v4 = half4(0.0h);
            if (k_pos < sp_end) {
                const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
                v4 = *(device const half4*)(V_cache + uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u);
            }
            *(threadgroup half4*)(KVs + r * 128u + lane * 4u) = v4;
        }

        const bool valid_k = (k0 + lane) < sp_end;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint m = sgid * 4u + r;
            const float sc = valid_k ? Ss[m * 32u + lane] : -INFINITY;
            const float rmax = simd_max(sc);
            const float m_new = max(m_row[r], rmax);
            const float alpha = (l_row[r] > 0.0f) ? exp(m_row[r] - m_new) : 0.0f;
            const float pv = valid_k ? exp(sc - m_new) : 0.0f;
            const float rsum = simd_sum(pv);
            l_row[r] = fma(l_row[r], alpha, rsum);
            m_row[r] = m_new;
            Ps[m * 32u + lane] = half(pv);
            if (lane == 0u) tg_alpha[m] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > sp_beg) {
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
                if (acc_o0.is_valid_element(i)) {
                    const float a = tg_alpha[uint(acc_o0.get_multidimensional_index(i)[1])];
                    acc_o0[i] *= a;
                    acc_o1[i] *= a;
                }
            }
        }
        mm_pv.run(tP, sK0, acc_o0);
        mm_pv.run(tP, sK1, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store unnormalized partial O and (m, l) for flash_attn_splitk_reduce_f16
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) {
            auto coord = acc_o0.get_multidimensional_index(i);
            const uint d0 = uint(coord[0]);
            const uint h  = kvh * 16u + uint(coord[1]);
            const uint64_t idx = (uint64_t(t) * p.n_head + h) * p.num_splits + sp;
            Part_O[idx * 128u + d0]       = acc_o0[i];
            Part_O[idx * 128u + d0 + 64u] = acc_o1[i];
        }
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint h = kvh * 16u + sgid * 4u + r;
            const uint64_t idx = (uint64_t(t) * p.n_head + h) * p.num_splits + sp;
            Part_ML[idx * 2u + 0u] = m_row[r];
            Part_ML[idx * 2u + 1u] = l_row[r];
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Pack Q [T, n_head_kv, 16, 128] F32 -> Contiguous [n_head_kv, T_pad4, 16, 128] FP16
//    Pre-scaled by kq_scale so flash_attn_prefill_gqa16_q4_mpp_f16 streams Q[64x128]
//    directly from L1 with ZERO Q SRAM!
//    Dispatch: grid = (n_head, T_pad4, 1), threadgroup = (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void pack_q_gqa16_f16(
    device const float*  Q      [[buffer(0)]],
    device half*         Q_f16  [[buffer(1)]],
    constant AttnParams& p      [[buffer(2)]],
    uint2                tgid   [[threadgroup_position_in_grid]],
    uint                 lane   [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint T_pad4 = ((p.T + 3u) / 4u) * 4u;
    if (h >= p.n_head || t >= T_pad4) return;

    const uint kvh = h >> 4u;
    const uint lh  = h & 15u;
    const uint64_t dst_off = ((uint64_t(kvh) * T_pad4 + t) * 16u + lh) * 128u + lane * 4u;
    if (t < p.T) {
        const uint64_t src_off = (uint64_t(t) * p.n_head + h) * 128u + lane * 4u;
        *(device half4*)(Q_f16 + dst_off) = half4(*(device const float4*)(Q + src_off) * p.kq_scale);
    } else {
        *(device half4*)(Q_f16 + dst_off) = half4(0.0h);
    }
}

// ----------------------------------------------------------------------------
// 7. Apple Metal 4 MPP High-Throughput Prefill FlashAttention-2 (Bq=4 x 16 GQA = M=64!)
//    Streams Q[64x128] directly from L1-cached device half (0 KiB Q SRAM!),
//    shares KVs[32x128] (8 KiB) across ALL 64 queries (4 tokens x 16 GQA heads) ->
//    64x KV DRAM bandwidth reduction + full 64x32 / 64x64 M5 Neural Accelerator rate!
//    Dispatch: grid = (n_head_kv, (T + 3)/4, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void flash_attn_prefill_gqa16_q4_mpp_f16(
    device const half*   Q_f16     [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device const float*  Gate      [[buffer(2)]],
    device half*         Out       [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant uint32_t&   has_gate  [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 sgid      [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint kvh = tgid.x;
    const uint t0  = tgid.y * 4u;
    if (kvh >= p.n_head_kv || t0 >= p.T) return;

    const uint T_pad4     = ((p.T + 3u) / 4u) * 4u;
    const uint t_end      = min(t0 + 4u, p.T);
    const uint q_pos_min  = p.pos0 + t0;
    const uint q_pos_max  = p.pos0 + (t_end - 1u);
    const uint kv_end_max = p.is_causal ? (q_pos_max + 1u) : (p.pos0 + p.T);
    const uint kv_start_min = (p.swa_window > 0u && (q_pos_min + 1u) > p.swa_window)
                            ? ((q_pos_min + 1u) - p.swa_window) : 0u;

    threadgroup half  KVs[32u * 128u]; // 8 KiB (reused for K then V)
    threadgroup float Ss[64u * 32u];   // 8 KiB
    threadgroup half  Ps[64u * 32u];   // 4 KiB
    threadgroup float tg_alpha[64];
    threadgroup float tg_inv_l[64];

    device half* Q_kvh = const_cast<device half*>(Q_f16 + uint64_t(kvh) * (uint64_t(T_pad4) * 16u * 128u));
    auto tQ  = tensor<device half,      dextents<int, 2>, tensor_inline>(Q_kvh, dextents<int, 2>(128, int(T_pad4 * 16u)));
    auto tKV = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(KVs,   dextents<int, 2>(128, 32));
    auto tP  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Ps,    dextents<int, 2>(32, 64));

    auto sQ0 = tQ.slice<64, 64>(0,  int(t0 * 16u));
    auto sQ1 = tQ.slice<64, 64>(64, int(t0 * 16u));
    auto sK0 = tKV.slice<64, 32>(0,  0);
    auto sK1 = tKV.slice<64, 32>(64, 0);

    constexpr auto desc_qk = matmul2d_descriptor(64, 32, 64, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(64, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto acc_o0 = mm_pv.template get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        decltype(sK0), float>();
    auto acc_o1 = mm_pv.template get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        decltype(sK1), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) acc_o0[i] = 0.0f;
        if (acc_o1.is_valid_element(i)) acc_o1[i] = 0.0f;
    }

    // Each simdgroup owns 16 rows (conveniently = ALL 16 GQA heads of token t0 + sgid!)
    float m_row[16];
    float l_row[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) { m_row[r] = -INFINITY; l_row[r] = 0.0f; }

    const uint my_gt      = t0 + sgid;
    const uint my_q_pos   = p.pos0 + my_gt;
    const uint my_kv_end  = p.is_causal ? (my_q_pos + 1u) : (p.pos0 + p.T);
    const uint my_kv_beg  = (p.swa_window > 0u && my_kv_end > p.swa_window) ? (my_kv_end - p.swa_window) : 0u;
    const bool my_t_valid = (my_gt < p.T);

    const uint64_t kv_stride = uint64_t(p.n_head_kv) * 128u;
    device const half* K_cache = (device const half*)(kv_base + p.k_cache_off);
    device const half* V_cache = (device const half*)(kv_base + p.v_cache_off);

    for (uint k0 = kv_start_min; k0 < kv_end_max; k0 += 32u) {
        // 1. Load K tile [32 x 128] into 8 KiB SRAM
        #pragma clang loop unroll(full)
        for (uint r = sgid; r < 32u; r += 4u) {
            const uint k_pos = k0 + r;
            half4 k4 = half4(0.0h);
            if (k_pos < kv_end_max) {
                const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
                k4 = *(device const half4*)(K_cache + uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u);
            }
            *(threadgroup half4*)(KVs + r * 128u + lane * 4u) = k4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[64 x 32] = Q[64 x 128] @ K[32 x 128]^T at full 64x32 M5 MPP throughput!
        auto acc_s = mm_qk.template get_destination_cooperative_tensor<
            decltype(sQ0), decltype(sK0), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) acc_s[i] = 0.0f;
        }
        mm_qk.run(sQ0, sK0, acc_s);
        mm_qk.run(sQ1, sK1, acc_s);

        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) {
                auto co = acc_s.get_multidimensional_index(i);
                Ss[uint(co[1]) * 32u + uint(co[0])] = acc_s[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load V tile [32 x 128] into KVs (reusing dead K SRAM!)
        #pragma clang loop unroll(full)
        for (uint r = sgid; r < 32u; r += 4u) {
            const uint k_pos = k0 + r;
            half4 v4 = half4(0.0h);
            if (k_pos < kv_end_max) {
                const uint slot = swa_slot(k_pos, p.swa_window, p.kv_cap);
                v4 = *(device const half4*)(V_cache + uint64_t(slot) * kv_stride + kvh * 128u + lane * 4u);
            }
            *(threadgroup half4*)(KVs + r * 128u + lane * 4u) = v4;
        }

        // 4. Online softmax across 64 rows (simdgroup `sgid` owns all 16 GQA heads of token `t0 + sgid`!)
        const uint k_pos = k0 + lane;
        const bool valid_k = my_t_valid && (k_pos >= my_kv_beg) && (k_pos < my_kv_end);
        const bool any_valid = simd_any(valid_k);

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) {
            const uint m = sgid * 16u + r;
            if (!any_valid) {
                Ps[m * 32u + lane] = half(0.0h);
                if (lane == 0u) tg_alpha[m] = 1.0f;
            } else {
                const float sc = valid_k ? Ss[m * 32u + lane] : -INFINITY;
                const float rmax = simd_max(sc);
                const float m_new = max(m_row[r], rmax);
                const float alpha = (l_row[r] > 0.0f) ? exp(m_row[r] - m_new) : 0.0f;
                const float pv = valid_k ? exp(sc - m_new) : 0.0f;
                const float rsum = simd_sum(pv);
                l_row[r] = fma(l_row[r], alpha, rsum);
                m_row[r] = m_new;
                Ps[m * 32u + lane] = half(pv);
                if (lane == 0u) tg_alpha[m] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale running O + full 64x64 MPP P[64x32] @ V[32x128]!
        if (k0 > kv_start_min) {
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
                if (acc_o0.is_valid_element(i)) {
                    const float a = tg_alpha[uint(acc_o0.get_multidimensional_index(i)[1])];
                    acc_o0[i] *= a;
                    acc_o1[i] *= a;
                }
            }
        }
        mm_pv.run(tP, sK0, acc_o0);
        mm_pv.run(tP, sK1, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Final normalize + sigmoid output gate -> FP16
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) {
            const uint m = sgid * 16u + r;
            tg_inv_l[m] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) {
            auto co = acc_o0.get_multidimensional_index(i);
            const uint d0 = uint(co[0]);
            const uint m  = uint(co[1]);
            const uint gt = t0 + (m >> 4u);
            if (gt < p.T) {
                const uint h = kvh * 16u + (m & 15u);
                const uint64_t idx0 = uint64_t(gt) * (p.n_head * 128u) + uint64_t(h) * 128u + d0;
                const uint64_t idx1 = idx0 + 64u;
                float v0 = acc_o0[i] * tg_inv_l[m];
                float v1 = acc_o1[i] * tg_inv_l[m];
                if (has_gate != 0u) {
                    v0 *= 1.0f / (1.0f + exp(-Gate[idx0]));
                    v1 *= 1.0f / (1.0f + exp(-Gate[idx1]));
                }
                Out[idx0] = half(v0);
                Out[idx1] = half(v1);
            }
        }
    }
}

#endif // GLINT_HAS_MPP

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// glint :: Fused QK-Norm + RoPE (NORM & NEOX) + Zero-Barrier 4-Way SIMD
//          Split-K FlashAttention-2 (16:1 GQA, SWA-2048 or Global) +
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
    uint32_t kv_cap;       // ring buffer capacity for SWA, max_ctx for Global
    uint32_t swa_window;   // 2048 if SWA, 0 if Global
    uint32_t is_causal;    // 1 for target Muse Glimmer, 0 for DFlash-2 bidirectional block
    uint32_t rope_type;    // 0 = NORM (consecutive pairs, Muse Glimmer), 1 = NEOX (split-half, DFlash-2)
    uint32_t num_splits;   // Split-K partitions (1 for short ctx / SWA, 16 for long Global)
    float    rope_base;    // 500000.0
    float    rms_eps;      // 1e-5
    float    kq_scale;     // 1 / sqrt(128)
};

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

        if (tid < half_d) {
            float freq = pow(p.rope_base, -2.0f * float(tid) / float(p.head_dim));
            float ang  = float(pos) * freq;
            float c = cos(ang), s = sin(ang);
            if (p.rope_type == 0u) {
                // LLAMA_ROPE_TYPE_NORM: consecutive pairs [2*i, 2*i+1] (Muse Glimmer 1.5)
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

        const uint slot = (p.swa_window > 0u) ? (pos % p.kv_cap) : pos;
        const uint64_t kv_stride = uint64_t(p.n_head_kv) * p.head_dim;
        device half* k_dst = (device half*)(kv_base + p.k_cache_off) + uint64_t(slot) * kv_stride + kvh * p.head_dim;
        device half* v_dst = (device half*)(kv_base + p.v_cache_off) + uint64_t(slot) * kv_stride + kvh * p.head_dim;

        if (tid < half_d) {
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
        const uint slot = (p.swa_window > 0u) ? (k_pos % p.kv_cap) : k_pos;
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
        const uint slot = (p.swa_window > 0u) ? (k_pos % p.kv_cap) : k_pos;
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

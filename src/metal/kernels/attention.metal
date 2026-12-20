#include <metal_stdlib>
using namespace metal;

// ============================================================================
// glint :: Fused QK-Norm + RoPE + Hybrid SWA-2048/Global 16:1 GQA FlashAttention
//          with Sigmoid Attention Output Gate (Muse Glimmer 1.5 exact math)
// ============================================================================

struct AttnParams {
    uint64_t k_cache_off;  // byte offset of layer K cache (FP16)
    uint64_t v_cache_off;  // byte offset of layer V cache (FP16)
    uint64_t q_norm_off;   // byte offset of attn_q_norm [head_dim] F32
    uint64_t k_norm_off;   // byte offset of attn_k_norm [head_dim] F32
    uint32_t T;            // query tokens in current step (1, 16, or prefill chunk)
    uint32_t pos0;         // sequence position of query token 0
    uint32_t n_head;       // 32
    uint32_t n_head_kv;    // 2 (target) or 8 (DFlash-2)
    uint32_t head_dim;     // 128
    uint32_t kv_cap;       // 2048 for SWA layers, max_ctx for Global layers
    uint32_t swa_window;   // 2048 if SWA, 0 if Global
    uint32_t is_causal;    // 1 for target Muse Glimmer, 0 for DFlash-2 bidirectional block
    float    rope_base;    // 500000.0
    float    rms_eps;      // 1e-5
    float    kq_scale;     // 1 / sqrt(128)
};

// ----------------------------------------------------------------------------
// 1. Fused QK-RMSNorm + RoPE + FP16 KV Cache Ring Write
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
        // Normalize Q head in-place, then apply RoPE (interleaved pair [tid, tid + half_d])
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
            float x0 = buf[tid];
            float x1 = buf[tid + half_d];
            qh[tid]          = x0 * c - x1 * s;
            qh[tid + half_d] = x0 * s + x1 * c;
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
            float x0 = buf[tid];
            float x1 = buf[tid + half_d];
            k_dst[tid]          = half(x0 * c - x1 * s);
            k_dst[tid + half_d] = half(x0 * s + x1 * c);
        }
        v_dst[tid] = half(vh[tid]);
    }
}

// ----------------------------------------------------------------------------
// 2. Online-Softmax FlashAttention-2 (16:1 GQA, SWA-2048 or Global) +
//    Fused Sigmoid Attention Output Gate (out = sigmoid(gate) * sdpa_out)
//    Dispatch: grid = (n_head, T, 1), threadgroup = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void flash_attn_gated_gqa_f32(
    device const float*  Q         [[buffer(0)]],
    device const uchar*  kv_base   [[buffer(1)]],
    device const float*  Gate      [[buffer(2)]], // nullable if has_gate == 0 (pass Q as dummy)
    device float*        Out       [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant uint32_t&   has_gate  [[buffer(5)]],
    uint2                tgid      [[threadgroup_position_in_grid]],
    uint                 tid       [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head || t >= p.T || tid >= p.head_dim) return;

    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kvh = h / gqa_ratio;
    const uint q_pos = p.pos0 + t;

    const uint kv_end   = p.is_causal ? (q_pos + 1u) : (p.pos0 + p.T);
    const uint kv_start = (p.swa_window > 0u && kv_end > p.swa_window) ? (kv_end - p.swa_window) : 0u;

    const uint64_t q_off = uint64_t(t) * (p.n_head * p.head_dim) + h * p.head_dim;
    const float q_val = Q[q_off + tid] * p.kq_scale;

    const uint64_t kv_stride = uint64_t(p.n_head_kv) * p.head_dim;
    device const half* K_cache = (device const half*)(kv_base + p.k_cache_off);
    device const half* V_cache = (device const half*)(kv_base + p.v_cache_off);

    threadgroup float sg_dot[4];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (uint k_pos = kv_start; k_pos < kv_end; ++k_pos) {
        const uint slot = (p.swa_window > 0u) ? (k_pos % p.kv_cap) : k_pos;
        const uint64_t off = uint64_t(slot) * kv_stride + kvh * p.head_dim;

        float prod = q_val * float(K_cache[off + tid]);
        float s_sg = simd_sum(prod);
        if ((tid & 31u) == 0u) sg_dot[tid >> 5u] = s_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = (tid < 4u) ? sg_dot[tid] : 0.0f;
        score = simd_sum(score);
        threadgroup float s_score;
        if (tid == 0u) s_score = score;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sc = s_score;
        const float m_new = max(m_max, sc);
        const float alpha = exp(m_max - m_new);
        const float beta  = exp(sc - m_new);

        o_acc = fma(o_acc, alpha, beta * float(V_cache[off + tid]));
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    if (has_gate != 0u) {
        const float g = Gate[q_off + tid];
        const float sig = 1.0f / (1.0f + exp(-g));
        res *= sig;
    }
    Out[q_off + tid] = res;
}

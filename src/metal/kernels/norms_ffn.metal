#include <metal_stdlib>
using namespace metal;

// ============================================================================
// glint :: Fused RMSNorm (pre 1e-5 / post 1e-8 + residual), SwiGLU, and
//          Muse Glimmer 1.5 Logit Scale + Tanh Softcapping
// ============================================================================

struct NormParams {
    uint64_t w_off;     // byte offset into weight buffer (ignored if has_weight == 0)
    uint32_t T;         // number of rows
    uint32_t D;         // hidden dim (e.g. 6656)
    uint32_t has_weight;
    float    eps;       // 1e-5 for pre-norm, 1e-8 for post-attn / post-FFN norm
};

struct SwiGluParams {
    uint32_t T;
    uint32_t D_ff;      // 19968
};

struct LogitCapParams {
    uint32_t T;
    uint32_t V;         // 202048
    float    scale;     // 0.196116135
    float    softcap;   // 20.0
};

// ----------------------------------------------------------------------------
// 1. RMSNorm (supports both weighted pre-norms and unweighted embedding norm)
//    Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void rms_norm_f32(
    device const float*  X      [[buffer(0)]],
    device const uchar*  w_base [[buffer(1)]],
    device float*        Y      [[buffer(2)]],
    constant NormParams& p      [[buffer(3)]],
    uint                 t      [[threadgroup_position_in_grid]],
    uint                 tid    [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    device const float* xt = X + uint64_t(t) * p.D;
    device float*       yt = Y + uint64_t(t) * p.D;

    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xt[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);

    threadgroup float sg[8];
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tid < 8u) ? sg[tid] : 0.0f;
    tot = simd_sum(tot);
    threadgroup float inv_rms;
    if (tid == 0u) inv_rms = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float s = inv_rms;
    if (p.has_weight) {
        device const float* w = (device const float*)(w_base + p.w_off);
        for (uint i = tid; i < p.D; i += 256u) {
            yt[i] = xt[i] * s * w[i];
        }
    } else {
        for (uint i = tid; i < p.D; i += 256u) {
            yt[i] = xt[i] * s;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused Post-Norm + Residual Add (eliminates 104 global passes per token!)
//    Out = Residual + RMSNorm(X, eps=1e-8) * Weight
//    Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void post_norm_residual_add_f32(
    device const float*  X        [[buffer(0)]],
    device const float*  Residual [[buffer(1)]],
    device const uchar*  w_base   [[buffer(2)]],
    device float*        Out      [[buffer(3)]],
    constant NormParams& p        [[buffer(4)]],
    uint                 t        [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    device const float* xt = X + uint64_t(t) * p.D;
    device const float* rt = Residual + uint64_t(t) * p.D;
    device float*       ot = Out + uint64_t(t) * p.D;
    device const float* w  = (device const float*)(w_base + p.w_off);

    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xt[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);

    threadgroup float sg[8];
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tid < 8u) ? sg[tid] : 0.0f;
    tot = simd_sum(tot);
    threadgroup float inv_rms;
    if (tid == 0u) inv_rms = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float s = inv_rms;
    for (uint i = tid; i < p.D; i += 256u) {
        ot[i] = fma(xt[i] * s, w[i], rt[i]);
    }
}

// ----------------------------------------------------------------------------
// 3. Fused SwiGLU: Out = SiLU(Gate) * Up
//    Dispatch: grid = ((T * D_ff + 255) / 256, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void swiglu_f32(
    device const float*    Gate [[buffer(0)]],
    device const float*    Up   [[buffer(1)]],
    device float*          Out  [[buffer(2)]],
    constant SwiGluParams& p    [[buffer(3)]],
    uint                   gid  [[thread_position_in_grid]])
{
    const uint total = p.T * p.D_ff;
    if (gid >= total) return;
    const float g = Gate[gid];
    const float silu_g = g / (1.0f + exp(-g));
    Out[gid] = silu_g * Up[gid];
}

// ----------------------------------------------------------------------------
// 4. Muse Glimmer 1.5 Final Logit Multiplier + Tanh Softcap
//    y = softcap * tanh((x * scale) / softcap)
//    Dispatch: grid = ((T * V + 255) / 256, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void logit_scale_softcap_f32(
    device float*            Logits [[buffer(0)]],
    constant LogitCapParams& p      [[buffer(1)]],
    uint                     gid    [[thread_position_in_grid]])
{
    const uint total = p.T * p.V;
    if (gid >= total) return;
    float v = Logits[gid] * p.scale;
    if (p.softcap > 0.0f) {
        v = p.softcap * tanh(v / p.softcap);
    }
    Logits[gid] = v;
}

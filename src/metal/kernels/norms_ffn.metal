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

struct CaptureParams {
    uint32_t T;
    uint32_t D;         // 6656
    uint32_t n_slots;   // 5 target layers
    uint32_t slot_idx;  // 0..4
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
// 1b. RMSNorm F32 -> F16 (feeds Metal 4 MPP matmul2d directly, zero cast pass)
//     Dispatch: grid = (T_pad, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void rms_norm_f32_to_f16(
    device const float*  X      [[buffer(0)]],
    device const uchar*  w_base [[buffer(1)]],
    device half*         Y      [[buffer(2)]],
    constant NormParams& p      [[buffer(3)]],
    uint                 t      [[threadgroup_position_in_grid]],
    uint                 tid    [[thread_index_in_threadgroup]])
{
    device half* yt = Y + uint64_t(t) * p.D;
    if (t >= p.T) {
        for (uint i = tid; i < p.D; i += 256u) yt[i] = half(0.0h);
        return;
    }
    device const float* xt = X + uint64_t(t) * p.D;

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
            yt[i] = half(xt[i] * s * w[i]);
        }
    } else {
        for (uint i = tid; i < p.D; i += 256u) {
            yt[i] = half(xt[i] * s);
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
// 3. Fused SwiGLU: Out = SiLU(Gate) * Up (F32 and direct F16 output)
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

kernel void swiglu_f32_to_f16(
    device const float*    Gate [[buffer(0)]],
    device const float*    Up   [[buffer(1)]],
    device half*           Out  [[buffer(2)]],
    constant SwiGluParams& p    [[buffer(3)]],
    uint                   gid  [[thread_position_in_grid]])
{
    const uint total = p.T * p.D_ff;
    if (gid >= total) return;
    const float g = Gate[gid];
    const float silu_g = g / (1.0f + exp(-g));
    Out[gid] = half(silu_g * Up[gid]);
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

// ----------------------------------------------------------------------------
// 5. Simple Residual Add, F32->F16 Cast, and DFlash-2 Target Layer Capture
// ----------------------------------------------------------------------------
kernel void add_residual_f32(
    device const float* A   [[buffer(0)]],
    device const float* B   [[buffer(1)]],
    device float*       Out [[buffer(2)]],
    constant uint32_t&  N   [[buffer(3)]],
    uint                gid [[thread_position_in_grid]])
{
    if (gid < N) Out[gid] = A[gid] + B[gid];
}

kernel void f32_to_f16_pad(
    device const float* Src   [[buffer(0)]],
    device half*        Dst   [[buffer(1)]],
    constant uint32_t&  N_src [[buffer(2)]],
    constant uint32_t&  N_pad [[buffer(3)]],
    uint                gid   [[thread_position_in_grid]])
{
    if (gid >= N_pad) return;
    Dst[gid] = (gid < N_src) ? half(Src[gid]) : half(0.0h);
}

kernel void capture_layer_hidden_f16(
    device const float*     Src [[buffer(0)]],
    device half*            Dst [[buffer(1)]],
    constant CaptureParams& p   [[buffer(2)]],
    uint2                   gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    Dst[uint64_t(t) * (p.n_slots * p.D) + uint64_t(p.slot_idx) * p.D + d] =
        half(Src[uint64_t(t) * p.D + d]);
}

// ----------------------------------------------------------------------------
// 6. Super-Fused Post-Norm(1e-8) + Residual Add + Next Pre-Norm(1e-5) -> FP16
//    Cuts 104 serial dispatches and 104 full-residual DRAM round-trips per pass!
//    Dispatch: grid = (T_pad, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
struct DualNormParams {
    uint64_t w_post_off;
    uint64_t w_pre_off;
    uint32_t T;
    uint32_t D;
    float    eps_post;  // 1e-8
    float    eps_pre;   // 1e-5
};

kernel void post_norm_res_and_prenorm_f16(
    device const float*      X        [[buffer(0)]],
    device const float*      Residual [[buffer(1)]],
    device const uchar*      w_base   [[buffer(2)]],
    device float*            Out_res  [[buffer(3)]],
    device half*             Out_f16  [[buffer(4)]],
    constant DualNormParams& p        [[buffer(5)]],
    uint                     t        [[threadgroup_position_in_grid]],
    uint                     tid      [[thread_index_in_threadgroup]])
{
    device half* ot_f16 = Out_f16 + uint64_t(t) * p.D;
    if (t >= p.T) {
        for (uint i = tid; i < p.D; i += 256u) ot_f16[i] = half(0.0h);
        return;
    }
    device const float* xt = X + uint64_t(t) * p.D;
    device const float* rt = Residual + uint64_t(t) * p.D;
    device float*       ot = Out_res + uint64_t(t) * p.D;
    device const float* wp = (device const float*)(w_base + p.w_post_off);
    device const float* wn = (device const float*)(w_base + p.w_pre_off);

    // Pass 1: RMS of X (post-norm)
    float ss1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xt[i];
        ss1 = fma(v, v, ss1);
    }
    ss1 = simd_sum(ss1);
    threadgroup float sg[8];
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot1 = (tid < 8u) ? sg[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    threadgroup float inv_post;
    if (tid == 0u) inv_post = rsqrt(tot1 / float(p.D) + p.eps_post);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: Residual add -> Out_res AND accumulate RMS of Out_res simultaneously!
    const float sp = inv_post;
    float ss2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float r = fma(xt[i] * sp, wp[i], rt[i]);
        ot[i] = r;
        ss2 = fma(r, r, ss2);
    }
    ss2 = simd_sum(ss2);
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = (tid < 8u) ? sg[tid] : 0.0f;
    tot2 = simd_sum(tot2);
    threadgroup float inv_pre;
    if (tid == 0u) inv_pre = rsqrt(tot2 / float(p.D) + p.eps_pre);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: Write pre-normed FP16 activation directly for next MPP GEMM!
    const float sn = inv_pre;
    for (uint i = tid; i < p.D; i += 256u) {
        ot_f16[i] = half(ot[i] * sn * wn[i]);
    }
}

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
// 6. Super-Fused [Optional Rank-1 LoRA] + Post-Norm(1e-8) + Residual Add +
//    Next Pre-Norm(1e-5) -> FP16 (Vectorized float4 + Register-Cached!)
//    Eliminates 104 full-matrix LoRA RMW passes and 2x DRAM re-reads per pass!
//    Dispatch: grid = (T_pad, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
struct DualNormParams {
    uint64_t w_post_off;
    uint64_t w_pre_off;
    uint64_t lora_b_off;
    uint32_t T;
    uint32_t D;
    uint32_t has_lora;
    uint32_t split_k;   // 1 = normal; >1 = fuse Split-K L2 reduction across [split_k, T, D]!
    float    eps_post;  // 1e-8
    float    eps_pre;   // 1e-5
};

kernel void post_norm_res_and_prenorm_f16(
    device const float*      X           [[buffer(0)]],
    device const float*      Residual    [[buffer(1)]],
    device const uchar*      w_base      [[buffer(2)]],
    device float*            Out_res     [[buffer(3)]],
    device half*             Out_f16     [[buffer(4)]],
    device const float*      lora_coeffs [[buffer(5)]],
    device const uchar*      lora_base   [[buffer(6)]],
    constant DualNormParams& p           [[buffer(7)]],
    uint                     t           [[threadgroup_position_in_grid]],
    uint                     tid         [[thread_index_in_threadgroup]])
{
    device half* ot_f16 = Out_f16 + uint64_t(t) * p.D;
    if (t >= p.T) {
        const uint n4 = p.D >> 2u;
        device half4* o4 = (device half4*)ot_f16;
        for (uint i = tid; i < n4; i += 256u) o4[i] = half4(0.0h);
        return;
    }

    const uint n4 = p.D >> 2u;
    const uint64_t sp_stride4 = uint64_t(p.T) * n4;
    device const float4* xt4 = (device const float4*)(X + uint64_t(t) * p.D);
    device const float4* rt4 = (device const float4*)(Residual + uint64_t(t) * p.D);
    device float4*       ot4 = (device float4*)(Out_res + uint64_t(t) * p.D);
    device half4*        of4 = (device half4*)ot_f16;
    device const float4* wp4 = (device const float4*)(w_base + p.w_post_off);
    device const float4* wn4 = (device const float4*)(w_base + p.w_pre_off);
    const float lcoeff = p.has_lora ? lora_coeffs[t] : 0.0f;
    device const float4* lb4 = p.has_lora ? (device const float4*)(lora_base + p.lora_b_off) : nullptr;
    const uint sk = max(p.split_k, 1u);

    threadgroup float sg[8];
    threadgroup float inv_post;
    threadgroup float inv_pre;

    // Fast path: D <= 7168 (Muse Glimmer D=6656 -> n4=1664 -> max 7 float4s/thread in registers!)
    if (n4 <= 7u * 256u) {
        float4 reg[7];
        float ss1 = 0.0f;
        uint cnt = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 v = xt4[i];
            for (uint s = 1u; s < sk; ++s) v += xt4[uint64_t(s) * sp_stride4 + i];
            if (p.has_lora) v = fma(float4(lcoeff), lb4[i], v);
            reg[cnt++] = v;
            ss1 += dot(v, v);
        }
        ss1 = simd_sum(ss1);
        if ((tid & 31u) == 0u) sg[tid >> 5u] = ss1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = simd_sum((tid < 8u) ? sg[tid] : 0.0f);
        if (tid == 0u) inv_post = rsqrt(tot1 / float(p.D) + p.eps_post);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sp = inv_post;
        float ss2 = 0.0f;
        cnt = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 r = fma(reg[cnt] * sp, wp4[i], rt4[i]);
            reg[cnt++] = r;
            ot4[i] = r;
            ss2 += dot(r, r);
        }
        ss2 = simd_sum(ss2);
        if ((tid & 31u) == 0u) sg[tid >> 5u] = ss2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot2 = simd_sum((tid < 8u) ? sg[tid] : 0.0f);
        if (tid == 0u) inv_pre = rsqrt(tot2 / float(p.D) + p.eps_pre);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sn = inv_pre;
        cnt = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            of4[i] = half4(reg[cnt++] * sn * wn4[i]);
        }
        return;
    }

    // Generic fallback for D > 7168
    float ss1 = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = xt4[i];
        for (uint s = 1u; s < sk; ++s) v += xt4[uint64_t(s) * sp_stride4 + i];
        if (p.has_lora) v = fma(float4(lcoeff), lb4[i], v);
        ss1 += dot(v, v);
    }
    ss1 = simd_sum(ss1);
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot1 = simd_sum((tid < 8u) ? sg[tid] : 0.0f);
    if (tid == 0u) inv_post = rsqrt(tot1 / float(p.D) + p.eps_post);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sp = inv_post;
    float ss2 = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = xt4[i];
        for (uint s = 1u; s < sk; ++s) v += xt4[uint64_t(s) * sp_stride4 + i];
        if (p.has_lora) v = fma(float4(lcoeff), lb4[i], v);
        float4 r = fma(v * sp, wp4[i], rt4[i]);
        ot4[i] = r;
        ss2 += dot(r, r);
    }
    ss2 = simd_sum(ss2);
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = simd_sum((tid < 8u) ? sg[tid] : 0.0f);
    if (tid == 0u) inv_pre = rsqrt(tot2 / float(p.D) + p.eps_pre);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sn = inv_pre;
    for (uint i = tid; i < n4; i += 256u) {
        of4[i] = half4(ot4[i] * sn * wn4[i]);
    }
}

// ----------------------------------------------------------------------------
// 7. Fused [Split-K + Rank-1 LoRA] + Post-Norm(1e-8) + Residual Add -> F32
//    Used on final layer 51 to avoid separate Split-K and LoRA RMW passes.
// ----------------------------------------------------------------------------
kernel void post_norm_res_lora_f32(
    device const float*      X           [[buffer(0)]],
    device const float*      Residual    [[buffer(1)]],
    device const uchar*      w_base      [[buffer(2)]],
    device float*            Out_res     [[buffer(3)]],
    device const float*      lora_coeffs [[buffer(4)]],
    device const uchar*      lora_base   [[buffer(5)]],
    constant DualNormParams& p           [[buffer(6)]],
    uint                     t           [[threadgroup_position_in_grid]],
    uint                     tid         [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    const uint n4 = p.D >> 2u;
    const uint64_t sp_stride4 = uint64_t(p.T) * n4;
    device const float4* xt4 = (device const float4*)(X + uint64_t(t) * p.D);
    device const float4* rt4 = (device const float4*)(Residual + uint64_t(t) * p.D);
    device float4*       ot4 = (device float4*)(Out_res + uint64_t(t) * p.D);
    device const float4* wp4 = (device const float4*)(w_base + p.w_post_off);
    const float lcoeff = p.has_lora ? lora_coeffs[t] : 0.0f;
    device const float4* lb4 = p.has_lora ? (device const float4*)(lora_base + p.lora_b_off) : nullptr;
    const uint sk = max(p.split_k, 1u);

    threadgroup float sg[8];
    threadgroup float inv_post;

    float4 reg[7];
    float ss1 = 0.0f;
    uint cnt = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = xt4[i];
        for (uint s = 1u; s < sk; ++s) v += xt4[uint64_t(s) * sp_stride4 + i];
        if (p.has_lora) v = fma(float4(lcoeff), lb4[i], v);
        if (cnt < 7u) reg[cnt++] = v;
        ss1 += dot(v, v);
    }
    ss1 = simd_sum(ss1);
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot1 = simd_sum((tid < 8u) ? sg[tid] : 0.0f);
    if (tid == 0u) inv_post = rsqrt(tot1 / float(p.D) + p.eps_post);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sp = inv_post;
    cnt = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v;
        if (n4 <= 7u * 256u) {
            v = reg[cnt++];
        } else {
            v = xt4[i];
            for (uint s = 1u; s < sk; ++s) v += xt4[uint64_t(s) * sp_stride4 + i];
            if (p.has_lora) v = fma(float4(lcoeff), lb4[i], v);
        }
        ot4[i] = fma(v * sp, wp4[i], rt4[i]);
    }
}

// ----------------------------------------------------------------------------
// 8. Dual-Output Weighted RMSNorm: writes BOTH F32 and F16 in 1 dispatch!
//    Eliminates 10 redundant f32->f16 casts per DFlash-2 draft block!
// ----------------------------------------------------------------------------
kernel void rms_norm_f32_and_f16(
    device const float*  X       [[buffer(0)]],
    device const uchar*  w_base  [[buffer(1)]],
    device float*        Out_f32 [[buffer(2)]],
    device half*         Out_f16 [[buffer(3)]],
    constant NormParams& p       [[buffer(4)]],
    uint                 t       [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    const uint n4 = p.D >> 2u;
    device const float4* xt4 = (device const float4*)(X + uint64_t(t) * p.D);
    device float4*       o32 = (device float4*)(Out_f32 + uint64_t(t) * p.D);
    device half4*        o16 = (device half4*)(Out_f16 + uint64_t(t) * p.D);
    device const float4* w4  = (device const float4*)(w_base + p.w_off);

    float4 reg[7];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = xt4[i];
        if (cnt < 7u) reg[cnt++] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sg[8];
    if ((tid & 31u) == 0u) sg[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((tid < 8u) ? sg[tid] : 0.0f);
    threadgroup float inv_rms;
    if (tid == 0u) inv_rms = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float s = inv_rms;
    cnt = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = (n4 <= 7u * 256u) ? reg[cnt++] : xt4[i];
        float4 r = v * s * w4[i];
        o32[i] = r;
        o16[i] = half4(r);
    }
}

// ----------------------------------------------------------------------------
// 9. Vectorized Split-K L2 Reduction: Out[idx] = sum_{s=0..split_k-1} Part[s * total + idx]
//    Dispatch: grid = ((total/4 + 255) / 256, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
struct SplitKRedParams {
    uint32_t total;   // T * N (multiple of 4)
    uint32_t split_k;
};

kernel void reduce_splitk_f32(
    device const float*      Part [[buffer(0)]],
    device float*            Out  [[buffer(1)]],
    constant SplitKRedParams& p   [[buffer(2)]],
    uint                     gid  [[thread_position_in_grid]])
{
    const uint n4 = p.total >> 2u;
    if (gid >= n4) return;
    device const float4* p4 = (device const float4*)Part;
    device float4*       o4 = (device float4*)Out;
    float4 acc = p4[gid];
    for (uint s = 1u; s < p.split_k; ++s) {
        acc += p4[uint64_t(s) * n4 + gid];
    }
    o4[gid] = acc;
}

// ----------------------------------------------------------------------------
// 10. GPU Greedy Argmax Over Logit Rows (Replaces 13 MB softcap + 1.2ms CPU scan!)
//     Because softcap(scale * x) = 20 * tanh(0.196116 * x / 20) is strictly
//     monotone increasing, argmax(raw_logits) == argmax(softcapped_logits)!
//     Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
struct ArgmaxParams {
    uint32_t T;
    uint32_t V;
};

kernel void gpu_argmax_rows_f32(
    device const float*    Logits [[buffer(0)]],
    device int32_t*        OutIds [[buffer(1)]],
    constant ArgmaxParams& p      [[buffer(2)]],
    uint                   t      [[threadgroup_position_in_grid]],
    uint                   tid    [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    device const float* row = Logits + uint64_t(t) * p.V;

    float   best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint v = tid; v < p.V; v += 256u) {
        float val = row[v];
        if (val > best_v) {
            best_v = val;
            best_i = int32_t(v);
        }
    }

    // Intra-simdgroup argmax
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float   ov = simd_shuffle_down(best_v, off);
        int32_t oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float   sg_v[8];
    threadgroup int32_t sg_i[8];
    if ((tid & 31u) == 0u) {
        sg_v[tid >> 5u] = best_v;
        sg_i[tid >> 5u] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float   fv = sg_v[0];
        int32_t fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) {
                fv = sg_v[s];
                fi = sg_i[s];
            }
        }
        OutIds[t] = fi;
    }
}

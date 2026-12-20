#include <metal_stdlib>
using namespace metal;

// ============================================================================
// glint :: Native Apple Silicon DFlash-2 Block-Diffusion Kernels (block_size=16)
//
// Fuses all 12 llama.cpp ggml reshape/repeat/pad/mul/add ops for DFlash-2's
// dynamic grouped 1D convolution into ONE single Metal kernel, plus GPU
// pairwise candidate lattice scoring (rank=256, top_k=16).
// ============================================================================

struct DFlashConvParams {
    uint32_t block_size;   // 16
    uint32_t hidden_size;  // 6656
    uint32_t kernel_size;  // 2
    uint32_t group_size;   // 16 (n_groups = 6656 / 16 = 416)
    uint32_t side;         // 0 or 1
};

struct DFlashLatticeParams {
    uint32_t block_size;   // 16
    uint32_t top_k;        // 16
    uint32_t rank;         // 256
    float    softcap;      // 20.0 (optional post-correction softcap)
    uint32_t apply_cap;    // 0 or 1
};

// ----------------------------------------------------------------------------
// 1. Fused DFlash-2 Dynamic Grouped 1D Convolution
//    Exact equivalent of llama_model_dflash::build_dflash2_conv in 1 kernel!
//    hidden:  [block_size, hidden_size]
//    dynamic: [block_size, 2, kernel_size, n_groups]
//    base:    [2, kernel_size, hidden_size]
//    Dispatch: grid = ((hidden_size + 255) / 256, block_size, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dflash2_dynamic_conv1d_f32(
    device const float*       hidden  [[buffer(0)]],
    device const float*       dynamic [[buffer(1)]],
    device const float*       base    [[buffer(2)]],
    device float*             out     [[buffer(3)]],
    constant DFlashConvParams& p      [[buffer(4)]],
    uint2                     gid     [[thread_position_in_grid]])
{
    const uint ch  = gid.x;
    const uint pos = gid.y;
    if (ch >= p.hidden_size || pos >= p.block_size) return;

    const uint n_groups = p.hidden_size / p.group_size;
    const uint grp      = ch / p.group_size;
    const uint dyn_row  = pos * (2u * p.kernel_size * n_groups) + p.side * (p.kernel_size * n_groups);
    const uint base_off = p.side * (p.kernel_size * p.hidden_size);

    float acc = 0.0f;
    const uint n_taps = min(p.kernel_size, p.block_size);
    for (uint tap = 0; tap < n_taps; ++tap) {
        if (pos >= tap) {
            const float c_dyn  = dynamic[dyn_row + tap * n_groups + grp];
            const float c_base = base[base_off + tap * p.hidden_size + ch];
            const float w      = c_dyn + c_base;
            const float val    = hidden[(pos - tap) * p.hidden_size + ch];
            acc = fma(w, val, acc);
        }
    }
    out[pos * p.hidden_size + ch] = acc;
}

// ----------------------------------------------------------------------------
// 2. DFlash-2 Pairwise Candidate Lattice Scorer
//    Scores all (prev_idx, curr_idx) pairs for pos in [1..block_size-1] in parallel:
//      S[pos, prev, curr] = unary[pos, curr] + dot(pred_emb * gate[pos], succ_emb)
//    Dispatch: grid = (top_k, top_k, block_size - 1), threadgroup = (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void dflash2_score_lattice_f32(
    device const float*          pred_embs [[buffer(0)]], // [block_size-1, top_k, rank] (pos=1 repeats anchor)
    device const float*          succ_embs [[buffer(1)]], // [block_size-1, top_k, rank]
    device const float*          gate      [[buffer(2)]], // [block_size-1, rank]
    device const float*          unary     [[buffer(3)]], // [block_size-1, top_k]
    device float*                scores    [[buffer(4)]], // [block_size-1, top_k, top_k]
    constant DFlashLatticeParams& p        [[buffer(5)]],
    uint3                        tgid      [[threadgroup_position_in_grid]],
    uint                         lane      [[thread_index_in_simdgroup]])
{
    const uint curr_i = tgid.x;
    const uint prev_i = tgid.y;
    const uint rel_p  = tgid.z; // 0 .. block_size - 2 (corresponds to pos = rel_p + 1)
    if (curr_i >= p.top_k || prev_i >= p.top_k || rel_p >= p.block_size - 1u) return;

    device const float* pe = pred_embs + ((rel_p * p.top_k + prev_i) * p.rank);
    device const float* se = succ_embs + ((rel_p * p.top_k + curr_i) * p.rank);
    device const float* gt = gate + (rel_p * p.rank);

    float dot = 0.0f;
    for (uint r = lane; r < p.rank; r += 32u) {
        dot = fma(pe[r] * gt[r], se[r], dot);
    }
    dot = simd_sum(dot);

    if (lane == 0u) {
        float sc = dot + unary[rel_p * p.top_k + curr_i];
        if (p.apply_cap && p.softcap > 0.0f) {
            sc = p.softcap * tanh(sc / p.softcap);
        }
        scores[(rel_p * p.top_k + prev_i) * p.top_k + curr_i] = sc;
    }
}

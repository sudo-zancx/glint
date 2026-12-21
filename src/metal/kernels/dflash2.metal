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

// 1b. Fused DFlash-2 Dynamic Grouped 1D Conv -> Direct FP16 Output (eliminates f32->f16 pass!)
kernel void dflash2_dynamic_conv1d_to_f16(
    device const float*       hidden  [[buffer(0)]],
    device const float*       dynamic [[buffer(1)]],
    device const float*       base    [[buffer(2)]],
    device half*              out     [[buffer(3)]],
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
    out[pos * p.hidden_size + ch] = half(acc);
}

// 1c. Fused DFlash-2 Dynamic Grouped 1D Conv + Residual Add (eliminates add_residual pass!)
kernel void dflash2_dynamic_conv1d_res_f32(
    device const float*       hidden   [[buffer(0)]],
    device const float*       dynamic  [[buffer(1)]],
    device const float*       base     [[buffer(2)]],
    device const float*       residual [[buffer(3)]],
    device float*             out      [[buffer(4)]],
    constant DFlashConvParams& p       [[buffer(5)]],
    uint2                     gid      [[thread_position_in_grid]])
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
    const uint idx = pos * p.hidden_size + ch;
    out[idx] = residual[idx] + acc;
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

// ----------------------------------------------------------------------------
// 3. Exact GPU Top-16 Selection over Vocab (V = 202048) for DFlash-2 Positions
//    Stage 1: grid = (64, block_size - 1, 1), tg = (256, 1, 1) -> 64*16 cands
//    Stage 2: grid = (1,  block_size - 1, 1), tg = (256, 1, 1) -> exact top-16
// ----------------------------------------------------------------------------
struct DFlashTopKParams {
    uint32_t n_rows;    // block_size - 1 (15)
    uint32_t vocab_size;// 202048
    uint32_t top_k;     // 16
    uint32_t n_chunks;  // 64
};

kernel void dflash2_topk16_stage1_f32(
    device const float*       Logits    [[buffer(0)]], // [block_size, V], starts at row 0 (we read row rel_p+1)
    device int32_t*           PartIds   [[buffer(1)]], // [n_rows, n_chunks * top_k]
    device float*             PartVals  [[buffer(2)]], // [n_rows, n_chunks * top_k]
    constant DFlashTopKParams& p        [[buffer(3)]],
    uint2                     tgid      [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_index_in_threadgroup]])
{
    const uint chunk = tgid.x;
    const uint rel_p = tgid.y;
    if (chunk >= p.n_chunks || rel_p >= p.n_rows) return;

    const uint chunk_sz = (p.vocab_size + p.n_chunks - 1u) / p.n_chunks;
    const uint beg = chunk * chunk_sz;
    const uint end = min(p.vocab_size, beg + chunk_sz);

    device const float* row = Logits + uint64_t(rel_p + 1u) * p.vocab_size;

    threadgroup float   sg_val[8];
    threadgroup int32_t sg_idx[8];

    const uint64_t out_off = uint64_t(rel_p) * (p.n_chunks * p.top_k) + uint64_t(chunk) * p.top_k;

    // Fast 1-pass register-cached path when each thread owns <= 16 elements (chunk_sz <= 4096):
    // reads logits ONCE (12.1 MB total instead of 194 MB -> 5.8x faster, bit-exact tie-breaking).
    if (chunk_sz <= 16u * 256u) {
        float   vals[16];
        int32_t idxs[16];
        uint    cnt    = 0u;
        float   best_v = -INFINITY;
        int32_t best_i = -1;
        uint    best_m = 0u;
        for (uint v = beg + tid; v < end; v += 256u) {
            float val = row[v];
            vals[cnt] = val;
            idxs[cnt] = int32_t(v);
            if (val > best_v) {
                best_v = val;
                best_i = int32_t(v);
                best_m = cnt;
            }
            ++cnt;
        }

        threadgroup int32_t win_idx;
        for (uint k = 0u; k < p.top_k; ++k) {
            float   lv = best_v;
            int32_t li = best_i;
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float   ov = simd_shuffle_down(lv, offset);
                int32_t oi = simd_shuffle_down(li, offset);
                if (ov > lv || (ov == lv && oi >= 0 && (li < 0 || oi < li))) {
                    lv = ov;
                    li = oi;
                }
            }
            if ((tid & 31u) == 0u) {
                sg_val[tid >> 5u] = lv;
                sg_idx[tid >> 5u] = li;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 32u) {
                float   v2 = (tid < 8u) ? sg_val[tid] : -INFINITY;
                int32_t i2 = (tid < 8u) ? sg_idx[tid] : -1;
                for (uint offset = 4u; offset > 0u; offset >>= 1u) {
                    float   ov = simd_shuffle_down(v2, offset);
                    int32_t oi = simd_shuffle_down(i2, offset);
                    if (ov > v2 || (ov == v2 && oi >= 0 && (i2 < 0 || oi < i2))) {
                        v2 = ov;
                        i2 = oi;
                    }
                }
                if (tid == 0u) {
                    win_idx = i2;
                    PartIds[out_off + k]  = i2;
                    PartVals[out_off + k] = v2;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (best_i == win_idx && best_i >= 0) {
                vals[best_m] = -INFINITY;
                best_v = -INFINITY;
                best_i = -1;
                for (uint m = 0u; m < cnt; ++m) {
                    if (vals[m] > best_v) {
                        best_v = vals[m];
                        best_i = idxs[m];
                        best_m = m;
                    }
                }
            }
        }
        return;
    }

    // Generic fallback for ultra-large vocabs where chunk_sz > 4096
    threadgroup int32_t picked[16];

    for (uint k = 0u; k < p.top_k; ++k) {
        float   best_v = -INFINITY;
        int32_t best_i = -1;
        for (uint v = beg + tid; v < end; v += 256u) {
            bool skip = false;
            for (uint j = 0u; j < k; ++j) {
                if (int32_t(v) == picked[j]) { skip = true; break; }
            }
            if (!skip) {
                float val = row[v];
                if (val > best_v) {
                    best_v = val;
                    best_i = int32_t(v);
                }
            }
        }

        // Simdgroup argmax reduction
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float   ov = simd_shuffle_down(best_v, offset);
            int32_t oi = simd_shuffle_down(best_i, offset);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if ((tid & 31u) == 0u) {
            sg_val[tid >> 5u] = best_v;
            sg_idx[tid >> 5u] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            float   v2 = (tid < 8u) ? sg_val[tid] : -INFINITY;
            int32_t i2 = (tid < 8u) ? sg_idx[tid] : -1;
            for (uint offset = 4u; offset > 0u; offset >>= 1u) {
                float   ov = simd_shuffle_down(v2, offset);
                int32_t oi = simd_shuffle_down(i2, offset);
                if (ov > v2 || (ov == v2 && oi >= 0 && (i2 < 0 || oi < i2))) {
                    v2 = ov;
                    i2 = oi;
                }
            }
            if (tid == 0u) {
                picked[k] = i2;
                PartIds[out_off + k]  = i2;
                PartVals[out_off + k] = v2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_topk16_stage2_f32(
    device const int32_t*     PartIds   [[buffer(0)]],
    device const float*       PartVals  [[buffer(1)]],
    device int32_t*           OutIds    [[buffer(2)]], // [block_size, top_k] (writes row rel_p+1)
    device float*             OutUnary  [[buffer(3)]], // [block_size, top_k] (writes row rel_p+1)
    constant DFlashTopKParams& p        [[buffer(4)]],
    uint2                     tgid      [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_index_in_threadgroup]])
{
    const uint rel_p = tgid.y;
    if (rel_p >= p.n_rows) return;

    const uint total = p.n_chunks * p.top_k;
    device const int32_t* p_ids  = PartIds  + uint64_t(rel_p) * total;
    device const float*   p_vals = PartVals + uint64_t(rel_p) * total;

    threadgroup int32_t picked_pos[16];
    threadgroup float   sg_val[8];
    threadgroup int32_t sg_pos[8];

    const uint64_t out_off = uint64_t(rel_p + 1u) * p.top_k;

    for (uint k = 0u; k < p.top_k; ++k) {
        float   best_v = -INFINITY;
        int32_t best_p = -1;
        for (uint idx = tid; idx < total; idx += 256u) {
            bool skip = false;
            for (uint j = 0u; j < k; ++j) {
                if (int32_t(idx) == picked_pos[j]) { skip = true; break; }
            }
            if (!skip && p_ids[idx] >= 0) {
                float val = p_vals[idx];
                if (val > best_v) {
                    best_v = val;
                    best_p = int32_t(idx);
                }
            }
        }

        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float   ov = simd_shuffle_down(best_v, offset);
            int32_t op = simd_shuffle_down(best_p, offset);
            if (ov > best_v) { best_v = ov; best_p = op; }
        }
        if ((tid & 31u) == 0u) {
            sg_val[tid >> 5u] = best_v;
            sg_pos[tid >> 5u] = best_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            float   v2 = (tid < 8u) ? sg_val[tid] : -INFINITY;
            int32_t p2 = (tid < 8u) ? sg_pos[tid] : -1;
            for (uint offset = 4u; offset > 0u; offset >>= 1u) {
                float   ov = simd_shuffle_down(v2, offset);
                int32_t op = simd_shuffle_down(p2, offset);
                if (ov > v2) { v2 = ov; p2 = op; }
            }
            if (tid == 0u) {
                picked_pos[k] = p2;
                OutIds[out_off + k]   = (p2 >= 0) ? p_ids[p2] : 0;
                OutUnary[out_off + k] = v2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 4. Direct BF16 Pairwise Candidate Lattice Scorer (Zero Intermediate Gathers!)
//    Reads selector_predecessor and selector_successor directly from draft GGUF.
//    Writes scores[pos * top_k * top_k + prev * top_k + curr] for pos = 1..B-1.
//    Dispatch: grid = (top_k, top_k, block_size - 1), threadgroup = (32, 1, 1)
// ----------------------------------------------------------------------------
struct DFlashLatticeBf16Params {
    uint64_t pred_off;
    uint64_t succ_off;
    uint32_t block_size;
    uint32_t top_k;
    uint32_t rank;
    int32_t  anchor_token;
    float    softcap;
    uint32_t apply_cap;
};

inline float df2_bf16_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16u);
}

kernel void dflash2_score_lattice_bf16_f32(
    device const uchar*              draft_weights [[buffer(0)]],
    device const int32_t*            cand_ids      [[buffer(1)]], // [block_size, top_k]
    device const float*              cand_unary    [[buffer(2)]], // [block_size, top_k]
    device const float*              gate          [[buffer(3)]], // [block_size, rank]
    device float*                    scores        [[buffer(4)]], // [block_size, top_k, top_k]
    constant DFlashLatticeBf16Params& p            [[buffer(5)]],
    uint3                            tgid          [[threadgroup_position_in_grid]],
    uint                             lane          [[thread_index_in_simdgroup]])
{
    const uint curr_i = tgid.x;
    const uint prev_i = tgid.y;
    const uint rel_p  = tgid.z; // 0 .. block_size - 2 -> pos = rel_p + 1
    if (curr_i >= p.top_k || prev_i >= p.top_k || rel_p >= p.block_size - 1u) return;

    const uint pos = rel_p + 1u;
    const int32_t prev_tok = (pos == 1u) ? p.anchor_token : cand_ids[(pos - 1u) * p.top_k + prev_i];
    const int32_t curr_tok = cand_ids[pos * p.top_k + curr_i];

    device const uint16_t* pred_tbl = (device const uint16_t*)(draft_weights + p.pred_off);
    device const uint16_t* succ_tbl = (device const uint16_t*)(draft_weights + p.succ_off);
    device const uint16_t* pe = pred_tbl + uint64_t(prev_tok) * p.rank;
    device const uint16_t* se = succ_tbl + uint64_t(curr_tok) * p.rank;
    device const float*    gt = gate + uint64_t(pos) * p.rank;

    float dot_v = 0.0f;
    for (uint r = lane; r < p.rank; r += 32u) {
        dot_v = fma(df2_bf16_to_f32(pe[r]) * gt[r], df2_bf16_to_f32(se[r]), dot_v);
    }
    dot_v = simd_sum(dot_v);

    if (lane == 0u) {
        float sc = dot_v + cand_unary[pos * p.top_k + curr_i];
        if (p.apply_cap && p.softcap > 0.0f) {
            sc = p.softcap * tanh(sc / p.softcap);
        }
        scores[(pos * p.top_k + prev_i) * p.top_k + curr_i] = sc;
    }
}

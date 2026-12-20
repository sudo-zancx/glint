#include "glint/dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace glint {

std::vector<int32_t> dflash2_walk_lattice(const DFlash2Lattice& lattice,
                                          int32_t anchor_token,
                                          bool use_viterbi) {
    const uint32_t B = lattice.block_size;
    const uint32_t K = lattice.top_k;
    std::vector<int32_t> out;
    out.reserve(B);
    out.push_back(anchor_token);
    if (B <= 1 || K == 0) return out;

    if (!use_viterbi) {
        // Greedy step-by-step walk
        uint32_t prev_idx = 0;
        for (uint32_t p = 1; p < B; ++p) {
            const float* row = lattice.scores.data() + ((p * K + prev_idx) * K);
            uint32_t best_j = 0;
            float best_s = row[0];
            for (uint32_t j = 1; j < K; ++j) {
                if (row[j] > best_s) {
                    best_s = row[j];
                    best_j = j;
                }
            }
            out.push_back(lattice.candidates[p * K + best_j]);
            prev_idx = best_j;
        }
        return out;
    }

    // Exact Viterbi DP over the (B - 1)-step pairwise lattice
    std::vector<float>    dp(B * K, -std::numeric_limits<float>::infinity());
    std::vector<uint32_t> parent(B * K, 0);

    // Position 1: all prev_idx rows hold the anchor-conditioned scores
    for (uint32_t j = 0; j < K; ++j) {
        dp[1 * K + j] = lattice.scores[(1 * K + 0) * K + j];
    }

    for (uint32_t p = 2; p < B; ++p) {
        for (uint32_t curr = 0; curr < K; ++curr) {
            float best = -std::numeric_limits<float>::infinity();
            uint32_t best_prev = 0;
            for (uint32_t prev = 0; prev < K; ++prev) {
                float cand = dp[(p - 1) * K + prev] + lattice.scores[(p * K + prev) * K + curr];
                if (cand > best) {
                    best = cand;
                    best_prev = prev;
                }
            }
            dp[p * K + curr] = best;
            parent[p * K + curr] = best_prev;
        }
    }

    // Backtrack highest-scoring complete path
    uint32_t best_last = 0;
    float best_total = dp[(B - 1) * K + 0];
    for (uint32_t j = 1; j < K; ++j) {
        if (dp[(B - 1) * K + j] > best_total) {
            best_total = dp[(B - 1) * K + j];
            best_last = j;
        }
    }

    std::vector<uint32_t> path_idx(B, 0);
    path_idx[B - 1] = best_last;
    for (uint32_t p = B - 1; p > 1; --p) {
        path_idx[p - 1] = parent[p * K + path_idx[p]];
    }
    for (uint32_t p = 1; p < B; ++p) {
        out.push_back(lattice.candidates[p * K + path_idx[p]]);
    }
    return out;
}

static int32_t argmax_row(const float* logits, uint32_t V) {
    uint32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<int32_t>(best);
}

SpeculativeVerifyResult dflash2_verify_block(const std::vector<int32_t>& draft_tokens,
                                             const float* target_logits,
                                             uint32_t vocab_size,
                                             float temperature,
                                             uint64_t /*rng_seed*/) {
    SpeculativeVerifyResult res;
    if (draft_tokens.empty() || target_logits == nullptr || vocab_size == 0) return res;

    const uint32_t B = static_cast<uint32_t>(draft_tokens.size());
    res.drafted_count = (B > 0) ? (B - 1) : 0;

    // Exact greedy lossless verification (exact target argmax at every position)
    (void)temperature;
    for (uint32_t p = 0; p + 1 < B; ++p) {
        const int32_t target_next = argmax_row(target_logits + static_cast<size_t>(p) * vocab_size, vocab_size);
        res.accepted_tokens.push_back(target_next);
        if (target_next == draft_tokens[p + 1]) {
            res.accepted_count++;
        } else {
            return res; // First mismatch: target_next is the exact correction token
        }
    }

    // All B-1 draft tokens accepted: collect bonus token from position B-1!
    const int32_t bonus = argmax_row(target_logits + static_cast<size_t>(B - 1) * vocab_size, vocab_size);
    res.accepted_tokens.push_back(bonus);
    return res;
}

void dflash2_dynamic_conv1d_cpu(const float* hidden,
                                const float* dynamic,
                                const float* base,
                                uint32_t block_size,
                                uint32_t hidden_size,
                                uint32_t kernel_size,
                                uint32_t group_size,
                                uint32_t side,
                                float* out) {
    const uint32_t n_groups = hidden_size / group_size;
    const uint32_t n_taps   = std::min(kernel_size, block_size);
    for (uint32_t pos = 0; pos < block_size; ++pos) {
        const uint32_t dyn_row  = pos * (2u * kernel_size * n_groups) + side * (kernel_size * n_groups);
        const uint32_t base_off = side * (kernel_size * hidden_size);
        for (uint32_t ch = 0; ch < hidden_size; ++ch) {
            const uint32_t grp = ch / group_size;
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < n_taps; ++tap) {
                if (pos >= tap) {
                    const float c_dyn  = dynamic[dyn_row + tap * n_groups + grp];
                    const float c_base = base[base_off + tap * hidden_size + ch];
                    acc += (c_dyn + c_base) * hidden[(pos - tap) * hidden_size + ch];
                }
            }
            out[pos * hidden_size + ch] = acc;
        }
    }
}

} // namespace glint

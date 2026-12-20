#pragma once

#include "glint/model.hpp"

#include <cstdint>
#include <vector>

namespace glint {

// Output of the GPU DFlash-2 pairwise candidate lattice for one draft block (block_size = 16).
// Each position p in [1..block_size-1] holds top_k candidate token IDs and a [top_k x top_k]
// transition score matrix S[prev_idx][curr_idx] = unary(curr) + (prev_emb * gate) . next_emb.
struct DFlash2Lattice {
    uint32_t block_size = 16;
    uint32_t top_k      = 16;
    // candidates[p * top_k + j] for p in [0..block_size-1] (p=0 holds anchor token)
    std::vector<int32_t> candidates;
    // scores[p * top_k * top_k + prev * top_k + curr] for p in [1..block_size-1]
    std::vector<float>   scores;
};

struct SpeculativeVerifyResult {
    std::vector<int32_t> accepted_tokens; // Always >= 1 token (includes bonus or correction token)
    uint32_t             drafted_count  = 0;
    uint32_t             accepted_count = 0; // Number of drafted tokens accepted before mismatch
};

// Viterbi / greedy path walk over the DFlash-2 pairwise candidate lattice.
// Selects the highest-scoring (block_size - 1)-token continuation conditioned on anchor_token.
std::vector<int32_t> dflash2_walk_lattice(const DFlash2Lattice& lattice,
                                          int32_t anchor_token,
                                          bool use_viterbi = true);

// Probabilistic path walk over the DFlash-2 lattice for temperature > 0.
// Outputs selected draft tokens [anchor, d_1, ..., d_{B-1}] and per-step draft probabilities q[p][j].
std::vector<int32_t> dflash2_sample_lattice(const DFlash2Lattice& lattice,
                                            int32_t anchor_token,
                                            float temperature,
                                            uint64_t rng_seed,
                                            std::vector<std::vector<std::pair<int32_t, float>>>& out_draft_probs);

// Sample a single token from logits [V] (greedy if temperature <= 0, else top-k + min-p + top-p).
int32_t sample_token_logits(const float* logits,
                            uint32_t vocab_size,
                            float temperature,
                            uint32_t top_k,
                            float top_p,
                            uint64_t rng_seed,
                            float min_p = 0.05f,
                            float repeat_penalty = 1.0f,
                            const std::vector<int32_t>* recent_tokens = nullptr);

// Exact lossless speculative verification (greedy or probabilistic rejection sampling).
// Given target logits [B, V] for [anchor, d_1, ..., d_{B-1}], verifies all B-1 draft tokens
// in one shot and returns the guaranteed-exact accepted prefix + next token.
SpeculativeVerifyResult dflash2_verify_block(const std::vector<int32_t>& draft_tokens,
                                             const float* target_logits, // [B, vocab_size]
                                             uint32_t vocab_size,
                                             float temperature = 0.0f,
                                             uint64_t rng_seed = 0,
                                             uint32_t top_k = 64,
                                             float top_p = 0.95f,
                                             const std::vector<std::vector<std::pair<int32_t, float>>>* draft_probs = nullptr,
                                             float min_p = 0.05f,
                                             float repeat_penalty = 1.0f,
                                             const std::vector<int32_t>* recent_tokens = nullptr);

// CPU reference implementation of DFlash-2 dynamic grouped conv1d (for kernel parity tests).
void dflash2_dynamic_conv1d_cpu(const float* hidden,     // [T, H]
                                const float* dynamic,    // [T, 2 * K * G]
                                const float* base,       // [2, K, H]
                                uint32_t block_size,
                                uint32_t hidden_size,
                                uint32_t kernel_size,
                                uint32_t group_size,
                                uint32_t side,           // 0 or 1
                                float* out);             // [T, H]

} // namespace glint

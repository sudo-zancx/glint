#include "glint/dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>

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

static std::vector<std::pair<int32_t, float>> build_filtered_target_dist(
    const float* logits, uint32_t V, float temperature, uint32_t top_k, float top_p,
    float min_p = 0.05f, float repeat_penalty = 1.0f,
    const std::vector<int32_t>* recent_tokens = nullptr,
    const std::vector<int32_t>* extra_recent = nullptr, uint32_t extra_n = 0) {
    const uint32_t k = (top_k > 0 && top_k < V) ? top_k : std::min<uint32_t>(V, 128u);
    const float t_eff = std::max(temperature, 1e-4f);

    // Pass 1: single auto-vectorized max scan over vocab (~0.05 ms on Apple Silicon NEON)
    float max_l = logits[0];
    for (uint32_t i = 1; i < V; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }

    // Pass 2: fast threshold filter eliminates >99.95% of vocab (exp(-12) = 6e-6)
    const float cutoff = max_l - 12.0f * t_eff;
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(std::min<uint32_t>(k * 2u, 256u));
    for (uint32_t i = 0; i < V; ++i) {
        const float v = logits[i];
        if (v >= cutoff) {
            top.emplace_back(v, static_cast<int32_t>(i));
        }
    }
    if (top.empty()) {
        return {{argmax_row(logits, V), 1.0f}};
    }

    // Optional gentle repeat penalty on last 64 tokens (only applied to the ~10-40 surviving candidates!)
    if (repeat_penalty > 1.0f && ((recent_tokens && !recent_tokens->empty()) || extra_n > 0u)) {
        auto is_recent = [&](int32_t tok) -> bool {
            if (extra_recent && extra_n > 0u) {
                const uint32_t en = std::min<uint32_t>(extra_n, static_cast<uint32_t>(extra_recent->size()));
                for (uint32_t j = 0; j < en; ++j) {
                    if ((*extra_recent)[j] == tok) return true;
                }
            }
            if (recent_tokens && !recent_tokens->empty()) {
                const size_t n = recent_tokens->size();
                const size_t start = (n > 64u) ? (n - 64u) : 0u;
                for (size_t j = start; j < n; ++j) {
                    if ((*recent_tokens)[j] == tok) return true;
                }
            }
            return false;
        };
        for (auto& kv : top) {
            if (is_recent(kv.second)) {
                kv.first = (kv.first > 0.0f) ? (kv.first / repeat_penalty) : (kv.first * repeat_penalty);
            }
        }
    }

    auto desc_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first;
    };
    if (top.size() > k) {
        std::partial_sort(top.begin(), top.begin() + static_cast<ptrdiff_t>(k), top.end(), desc_cmp);
        top.resize(k);
    } else {
        std::sort(top.begin(), top.end(), desc_cmp);
    }

    const float inv_t = 1.0f / t_eff;
    const float best_l = top[0].first;
    double sum = 0.0;
    std::vector<std::pair<int32_t, float>> probs;
    probs.reserve(top.size());
    for (const auto& kv : top) {
        float p = std::exp((kv.first - best_l) * inv_t);
        probs.emplace_back(kv.second, p);
        sum += p;
    }
    if (sum <= 0.0) return {{top[0].second, 1.0f}};
    for (auto& kv : probs) kv.second = static_cast<float>(kv.second / sum);

    // min_p filter (standard llama.cpp default 0.05): drops noisy softcap tail tokens (< min_p * p_max)
    if (min_p > 0.0f && min_p < 1.0f && probs.size() > 1) {
        const float thresh = min_p * probs[0].second;
        size_t keep = 1;
        while (keep < probs.size() && probs[keep].second >= thresh) ++keep;
        if (keep < probs.size()) {
            probs.resize(keep);
            double renorm = 0.0;
            for (const auto& kv : probs) renorm += kv.second;
            if (renorm > 0.0) {
                for (auto& kv : probs) kv.second = static_cast<float>(kv.second / renorm);
            }
        }
    }

    if (top_p > 0.0f && top_p < 1.0f && probs.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i].second;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        probs.resize(keep);
        double renorm = 0.0;
        for (const auto& kv : probs) renorm += kv.second;
        if (renorm > 0.0) {
            for (auto& kv : probs) kv.second = static_cast<float>(kv.second / renorm);
        }
    }
    return probs;
}

int32_t sample_token_logits(const float* logits,
                            uint32_t vocab_size,
                            float temperature,
                            uint32_t top_k,
                            float top_p,
                            uint64_t rng_seed,
                            float min_p,
                            float repeat_penalty,
                            const std::vector<int32_t>* recent_tokens) {
    if (vocab_size == 0 || logits == nullptr) return 0;
    if (temperature <= 0.0f || top_k == 1u) {
        return argmax_row(logits, vocab_size);
    }
    auto probs = build_filtered_target_dist(logits, vocab_size, temperature, top_k, top_p,
                                            min_p, repeat_penalty, recent_tokens);
    std::mt19937_64 rng(rng_seed);
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const auto& kv : probs) {
        u -= kv.second;
        if (u <= 0.0) return kv.first;
    }
    return probs.back().first;
}

std::vector<int32_t> dflash2_sample_lattice(
    const DFlash2Lattice& lattice,
    int32_t anchor_token,
    float temperature,
    uint64_t rng_seed,
    std::vector<std::vector<std::pair<int32_t, float>>>& out_draft_probs) {
    const uint32_t B = lattice.block_size;
    const uint32_t K = lattice.top_k;
    out_draft_probs.clear();
    std::vector<int32_t> out;
    out.reserve(B);
    out.push_back(anchor_token);
    if (B <= 1 || K == 0) return out;

    std::mt19937_64 rng(rng_seed ^ 0x85ebca6bULL);
    const float inv_t = 1.0f / std::max(temperature, 1e-4f);
    uint32_t prev_idx = 0;

    for (uint32_t p = 1; p < B; ++p) {
        const float* row = lattice.scores.data() + ((p * K + prev_idx) * K);
        float max_s = row[0];
        for (uint32_t j = 1; j < K; ++j) max_s = std::max(max_s, row[j]);

        double sum = 0.0;
        std::vector<std::pair<int32_t, float>> q(K);
        for (uint32_t j = 0; j < K; ++j) {
            float e = std::exp((row[j] - max_s) * inv_t);
            q[j] = {lattice.candidates[p * K + j], e};
            sum += e;
        }
        for (uint32_t j = 0; j < K; ++j) {
            q[j].second = static_cast<float>(q[j].second / std::max(sum, 1e-12));
        }

        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        uint32_t chosen = K - 1;
        for (uint32_t j = 0; j < K; ++j) {
            u -= q[j].second;
            if (u <= 0.0) { chosen = j; break; }
        }
        out_draft_probs.push_back(std::move(q));
        out.push_back(lattice.candidates[p * K + chosen]);
        prev_idx = chosen;
    }
    return out;
}

SpeculativeVerifyResult dflash2_verify_block(
    const std::vector<int32_t>& draft_tokens,
    const float* target_logits,
    uint32_t vocab_size,
    float temperature,
    uint64_t rng_seed,
    uint32_t top_k,
    float top_p,
    const std::vector<std::vector<std::pair<int32_t, float>>>* draft_probs,
    float min_p,
    float repeat_penalty,
    const std::vector<int32_t>* recent_tokens) {
    SpeculativeVerifyResult res;
    if (draft_tokens.empty() || target_logits == nullptr || vocab_size == 0) return res;

    const uint32_t B = static_cast<uint32_t>(draft_tokens.size());
    res.drafted_count = (B > 0) ? (B - 1) : 0;

    if (temperature <= 0.0f || top_k == 1u) {
        // Exact greedy lossless verification
        for (uint32_t p = 0; p + 1 < B; ++p) {
            const int32_t target_next = argmax_row(target_logits + static_cast<size_t>(p) * vocab_size, vocab_size);
            res.accepted_tokens.push_back(target_next);
            if (target_next == draft_tokens[p + 1]) {
                res.accepted_count++;
            } else {
                return res;
            }
        }
        const int32_t bonus = argmax_row(target_logits + static_cast<size_t>(B - 1) * vocab_size, vocab_size);
        res.accepted_tokens.push_back(bonus);
        return res;
    }

    // Exact probabilistic lossless speculative rejection sampling
    std::mt19937_64 rng(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (uint32_t p = 0; p + 1 < B; ++p) {
        const float* row = target_logits + static_cast<size_t>(p) * vocab_size;
        auto p_dist = build_filtered_target_dist(row, vocab_size, temperature, top_k, top_p,
                                                 min_p, repeat_penalty, recent_tokens, &draft_tokens, p + 1u);
        const int32_t d_tok = draft_tokens[p + 1];

        float p_d = 0.0f;
        for (const auto& kv : p_dist) {
            if (kv.first == d_tok) { p_d = kv.second; break; }
        }

        float q_d = 1.0f;
        if (draft_probs && p < draft_probs->size()) {
            q_d = 0.0f;
            for (const auto& kv : (*draft_probs)[p]) {
                if (kv.first == d_tok) { q_d = kv.second; break; }
            }
        }

        double accept_prob = (q_d > 0.0f) ? std::min(1.0, double(p_d) / double(q_d)) : 0.0;
        if (p_d > 0.0f && u01(rng) < accept_prob) {
            res.accepted_tokens.push_back(d_tok);
            res.accepted_count++;
        } else {
            // Sample exact residual distribution norm(max(0, p - q))
            std::vector<std::pair<int32_t, float>> resid;
            resid.reserve(p_dist.size());
            double sum = 0.0;
            for (const auto& kv : p_dist) {
                float q_x = 0.0f;
                if (draft_probs && p < draft_probs->size()) {
                    for (const auto& qv : (*draft_probs)[p]) {
                        if (qv.first == kv.first) { q_x = qv.second; break; }
                    }
                } else if (kv.first == d_tok) {
                    q_x = 1.0f;
                }
                float diff = std::max(0.0f, kv.second - q_x);
                if (diff > 0.0f) {
                    resid.emplace_back(kv.first, diff);
                    sum += diff;
                }
            }
            int32_t corr = p_dist[0].first;
            if (sum > 0.0) {
                double u = u01(rng) * sum;
                for (const auto& kv : resid) {
                    u -= kv.second;
                    if (u <= 0.0) { corr = kv.first; break; }
                }
            }
            res.accepted_tokens.push_back(corr);
            return res;
        }
    }

    // All B-1 drafted tokens accepted: sample bonus token from position B-1
    const int32_t bonus = sample_token_logits(
        target_logits + static_cast<size_t>(B - 1) * vocab_size,
        vocab_size, temperature, top_k, top_p, rng(), min_p, repeat_penalty, recent_tokens);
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

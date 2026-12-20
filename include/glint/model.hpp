#pragma once

#include "glint/gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace glint {

// Complete hyperparameters for Muse Glimmer 1.5 (30B dense QAT-INT4)
struct GlimmerConfig {
    uint32_t n_layers        = 52;
    uint32_t n_embd          = 6656;
    uint32_t n_ff            = 19968;
    uint32_t n_head          = 32;
    uint32_t n_head_kv       = 2;
    uint32_t head_dim        = 128;
    uint32_t vocab_size      = 202048;
    uint32_t sliding_window  = 2048;
    float    rope_freq_base  = 500000.0f;
    float    rope_freq_swa   = 500000.0f;
    float    rms_eps         = 1e-5f;
    float    post_norm_eps   = 1e-8f; // Distinct epsilon for post-attn and post-FFN norms
    float    logit_scale     = 0.196116135f;
    float    logit_softcap   = 20.0f;
    uint32_t bos_token_id    = 200000;
    uint32_t eos_token_id    = 200001;
    uint32_t eot_token_id    = 200008;

    // [True, True, True, False] repeating across 52 layers (39 SWA-2048 + 13 Global)
    std::vector<bool> is_swa_layer;

    uint32_t n_global_layers() const {
        uint32_t g = 0;
        for (bool swa : is_swa_layer) {
            if (!swa) ++g;
        }
        return g;
    }

    static GlimmerConfig from_gguf(const GgufFile& f);
};

// Complete hyperparameters for DFlash-2 parallel block-diffusion drafter (block_size = 16)
struct DFlash2Config {
    uint32_t n_layers         = 5;
    uint32_t n_embd           = 6656;
    uint32_t n_ff             = 19968;
    uint32_t n_head           = 32;
    uint32_t n_head_kv        = 8;
    uint32_t head_dim         = 128;
    uint32_t block_size       = 16;
    uint32_t conv_kernel_size = 2;
    uint32_t conv_group_size  = 16;
    uint32_t selector_rank    = 256;
    uint32_t selector_top_k   = 16;
    uint32_t sliding_window   = 2048;
    uint32_t mask_token_id    = 201818;
    float    rope_freq_base   = 500000.0f;
    float    rms_eps          = 1e-5f;
    bool     causal_attn      = false;

    // Layer indices in target Muse Glimmer whose *input* residual is captured: [2, 14, 26, 38, 50]
    std::vector<int32_t> target_layers;

    static DFlash2Config from_gguf(const GgufFile& f);
};

// Rank-1 LoRA adapter pair (e.g. AtomicChat Uncensored LoRA: y += alpha * (x . a) * b)
struct Rank1LoraPair {
    const TensorInfo* a = nullptr; // [K, 1] F32
    const TensorInfo* b = nullptr; // [1, N] F32
    float scale = 1.0f;
    bool valid() const { return a != nullptr && b != nullptr; }
};

struct LayerWeights {
    const TensorInfo* attn_norm           = nullptr; // [n_embd] F32
    const TensorInfo* attn_q              = nullptr; // [n_embd, 4096] Q4_K
    const TensorInfo* attn_k              = nullptr; // [n_embd, 256]  Q4_K
    const TensorInfo* attn_v              = nullptr; // [n_embd, 256]  Q4_K
    const TensorInfo* attn_q_norm         = nullptr; // [128] F32
    const TensorInfo* attn_k_norm         = nullptr; // [128] F32
    const TensorInfo* attn_gate           = nullptr; // [n_embd, 4096] Q4_K (sigmoid output gate)
    const TensorInfo* attn_output         = nullptr; // [4096, n_embd] Q4_K
    const TensorInfo* post_attention_norm = nullptr; // [n_embd] F32 (eps = 1e-8)

    const TensorInfo* ffn_norm            = nullptr; // [n_embd] F32
    const TensorInfo* ffn_gate            = nullptr; // [n_embd, 19968] Q4_K
    const TensorInfo* ffn_up              = nullptr; // [n_embd, 19968] Q4_K
    const TensorInfo* ffn_down            = nullptr; // [19968, n_embd] Q4_K
    const TensorInfo* post_ffw_norm       = nullptr; // [n_embd] F32 (eps = 1e-8)

    // Optional fused rank-1 LoRA adapters (zero extra GEMM!)
    Rank1LoraPair lora_attn_out;
    Rank1LoraPair lora_ffn_down;
};

struct DFlash2LayerWeights {
    const TensorInfo* attn_norm      = nullptr; // [n_embd] F32
    const TensorInfo* attn_q         = nullptr; // [n_embd, 4096] Q4_K
    const TensorInfo* attn_k         = nullptr; // [n_embd, 1024] Q4_K
    const TensorInfo* attn_v         = nullptr; // [n_embd, 1024] Q4_K
    const TensorInfo* attn_q_norm    = nullptr; // [128] F32
    const TensorInfo* attn_k_norm    = nullptr; // [128] F32
    const TensorInfo* attn_output    = nullptr; // [4096, n_embd] Q4_K
    const TensorInfo* attn_conv_base = nullptr; // [n_embd, 2, 2] F32
    const TensorInfo* attn_conv_proj = nullptr; // [n_embd, 1664] BF16

    const TensorInfo* ffn_norm       = nullptr; // [n_embd] F32
    const TensorInfo* ffn_gate       = nullptr; // [n_embd, 19968] Q4_K
    const TensorInfo* ffn_up         = nullptr; // [n_embd, 19968] Q4_K
    const TensorInfo* ffn_down       = nullptr; // [19968, n_embd] Q4_K
    const TensorInfo* ffn_conv_base  = nullptr; // [n_embd, 2, 2] F32
    const TensorInfo* ffn_conv_proj  = nullptr; // [n_embd, 1664] BF16
};

} // namespace glint

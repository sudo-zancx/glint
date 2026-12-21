#import <Foundation/Foundation.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#import <Metal/Metal.h>

#include "glint/metal_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>

namespace glint {

namespace {

constexpr uint32_t kMaxBatchTokens  = 512;
constexpr uint32_t kSwaRingPad      = 2048; // 2048+2048 = 4096 (power-of-2 bitmask + 2k rollback!)
constexpr uint32_t kSplitKThreshold = 2048;
constexpr uint32_t kSplitKParts     = 16;

std::string read_file_str(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct Q4KMatParamsHost {
    uint64_t w_off;
    uint64_t lora_a_off;
    uint64_t lora_b_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t has_lora;
    float    lora_scale;
};

struct Q4KEmbedParamsHost {
    uint64_t w_off;
    uint64_t lora_a_off;
    uint64_t lora_b_off;
    uint32_t T;
    uint32_t K;
    uint32_t has_lora;
    float    lora_scale;
};

struct AttnParamsHost {
    uint64_t k_cache_off;
    uint64_t v_cache_off;
    uint64_t q_norm_off;
    uint64_t k_norm_off;
    uint32_t T;
    uint32_t pos0;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t swa_window;
    uint32_t is_causal;
    uint32_t rope_type;
    uint32_t num_splits;
    float    rope_base;
    float    rms_eps;
    float    kq_scale;
};

struct NormParamsHost {
    uint64_t w_off;
    uint32_t T;
    uint32_t D;
    uint32_t has_weight;
    float    eps;
};

struct SwiGluParamsHost {
    uint32_t T;
    uint32_t D_ff;
};

struct LogitCapParamsHost {
    uint32_t T;
    uint32_t V;
    float    scale;
    float    softcap;
};

struct CaptureParamsHost {
    uint32_t T;
    uint32_t D;
    uint32_t n_slots;
    uint32_t slot_idx;
};

struct DFlashConvParamsHost {
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t kernel_size;
    uint32_t group_size;
    uint32_t side;
};

struct DFlashTopKParamsHost {
    uint32_t n_rows;
    uint32_t vocab_size;
    uint32_t top_k;
    uint32_t n_chunks;
};

struct DualNormParamsHost {
    uint64_t w_post_off;
    uint64_t w_pre_off;
    uint64_t lora_b_off;
    uint32_t T;
    uint32_t D;
    uint32_t has_lora;
    uint32_t split_k;
    float    eps_post;
    float    eps_pre;
};

struct Q4KSplitKParamsHost {
    uint64_t w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t split_k;
};

struct SplitKRedParamsHost {
    uint32_t total;
    uint32_t split_k;
};

struct ArgmaxParamsHost {
    uint32_t T;
    uint32_t V;
};

struct Q4KQkvgParamsHost {
    uint64_t wq_off;
    uint64_t wk_off;
    uint64_t wv_off;
    uint64_t wg_off;
    uint32_t T;
    uint32_t K;
    uint32_t N_q;
    uint32_t N_kv;
    uint32_t N_g;
};

struct Q4KFfnSwigluParamsHost {
    uint64_t wg_off;
    uint64_t wu_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
};

struct DFlashLatticeBf16ParamsHost {
    uint64_t pred_off;
    uint64_t succ_off;
    uint32_t block_size;
    uint32_t top_k;
    uint32_t rank;
    int32_t  anchor_token;
    float    softcap;
    uint32_t apply_cap;
};

inline uint32_t pad_batch_for_mpp(uint32_t T) {
    if (T <= 1u) return 1u;
    if (T <= 32u) return ((T + 15u) / 16u) * 16u;
    return ((T + 63u) / 64u) * 64u;
}

} // namespace

struct MetalEngine::Impl {
    id<MTLDevice>               device = nil;
    id<MTLCommandQueue>         queue  = nil;
    std::mutex                  run_mtx;

    // Compiled compute pipelines (Apple Silicon Metal 4 MPP + fused kernels)
    id<MTLComputePipelineState> pso_q4k_gemv           = nil;
    id<MTLComputePipelineState> pso_q4k_gemv_f16       = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b16       = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b16_n32    = nil;
    id<MTLComputePipelineState> pso_q4k_sg1_splitk      = nil;
    id<MTLComputePipelineState> pso_q4k_n32_4sg_splitk  = nil;
    id<MTLComputePipelineState> pso_q4k_qkvg_sg1_splitk = nil;
    id<MTLComputePipelineState> pso_reduce_splitk_qkvg  = nil;
    id<MTLComputePipelineState> pso_q4k_swiglu_sg1         = nil;
    id<MTLComputePipelineState> pso_q4k_gate_up_sg1_splitk = nil;
    id<MTLComputePipelineState> pso_swiglu_splitk_reduce   = nil;
    id<MTLComputePipelineState> pso_bf16_direct_splitk     = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b64        = nil;
    id<MTLComputePipelineState> pso_rank1_lora         = nil;
    id<MTLComputePipelineState> pso_rank1_lora_f16     = nil;
    id<MTLComputePipelineState> pso_lora_dot_f16       = nil;
    id<MTLComputePipelineState> pso_q4k_embed          = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_b16      = nil;
    id<MTLComputePipelineState> pso_q4k_gemv_qkvg      = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b16_qkvg  = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b64_qkvg  = nil;
    id<MTLComputePipelineState> pso_q4k_gemv_swiglu    = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b16_swiglu = nil;
    id<MTLComputePipelineState> pso_q4k_gemm_b64_swiglu = nil;

    id<MTLComputePipelineState> pso_qk_norm_rope_kv        = nil;
    id<MTLComputePipelineState> pso_pack_q_gqa16           = nil;
    id<MTLComputePipelineState> pso_flash_attn_f32         = nil;
    id<MTLComputePipelineState> pso_flash_attn_f16         = nil;
    id<MTLComputePipelineState> pso_flash_splitk_part      = nil;
    id<MTLComputePipelineState> pso_flash_splitk_red       = nil;
    id<MTLComputePipelineState> pso_flash_attn_gqa16_mpp   = nil;
    id<MTLComputePipelineState> pso_flash_splitk_gqa16_mpp = nil;
    id<MTLComputePipelineState> pso_flash_prefill_q4_mpp   = nil;

    id<MTLComputePipelineState> pso_rms_norm           = nil;
    id<MTLComputePipelineState> pso_rms_norm_f16       = nil;
    id<MTLComputePipelineState> pso_rms_norm_f32_f16   = nil;
    id<MTLComputePipelineState> pso_post_norm_res      = nil;
    id<MTLComputePipelineState> pso_post_norm_res_lora = nil;
    id<MTLComputePipelineState> pso_post_pre_norm_f16  = nil;
    id<MTLComputePipelineState> pso_swiglu             = nil;
    id<MTLComputePipelineState> pso_swiglu_f16         = nil;
    id<MTLComputePipelineState> pso_logit_cap          = nil;
    id<MTLComputePipelineState> pso_add_residual       = nil;
    id<MTLComputePipelineState> pso_f32_to_f16_pad     = nil;
    id<MTLComputePipelineState> pso_capture_hidden     = nil;
    id<MTLComputePipelineState> pso_reduce_splitk      = nil;
    id<MTLComputePipelineState> pso_gpu_argmax         = nil;

    id<MTLComputePipelineState> pso_dflash_conv        = nil;
    id<MTLComputePipelineState> pso_dflash_conv_f16    = nil;
    id<MTLComputePipelineState> pso_dflash_conv_res    = nil;
    id<MTLComputePipelineState> pso_dflash_lattice     = nil;
    id<MTLComputePipelineState> pso_dflash_topk1       = nil;
    id<MTLComputePipelineState> pso_dflash_topk2       = nil;
    id<MTLComputePipelineState> pso_dflash_lattice_bf16 = nil;

    // Zero-copy mmap weight buffers
    id<MTLBuffer>               buf_base_weights       = nil;
    id<MTLBuffer>               buf_draft_weights      = nil;
    id<MTLBuffer>               buf_lora_weights       = nil;
    id<MTLBuffer>               buf_kv_cache           = nil;

    // Target activation scratch buffers (allocated once in load())
    id<MTLBuffer>               buf_tok_ids            = nil;
    id<MTLBuffer>               buf_x_f32              = nil;
    id<MTLBuffer>               buf_ffn_inp            = nil;
    id<MTLBuffer>               buf_x_norm_f16         = nil;
    id<MTLBuffer>               buf_q                  = nil;
    id<MTLBuffer>               buf_q_f16              = nil;
    id<MTLBuffer>               buf_k                  = nil;
    id<MTLBuffer>               buf_v                  = nil;
    id<MTLBuffer>               buf_attn_gate          = nil;
    id<MTLBuffer>               buf_attn_out_f16       = nil;
    id<MTLBuffer>               buf_proj_out           = nil;
    id<MTLBuffer>               buf_proj_part          = nil;
    id<MTLBuffer>               buf_qkvg_part          = nil;
    id<MTLBuffer>               buf_ffn_act_f16        = nil;
    id<MTLBuffer>               buf_splitk_o           = nil;
    id<MTLBuffer>               buf_splitk_ml          = nil;
    id<MTLBuffer>               buf_lora_coeffs        = nil;
    id<MTLBuffer>               buf_argmax_ids         = nil;
    id<MTLBuffer>               buf_logits             = nil;

    // DFlash-2 draft KV cache & scratch buffers
    id<MTLBuffer>               buf_draft_kv           = nil;
    id<MTLBuffer>               buf_cap_hidden_f16     = nil;
    id<MTLBuffer>               buf_df_inp_g_f32       = nil;
    id<MTLBuffer>               buf_df_inp_g_f16       = nil;
    id<MTLBuffer>               buf_df_conv_dyn        = nil;
    id<MTLBuffer>               buf_df_conv_tmp        = nil;
    id<MTLBuffer>               buf_df_gate            = nil;
    id<MTLBuffer>               buf_df_topk_part_ids   = nil;
    id<MTLBuffer>               buf_df_topk_part_vals  = nil;
    id<MTLBuffer>               buf_df_cand_ids        = nil;
    id<MTLBuffer>               buf_df_cand_unary      = nil;
    id<MTLBuffer>               buf_df_scores          = nil;

    uint64_t                    base_data_off          = 0;
    uint64_t                    draft_data_off         = 0;
    uint64_t                    lora_data_off          = 0;
    uint32_t                    draft_kv_cap           = 2048 + kSwaRingPad;
    size_t                      draft_kv_layer_stride  = 0;

    std::vector<LayerWeights>        base_layers;
    std::vector<DFlash2LayerWeights> draft_layers;
    const TensorInfo*                t_tok_embd        = nullptr;
    const TensorInfo*                t_output_norm     = nullptr;
    const TensorInfo*                t_output          = nullptr;
    Rank1LoraPair                    lora_tok_embd;

    // DFlash-2 non-layer tensors
    const TensorInfo*                t_df_fc           = nullptr;
    const TensorInfo*                t_df_enc_norm     = nullptr;
    const TensorInfo*                t_df_out_norm     = nullptr;
    const TensorInfo*                t_df_sel_hidden   = nullptr;
    const TensorInfo*                t_df_sel_prev     = nullptr;
    const TensorInfo*                t_df_sel_next     = nullptr;
    std::unordered_map<uint32_t, uint32_t> target_layer_to_slot;

    // Active KV session state (exact token prefix currently resident in GPU KV cache)
    std::vector<int32_t>             cached_tokens;
    bool                             draft_kv_synced   = false;
    struct SavedSlot {
        std::string          key;
        std::vector<int32_t> tokens;
        bool                 has_draft_kv = false;
        uint64_t             lru_tick = 0;
        bool                 on_nvme = false;
        std::vector<uint8_t> ram_kv;
        std::vector<uint8_t> ram_draft;
    };
    std::unordered_map<std::string, SavedSlot> saved_slots;
    uint64_t                                   slot_tick = 0;

    static std::string hash_session_prefix(const std::vector<int32_t>& toks, int32_t eot_id = 200008) {
        uint64_t h = 14695981039346656037ULL;
        auto mix_range = [&](size_t start, size_t count) {
            const size_t end = std::min(toks.size(), start + count);
            for (size_t i = start; i < end; ++i) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
                h *= 1099511628211ULL;
            }
        };
        // Mix initial system header + the first post-<|eot|> turn(s) so concurrent agents
        // sharing an identical multi-thousand-token system prompt get distinct stable keys!
        mix_range(0, 64);
        size_t first_eot = toks.size();
        for (size_t i = 1; i < toks.size(); ++i) {
            if (toks[i] == eot_id) { first_eot = i; break; }
        }
        if (first_eot < toks.size()) {
            h ^= 0x9e3779b97f4a7c15ULL;
            mix_range(first_eot, 256);
            // If message 1 is a short developer/workspace prompt, also mix message 2's opening tokens
            const size_t search_end = std::min(toks.size(), first_eot + 4096);
            for (size_t i = first_eot + 1; i < search_end; ++i) {
                if (toks[i] == eot_id) {
                    h ^= 0x517cc1b727220a95ULL;
                    mix_range(i, 128);
                    break;
                }
            }
        } else {
            mix_range(64, 64);
            if (toks.size() > 256) mix_range(toks.size() / 2, 128);
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "slot_%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }

    static uint32_t compute_safe_lcp(const std::vector<int32_t>& cached,
                                     const std::vector<int32_t>& prompt,
                                     uint32_t swa_window) {
        if (cached.empty() || prompt.size() <= 1) return 0;
        const uint32_t max_lcp = std::min<uint32_t>(
            static_cast<uint32_t>(cached.size()),
            static_cast<uint32_t>(prompt.size() - 1));
        uint32_t lcp = 0;
        while (lcp < max_lcp && cached[lcp] == prompt[lcp]) ++lcp;
        if (cached.size() > swa_window && (cached.size() - lcp) > kSwaRingPad) {
            return 0;
        }
        return lcp;
    }

    inline uint64_t boff(const TensorInfo* t) const { return base_data_off + t->offset; }
    inline uint64_t doff(const TensorInfo* t) const { return draft_data_off + t->offset; }
    inline uint64_t loff(const TensorInfo* t) const { return lora_data_off + t->offset; }

    id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, const char* fn, std::string* err) {
        NSError* ns_err = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (!f) {
            if (err) *err = std::string("Missing Metal kernel function: ") + fn;
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:f error:&ns_err];
        if (!pso) {
            if (err) *err = std::string("Failed pipeline ") + fn + ": " +
                            (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        return pso;
    }

    id<MTLLibrary> compile_file(const std::string& path, bool use_mpp, std::string* err) {
        std::string src = read_file_str(path);
        if (src.empty()) {
            if (err) *err = "Failed to read Metal shader: " + path;
            return nil;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (use_mpp) {
            opts.languageVersion = (MTLLanguageVersion)0x40000; // Metal 4.0 (Apple M5 MPP)
            opts.preprocessorMacros = @{ @"GLINT_HAS_MPP": @1 };
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
            opts.preprocessorMacros = @{ @"GLINT_HAS_MPP": @0 };
        }
        NSError* ce = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                                  options:opts
                                                    error:&ce];
        if (!lib) {
            if (err) *err = std::string("Metal compile error in ") + path + ": " +
                            (ce ? [[ce localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        return lib;
    }

    // Encode Q4_K matmul (auto-selects GEMV for T=1, MPP 16x64x64 for T<=32, MPP 64x64x64 for T>32)
    void encode_q4k_mm(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> w_buf,
                       uint64_t w_off,
                       id<MTLBuffer> x_f16,
                       uint64_t x_off,
                       id<MTLBuffer> y_f32,
                       uint64_t y_off,
                       const Rank1LoraPair* lora,
                       uint32_t T,
                       uint32_t K,
                       uint32_t N) {
        const bool use_lora = (lora != nullptr && lora->valid() && buf_lora_weights != nil);
        id<MTLBuffer> lbuf = use_lora ? buf_lora_weights : buf_tok_ids;
        Q4KMatParamsHost p{
            w_off,
            use_lora ? loff(lora->a) : 0ULL,
            use_lora ? loff(lora->b) : 0ULL,
            T, K, N,
            use_lora ? 1u : 0u,
            use_lora ? lora->scale : 0.0f
        };

        if (T == 1u) {
            [enc setComputePipelineState:pso_q4k_gemv_f16];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:x_f16 offset:x_off atIndex:1];
            [enc setBuffer:y_f32 offset:y_off atIndex:2];
            [enc setBuffer:lbuf  offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        if (T <= 32u) {
            if (pso_q4k_sg1_splitk != nil) {
                // Choose optimal M5 Max Split-K kernel based on matrix shape:
                //   lm_head (N>=65536): 1-SG 16x16x64 sk=1 (263 GB/s, zero reduction)
                //   ffn_down / fc (K>=16384, small N): 4-SG 16x32x64 sk=6 (254 GB/s, shares X across 32 rows)
                //   attn_output (K>=4096, small N): 1-SG 16x16x64 sk=4 (299 GB/s)
                uint32_t sk = 1u;
                if (N <= 8192u && y_off == 0ULL && buf_proj_part != nil && y_f32 != buf_proj_part) {
                    if (K >= 16384u) sk = 6u;
                    else if (K >= 4096u) sk = 4u;
                }
                Q4KSplitKParamsHost sp{w_off, T, K, N, sk};
                id<MTLBuffer> dst = (sk > 1u) ? buf_proj_part : y_f32;
                const bool use_n32_4sg = (K >= 16384u && N <= 8192u && sk > 1u && pso_q4k_n32_4sg_splitk != nil);
                [enc setComputePipelineState:(use_n32_4sg ? pso_q4k_n32_4sg_splitk : pso_q4k_sg1_splitk)];
                [enc setBuffer:w_buf offset:0 atIndex:0];
                [enc setBuffer:x_f16 offset:x_off atIndex:1];
                [enc setBuffer:dst   offset:(sk > 1u ? 0 : y_off) atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                if (use_n32_4sg) {
                    [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (T + 15u) / 16u, sk)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (T + 15u) / 16u, sk)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (sk > 1u) {
                    SplitKRedParamsHost rp{T * N, sk};
                    [enc setComputePipelineState:pso_reduce_splitk];
                    [enc setBuffer:buf_proj_part offset:0 atIndex:0];
                    [enc setBuffer:y_f32         offset:y_off atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((T * N / 4u) + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (pso_q4k_gemm_b16_n32 != nil) {
                [enc setComputePipelineState:pso_q4k_gemm_b16_n32];
                [enc setBuffer:w_buf offset:0 atIndex:0];
                [enc setBuffer:x_f16 offset:x_off atIndex:1];
                [enc setBuffer:y_f32 offset:y_off atIndex:2];
                [enc setBuffer:lbuf  offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (T + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_q4k_gemm_b16];
                [enc setBuffer:w_buf offset:0 atIndex:0];
                [enc setBuffer:x_f16 offset:x_off atIndex:1];
                [enc setBuffer:y_f32 offset:y_off atIndex:2];
                [enc setBuffer:lbuf  offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:pso_q4k_gemm_b64];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:x_f16 offset:x_off atIndex:1];
            [enc setBuffer:y_f32 offset:y_off atIndex:2];
            [enc setBuffer:lbuf  offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (use_lora) {
            [enc setComputePipelineState:pso_rank1_lora_f16];
            [enc setBuffer:x_f16 offset:x_off atIndex:0];
            [enc setBuffer:y_f32 offset:y_off atIndex:1];
            [enc setBuffer:lbuf  offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_bf16_mm_b16(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> w_buf,
                            uint64_t w_off,
                            id<MTLBuffer> x_f16,
                            id<MTLBuffer> y_f32,
                            uint32_t T,
                            uint32_t K,
                            uint32_t N) {
        if (pso_bf16_direct_splitk != nil && (K % 64u == 0u) && (N % 16u == 0u) &&
            buf_proj_part != nil && y_f32 != buf_proj_part) {
            uint32_t sk = (N <= 512u) ? 16u : ((N <= 2048u) ? 4u : 2u);
            const uint64_t part_cap = [buf_proj_part length];
            const uint64_t one_part = uint64_t(T) * uint64_t(N) * sizeof(float);
            while (sk > 1u && uint64_t(sk) * one_part > part_cap) {
                sk /= 2u;
            }
            Q4KSplitKParamsHost sp{w_off, T, K, N, sk};
            id<MTLBuffer> dst = (sk > 1u) ? buf_proj_part : y_f32;
            [enc setComputePipelineState:pso_bf16_direct_splitk];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:x_f16 offset:0 atIndex:1];
            [enc setBuffer:dst   offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (T + 15u) / 16u, sk)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (sk > 1u) {
                SplitKRedParamsHost rp{T * N, sk};
                [enc setComputePipelineState:pso_reduce_splitk];
                [enc setBuffer:buf_proj_part offset:0 atIndex:0];
                [enc setBuffer:y_f32         offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(((T * N / 4u) + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
        Q4KMatParamsHost p{w_off, 0, 0, T, K, N, 0, 0.0f};
        [enc setComputePipelineState:pso_bf16_gemm_b16];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:x_f16 offset:0 atIndex:1];
        [enc setBuffer:y_f32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Fused Q + K + V + optional Gate in 1 Metal 4 MPP dispatch
    void encode_q4k_qkvg(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> w_buf,
                         uint64_t wq_off,
                         uint64_t wk_off,
                         uint64_t wv_off,
                         uint64_t wg_off,
                         id<MTLBuffer> x_f16,
                         uint32_t T,
                         uint32_t K,
                         uint32_t N_q,
                         uint32_t N_kv,
                         uint32_t N_g) {
        const uint32_t total_n = N_q + 2u * N_kv + N_g;
        Q4KQkvgParamsHost p{wq_off, wk_off, wv_off, wg_off, T, K, N_q, N_kv, N_g};
        if (T == 1u) {
            [enc setComputePipelineState:pso_q4k_gemv_qkvg];
            [enc setBuffer:w_buf         offset:0 atIndex:0];
            [enc setBuffer:x_f16         offset:0 atIndex:1];
            [enc setBuffer:buf_q         offset:0 atIndex:2];
            [enc setBuffer:buf_k         offset:0 atIndex:3];
            [enc setBuffer:buf_v         offset:0 atIndex:4];
            [enc setBuffer:buf_attn_gate offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((total_n + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T <= 32u) {
            if (pso_q4k_qkvg_sg1_splitk != nil && buf_qkvg_part != nil && K >= 4096u) {
                const uint32_t sk = 4u;
                [enc setComputePipelineState:pso_q4k_qkvg_sg1_splitk];
                [enc setBuffer:w_buf         offset:0 atIndex:0];
                [enc setBuffer:x_f16         offset:0 atIndex:1];
                [enc setBuffer:buf_qkvg_part offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((total_n + 15u) / 16u, (T + 15u) / 16u, sk)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_reduce_splitk_qkvg];
                [enc setBuffer:buf_qkvg_part offset:0 atIndex:0];
                [enc setBuffer:buf_q         offset:0 atIndex:1];
                [enc setBuffer:buf_k         offset:0 atIndex:2];
                [enc setBuffer:buf_v         offset:0 atIndex:3];
                [enc setBuffer:buf_attn_gate offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc setBytes:&sk length:sizeof(sk) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(((total_n / 4u) + 255u) / 256u, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_q4k_gemm_b16_qkvg];
                [enc setBuffer:w_buf         offset:0 atIndex:0];
                [enc setBuffer:x_f16         offset:0 atIndex:1];
                [enc setBuffer:buf_q         offset:0 atIndex:2];
                [enc setBuffer:buf_k         offset:0 atIndex:3];
                [enc setBuffer:buf_v         offset:0 atIndex:4];
                [enc setBuffer:buf_attn_gate offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((total_n + 31u) / 32u, (T + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:pso_q4k_gemm_b64_qkvg];
            [enc setBuffer:w_buf         offset:0 atIndex:0];
            [enc setBuffer:x_f16         offset:0 atIndex:1];
            [enc setBuffer:buf_q         offset:0 atIndex:2];
            [enc setBuffer:buf_k         offset:0 atIndex:3];
            [enc setBuffer:buf_v         offset:0 atIndex:4];
            [enc setBuffer:buf_attn_gate offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((total_n + 63u) / 64u, (T + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Fused FFN Gate + Up + SwiGLU -> FP16 in 1 Metal 4 MPP dispatch (zero intermediate FFN DRAM!)
    void encode_q4k_swiglu(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> w_buf,
                           uint64_t wg_off,
                           uint64_t wu_off,
                           id<MTLBuffer> x_f16,
                           id<MTLBuffer> out_f16,
                           uint32_t T,
                           uint32_t K,
                           uint32_t N) {
        Q4KFfnSwigluParamsHost p{wg_off, wu_off, T, K, N};
        if (T == 1u) {
            [enc setComputePipelineState:pso_q4k_gemv_swiglu];
            [enc setBuffer:w_buf   offset:0 atIndex:0];
            [enc setBuffer:x_f16   offset:0 atIndex:1];
            [enc setBuffer:out_f16 offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T <= 32u) {
            if (pso_q4k_gate_up_sg1_splitk != nil && pso_swiglu_splitk_reduce != nil &&
                buf_proj_part != nil && (N % 4u == 0u)) {
                uint32_t sk = (T <= 16u) ? 3u : 2u;
                const uint64_t part_cap = [buf_proj_part length];
                const uint64_t two_parts = 2ULL * uint64_t(T) * uint64_t(N) * sizeof(float);
                while (sk > 1u && uint64_t(sk) * two_parts > part_cap) {
                    --sk;
                }
                if (uint64_t(sk) * two_parts <= part_cap) {
                    const uint32_t T_pad = ((T + 15u) / 16u) * 16u;
                    const uint32_t n4 = (T * N) / 4u;
                    const uint32_t n4_pad = (T_pad * N) / 4u;
                    [enc setComputePipelineState:pso_q4k_gate_up_sg1_splitk];
                    [enc setBuffer:w_buf         offset:0 atIndex:0];
                    [enc setBuffer:x_f16         offset:0 atIndex:1];
                    [enc setBuffer:buf_proj_part offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (T + 15u) / 16u, 2u * sk)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_swiglu_splitk_reduce];
                    [enc setBuffer:buf_proj_part offset:0 atIndex:0];
                    [enc setBuffer:out_f16       offset:0 atIndex:1];
                    [enc setBytes:&n4     length:sizeof(n4)     atIndex:2];
                    [enc setBytes:&n4_pad length:sizeof(n4_pad) atIndex:3];
                    [enc setBytes:&sk     length:sizeof(sk)     atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n4_pad + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
            }
            if (pso_q4k_swiglu_sg1 != nil) {
                [enc setComputePipelineState:pso_q4k_swiglu_sg1];
                [enc setBuffer:w_buf   offset:0 atIndex:0];
                [enc setBuffer:x_f16   offset:0 atIndex:1];
                [enc setBuffer:out_f16 offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (T + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_q4k_gemm_b16_swiglu];
                [enc setBuffer:w_buf   offset:0 atIndex:0];
                [enc setBuffer:x_f16   offset:0 atIndex:1];
                [enc setBuffer:out_f16 offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (T + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:pso_q4k_gemm_b64_swiglu];
            [enc setBuffer:w_buf   offset:0 atIndex:0];
            [enc setBuffer:x_f16   offset:0 atIndex:1];
            [enc setBuffer:out_f16 offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Encode full 52-layer Muse Glimmer 1.5 forward pass into a single encoder
    void encode_target_forward(id<MTLComputeCommandEncoder> enc,
                               const GlimmerConfig& cfg,
                               const KvCacheLayout& kv,
                               bool has_lora,
                               bool capture_draft,
                               uint32_t T,
                               uint32_t pos0,
                               uint32_t logits_mode) {
        // logits_mode: 0 = no logits (intermediate prefill chunk), 1 = last token only, 2 = all T tokens
        const uint32_t D    = cfg.n_embd;
        const uint32_t D_ff = cfg.n_ff;
        const uint32_t D_q  = cfg.n_head * cfg.head_dim;
        const uint32_t D_kv = cfg.n_head_kv * cfg.head_dim;
        const uint32_t T_pad = pad_batch_for_mpp(T);
        const float kq_scale = 1.0f / std::sqrt(float(cfg.head_dim));

        // 1. Token embedding lookup (+ optional rank-1 LoRA on token_embd)
        {
            const bool use_emb_lora = has_lora && lora_tok_embd.valid() && buf_lora_weights != nil;
            Q4KEmbedParamsHost ep{
                boff(t_tok_embd),
                use_emb_lora ? loff(lora_tok_embd.a) : 0ULL,
                use_emb_lora ? loff(lora_tok_embd.b) : 0ULL,
                T, D,
                use_emb_lora ? 1u : 0u,
                use_emb_lora ? lora_tok_embd.scale : 0.0f
            };
            [enc setComputePipelineState:pso_q4k_embed];
            [enc setBuffer:buf_base_weights offset:0 atIndex:0];
            [enc setBuffer:buf_tok_ids      offset:0 atIndex:1];
            [enc setBuffer:buf_x_f32        offset:0 atIndex:2];
            [enc setBuffer:(use_emb_lora ? buf_lora_weights : buf_tok_ids) offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256u, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 2. Muse Glimmer unweighted embedding RMSNorm (eps = 1e-5, no weight) in-place,
        //    plus layer 0 pre-attention norm -> FP16
        {
            NormParamsHost np{0ULL, T, D, 0u, cfg.rms_eps};
            [enc setComputePipelineState:pso_rms_norm];
            [enc setBuffer:buf_x_f32        offset:0 atIndex:0];
            [enc setBuffer:buf_base_weights offset:0 atIndex:1];
            [enc setBuffer:buf_x_f32        offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            NormParamsHost np0{boff(base_layers[0].attn_norm), T, D, 1u, cfg.rms_eps};
            [enc setComputePipelineState:pso_rms_norm_f16];
            [enc setBuffer:buf_x_f32        offset:0 atIndex:0];
            [enc setBuffer:buf_base_weights offset:0 atIndex:1];
            [enc setBuffer:buf_x_norm_f16   offset:0 atIndex:2];
            [enc setBytes:&np0 length:sizeof(np0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 3. All 52 Muse Glimmer layers (super-fused QKVGate + FFN-SwiGLU + DualNorm)
        for (uint32_t il = 0; il < cfg.n_layers; ++il) {
            const auto& L  = base_layers[il];
            const auto& sl = kv.layers[il];

            // Capture layer INPUT residual for DFlash-2 target_layers = [2, 14, 26, 38, 50]
            if (capture_draft) {
                auto it = target_layer_to_slot.find(il);
                if (it != target_layer_to_slot.end()) {
                    CaptureParamsHost cp{T, D, static_cast<uint32_t>(target_layer_to_slot.size()), it->second};
                    [enc setComputePipelineState:pso_capture_hidden];
                    [enc setBuffer:buf_x_f32          offset:0 atIndex:0];
                    [enc setBuffer:buf_cap_hidden_f16 offset:0 atIndex:1];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // Fused Q + K + V + Attention Output Gate (1 dispatch instead of 4!)
            encode_q4k_qkvg(enc, buf_base_weights,
                            boff(L.attn_q), boff(L.attn_k), boff(L.attn_v), boff(L.attn_gate),
                            buf_x_norm_f16, T, D, D_q, D_kv, D_q);

            // Fused QK-RMSNorm + NORM RoPE (rope_type = 0) + FP16 KV Cache Write
            const bool use_splitk = (!sl.is_swa && T <= 16u && (pos0 + T) >= kSplitKThreshold);
            AttnParamsHost ap{
                sl.k_offset,
                sl.v_offset,
                boff(L.attn_q_norm),
                boff(L.attn_k_norm),
                T,
                pos0,
                cfg.n_head,
                cfg.n_head_kv,
                cfg.head_dim,
                sl.capacity_toks,
                sl.is_swa ? cfg.sliding_window : 0u,
                1u, // is_causal
                sl.is_swa ? 0u : 2u, // SWA = NORM RoPE, Global = NoPE (per Muse Glimmer 1.5)
                use_splitk ? kSplitKParts : 1u,
                sl.is_swa ? cfg.rope_freq_swa : cfg.rope_freq_base,
                cfg.rms_eps,
                kq_scale
            };
            [enc setComputePipelineState:pso_qk_norm_rope_kv];
            [enc setBuffer:buf_q            offset:0 atIndex:0];
            [enc setBuffer:buf_k            offset:0 atIndex:1];
            [enc setBuffer:buf_v            offset:0 atIndex:2];
            [enc setBuffer:buf_kv_cache     offset:0 atIndex:3];
            [enc setBuffer:buf_base_weights offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head + cfg.n_head_kv, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // 16:1 GQA FlashAttention-2 + Sigmoid Output Gate -> FP16
            // Uses Apple Metal 4 MPP GQA-16 FA2 (16x KV DRAM reuse + M5 Neural Accelerators!)
            uint32_t has_gate = 1u;
            const bool can_mpp_gqa16 = (pso_flash_attn_gqa16_mpp != nil) &&
                                       (cfg.n_head / cfg.n_head_kv == 16u) &&
                                       (cfg.head_dim == 128u);
            if (use_splitk) {
                if (can_mpp_gqa16 && pso_flash_splitk_gqa16_mpp != nil) {
                    [enc setComputePipelineState:pso_flash_splitk_gqa16_mpp];
                    [enc setBuffer:buf_q         offset:0 atIndex:0];
                    [enc setBuffer:buf_kv_cache  offset:0 atIndex:1];
                    [enc setBuffer:buf_splitk_o  offset:0 atIndex:2];
                    [enc setBuffer:buf_splitk_ml offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head_kv, T, kSplitKParts)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_flash_splitk_part];
                    [enc setBuffer:buf_q         offset:0 atIndex:0];
                    [enc setBuffer:buf_kv_cache  offset:0 atIndex:1];
                    [enc setBuffer:buf_splitk_o  offset:0 atIndex:2];
                    [enc setBuffer:buf_splitk_ml offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, T, kSplitKParts)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc setComputePipelineState:pso_flash_splitk_red];
                [enc setBuffer:buf_splitk_o     offset:0 atIndex:0];
                [enc setBuffer:buf_splitk_ml    offset:0 atIndex:1];
                [enc setBuffer:buf_attn_gate    offset:0 atIndex:2];
                [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (can_mpp_gqa16 && T >= 64u && pso_flash_prefill_q4_mpp != nil && buf_q_f16 != nil) {
                const uint32_t T_pad4 = ((T + 3u) / 4u) * 4u;
                [enc setComputePipelineState:pso_pack_q_gqa16];
                [enc setBuffer:buf_q     offset:0 atIndex:0];
                [enc setBuffer:buf_q_f16 offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, T_pad4, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_flash_prefill_q4_mpp];
                [enc setBuffer:buf_q_f16        offset:0 atIndex:0];
                [enc setBuffer:buf_kv_cache     offset:0 atIndex:1];
                [enc setBuffer:buf_attn_gate    offset:0 atIndex:2];
                [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head_kv, T_pad4 / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (can_mpp_gqa16 && T >= 16u) {
                [enc setComputePipelineState:pso_flash_attn_gqa16_mpp];
                [enc setBuffer:buf_q            offset:0 atIndex:0];
                [enc setBuffer:buf_kv_cache     offset:0 atIndex:1];
                [enc setBuffer:buf_attn_gate    offset:0 atIndex:2];
                [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head_kv, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_flash_attn_f16];
                [enc setBuffer:buf_q            offset:0 atIndex:0];
                [enc setBuffer:buf_kv_cache     offset:0 atIndex:1];
                [enc setBuffer:buf_attn_gate    offset:0 atIndex:2];
                [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Attention Output projection + Fused Split-K L2 Reduction & Rank-1 LoRA into DualNorm!
            const bool fuse_attn_lora = (T > 1u) && has_lora && L.lora_attn_out.valid() && buf_lora_weights != nil;
            uint32_t attn_sk = 1u;
            id<MTLBuffer> attn_proj_buf = buf_proj_out;
            if (T > 1u && T <= 32u && pso_q4k_sg1_splitk != nil && buf_proj_part != nil) {
                attn_sk = 4u;
                attn_proj_buf = buf_proj_part;
                Q4KSplitKParamsHost sp{boff(L.attn_output), T, D_q, D, attn_sk};
                [enc setComputePipelineState:pso_q4k_sg1_splitk];
                [enc setBuffer:buf_base_weights offset:0 atIndex:0];
                [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:1];
                [enc setBuffer:buf_proj_part    offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, (T + 15u) / 16u, attn_sk)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                encode_q4k_mm(enc, buf_base_weights, boff(L.attn_output),
                              buf_attn_out_f16, 0, buf_proj_out, 0,
                              (T == 1u && has_lora) ? &L.lora_attn_out : nullptr, T, D_q, D);
            }
            if (fuse_attn_lora) {
                Q4KMatParamsHost lp{0ULL, loff(L.lora_attn_out.a), loff(L.lora_attn_out.b),
                                    T, D_q, D, 1u, L.lora_attn_out.scale};
                [enc setComputePipelineState:pso_lora_dot_f16];
                [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:0];
                [enc setBuffer:buf_lora_coeffs  offset:0 atIndex:1];
                [enc setBuffer:buf_lora_weights offset:0 atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Super-fused [Split-K + LoRA] + Post-Attn Norm(1e-8) + Residual + Pre-FFN Norm(1e-5) -> FP16
            {
                DualNormParamsHost dp{boff(L.post_attention_norm), boff(L.ffn_norm),
                                      fuse_attn_lora ? loff(L.lora_attn_out.b) : 0ULL,
                                      T, D, fuse_attn_lora ? 1u : 0u, attn_sk, cfg.post_norm_eps, cfg.rms_eps};
                [enc setComputePipelineState:pso_post_pre_norm_f16];
                [enc setBuffer:attn_proj_buf    offset:0 atIndex:0];
                [enc setBuffer:buf_x_f32        offset:0 atIndex:1];
                [enc setBuffer:buf_base_weights offset:0 atIndex:2];
                [enc setBuffer:buf_ffn_inp      offset:0 atIndex:3];
                [enc setBuffer:buf_x_norm_f16   offset:0 atIndex:4];
                [enc setBuffer:buf_lora_coeffs  offset:0 atIndex:5];
                [enc setBuffer:(fuse_attn_lora ? buf_lora_weights : buf_tok_ids) offset:0 atIndex:6];
                [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Super-fused FFN Gate + Up + SwiGLU -> FP16 (1 dispatch, 2 KiB SRAM, zero intermediate DRAM!)
            encode_q4k_swiglu(enc, buf_base_weights, boff(L.ffn_gate), boff(L.ffn_up),
                              buf_x_norm_f16, buf_ffn_act_f16, T, D, D_ff);

            const bool fuse_ffn_lora = (T > 1u) && has_lora && L.lora_ffn_down.valid() && buf_lora_weights != nil;
            uint32_t ffn_sk = 1u;
            id<MTLBuffer> ffn_proj_buf = buf_proj_out;
            if (T > 1u && T <= 32u && (pso_q4k_n32_4sg_splitk != nil || pso_q4k_sg1_splitk != nil) && buf_proj_part != nil) {
                ffn_sk = 6u; // 4-SG 16x32x64 Split-K: 254 GB/s on M5 Max!
                ffn_proj_buf = buf_proj_part;
                Q4KSplitKParamsHost sp{boff(L.ffn_down), T, D_ff, D, ffn_sk};
                const bool use_n32_4sg = (pso_q4k_n32_4sg_splitk != nil);
                [enc setComputePipelineState:(use_n32_4sg ? pso_q4k_n32_4sg_splitk : pso_q4k_sg1_splitk)];
                [enc setBuffer:buf_base_weights offset:0 atIndex:0];
                [enc setBuffer:buf_ffn_act_f16  offset:0 atIndex:1];
                [enc setBuffer:buf_proj_part    offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                if (use_n32_4sg) {
                    [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, (T + 15u) / 16u, ffn_sk)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, (T + 15u) / 16u, ffn_sk)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            } else {
                encode_q4k_mm(enc, buf_base_weights, boff(L.ffn_down),
                              buf_ffn_act_f16, 0, buf_proj_out, 0,
                              (T == 1u && has_lora) ? &L.lora_ffn_down : nullptr, T, D_ff, D);
            }
            if (fuse_ffn_lora) {
                Q4KMatParamsHost lp{0ULL, loff(L.lora_ffn_down.a), loff(L.lora_ffn_down.b),
                                    T, D_ff, D, 1u, L.lora_ffn_down.scale};
                [enc setComputePipelineState:pso_lora_dot_f16];
                [enc setBuffer:buf_ffn_act_f16  offset:0 atIndex:0];
                [enc setBuffer:buf_lora_coeffs  offset:0 atIndex:1];
                [enc setBuffer:buf_lora_weights offset:0 atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Super-fused [Split-K + LoRA] + Post-FFN Norm(1e-8) + Residual + Next Layer Pre-Attn Norm(1e-5)
            if (il + 1u < cfg.n_layers) {
                DualNormParamsHost dp{boff(L.post_ffw_norm), boff(base_layers[il + 1u].attn_norm),
                                      fuse_ffn_lora ? loff(L.lora_ffn_down.b) : 0ULL,
                                      T, D, fuse_ffn_lora ? 1u : 0u, ffn_sk, cfg.post_norm_eps, cfg.rms_eps};
                [enc setComputePipelineState:pso_post_pre_norm_f16];
                [enc setBuffer:ffn_proj_buf     offset:0 atIndex:0];
                [enc setBuffer:buf_ffn_inp      offset:0 atIndex:1];
                [enc setBuffer:buf_base_weights offset:0 atIndex:2];
                [enc setBuffer:buf_x_f32        offset:0 atIndex:3];
                [enc setBuffer:buf_x_norm_f16   offset:0 atIndex:4];
                [enc setBuffer:buf_lora_coeffs  offset:0 atIndex:5];
                [enc setBuffer:(fuse_ffn_lora ? buf_lora_weights : buf_tok_ids) offset:0 atIndex:6];
                [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                DualNormParamsHost dp{boff(L.post_ffw_norm), 0ULL,
                                      fuse_ffn_lora ? loff(L.lora_ffn_down.b) : 0ULL,
                                      T, D, fuse_ffn_lora ? 1u : 0u, ffn_sk, cfg.post_norm_eps, cfg.rms_eps};
                [enc setComputePipelineState:pso_post_norm_res_lora];
                [enc setBuffer:ffn_proj_buf     offset:0 atIndex:0];
                [enc setBuffer:buf_ffn_inp      offset:0 atIndex:1];
                [enc setBuffer:buf_base_weights offset:0 atIndex:2];
                [enc setBuffer:buf_x_f32        offset:0 atIndex:3];
                [enc setBuffer:buf_lora_coeffs  offset:0 atIndex:4];
                [enc setBuffer:(fuse_ffn_lora ? buf_lora_weights : buf_tok_ids) offset:0 atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 4. Final RMSNorm + LM Head + Logit Softcap (or GPU Argmax for greedy B=16 verify!)
        if (logits_mode != 0u) {
            const bool all_rows = (logits_mode == 2u || logits_mode == 3u);
            const uint32_t n_out = all_rows ? T : 1u;
            const uint32_t n_out_pad = pad_batch_for_mpp(n_out);
            const uint64_t x_src_off = all_rows ? 0ULL : (uint64_t(T - 1u) * D * sizeof(float));

            {
                NormParamsHost np{boff(t_output_norm), n_out, D, 1u, cfg.rms_eps};
                [enc setComputePipelineState:pso_rms_norm_f16];
                [enc setBuffer:buf_x_f32        offset:x_src_off atIndex:0];
                [enc setBuffer:buf_base_weights offset:0 atIndex:1];
                [enc setBuffer:buf_x_norm_f16   offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_out_pad, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_q4k_mm(enc, buf_base_weights, boff(t_output),
                          buf_x_norm_f16, 0, buf_logits, 0, nullptr, n_out, D, cfg.vocab_size);

            if (logits_mode == 3u) {
                // Greedy GPU argmax: skips 13 MB softcap RMW + 1.2ms CPU vocab scan!
                ArgmaxParamsHost ap{n_out, cfg.vocab_size};
                [enc setComputePipelineState:pso_gpu_argmax];
                [enc setBuffer:buf_logits     offset:0 atIndex:0];
                [enc setBuffer:buf_argmax_ids offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                LogitCapParamsHost lp{n_out, cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap};
                const uint32_t tot = n_out * cfg.vocab_size;
                [enc setComputePipelineState:pso_logit_cap];
                [enc setBuffer:buf_logits offset:0 atIndex:0];
                [enc setBytes:&lp length:sizeof(lp) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    }

    // Encode DFlash-2 KV injection from buf_cap_hidden_f16 (rows [0..M-1]) into buf_draft_kv at [pos0..pos0+M-1]
    void encode_draft_inject(id<MTLComputeCommandEncoder> enc,
                             const DFlash2Config& dcfg,
                             uint32_t M,
                             uint32_t pos0) {
        if (M == 0u) return;
        const uint32_t D      = dcfg.n_embd;
        const uint32_t D_enc  = static_cast<uint32_t>(dcfg.target_layers.size()) * D;
        const uint32_t D_kv   = dcfg.n_head_kv * dcfg.head_dim;
        const uint32_t M_pad  = pad_batch_for_mpp(M);
        const float kq_scale  = 1.0f / std::sqrt(float(dcfg.head_dim));

        // fc.weight [33280 -> 6656] Q4_K
        encode_q4k_mm(enc, buf_draft_weights, doff(t_df_fc),
                      buf_cap_hidden_f16, 0, buf_df_inp_g_f32, 0, nullptr, M, D_enc, D);

        // enc.output_norm -> FP16
        {
            NormParamsHost np{doff(t_df_enc_norm), M, D, 1u, dcfg.rms_eps};
            [enc setComputePipelineState:pso_rms_norm_f16];
            [enc setBuffer:buf_df_inp_g_f32  offset:0 atIndex:0];
            [enc setBuffer:buf_draft_weights offset:0 atIndex:1];
            [enc setBuffer:buf_df_inp_g_f16  offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        for (uint32_t il = 0; il < dcfg.n_layers; ++il) {
            const auto& DL = draft_layers[il];
            // Fused K + V projection in 1 dispatch instead of 2!
            encode_q4k_qkvg(enc, buf_draft_weights, 0ULL, doff(DL.attn_k), doff(DL.attn_v), 0ULL,
                            buf_df_inp_g_f16, M, D, 0u, D_kv, 0u);

            const uint64_t k_off = uint64_t(il) * draft_kv_layer_stride * 2ULL;
            const uint64_t v_off = k_off + draft_kv_layer_stride;
            AttnParamsHost ap{
                k_off, v_off,
                doff(DL.attn_q_norm),
                doff(DL.attn_k_norm),
                M, pos0,
                0u, // n_head = 0 -> K/V-only injection!
                dcfg.n_head_kv,
                dcfg.head_dim,
                draft_kv_cap,
                dcfg.sliding_window,
                0u, // non-causal
                1u, // rope_type = NEOX (DFlash-2)
                1u,
                dcfg.rope_freq_base,
                dcfg.rms_eps,
                kq_scale
            };
            [enc setComputePipelineState:pso_qk_norm_rope_kv];
            [enc setBuffer:buf_q             offset:0 atIndex:0];
            [enc setBuffer:buf_k             offset:0 atIndex:1];
            [enc setBuffer:buf_v             offset:0 atIndex:2];
            [enc setBuffer:buf_draft_kv      offset:0 atIndex:3];
            [enc setBuffer:buf_draft_weights offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(dcfg.n_head_kv, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Encode full 5-layer DFlash-2 block=16 diffusion draft + top-16 + BF16 pairwise lattice scorer
    void encode_draft_block(id<MTLComputeCommandEncoder> enc,
                            const GlimmerConfig& cfg,
                            const DFlash2Config& dcfg,
                            int32_t anchor_tok,
                            uint32_t pos0) {
        const uint32_t B      = dcfg.block_size; // 16
        const uint32_t D      = dcfg.n_embd;     // 6656
        const uint32_t D_ff   = dcfg.n_ff;       // 19968
        const uint32_t D_q    = dcfg.n_head * dcfg.head_dim;    // 4096
        const uint32_t D_kv   = dcfg.n_head_kv * dcfg.head_dim; // 1024
        const uint32_t D_conv = 2u * dcfg.conv_kernel_size * (D / dcfg.conv_group_size); // 1664
        const float kq_scale  = 1.0f / std::sqrt(float(dcfg.head_dim));

        // 1. Raw target token embeddings for [anchor, MASK, ..., MASK] (no LoRA, no embd norm)
        {
            Q4KEmbedParamsHost ep{boff(t_tok_embd), 0, 0, B, D, 0u, 0.0f};
            [enc setComputePipelineState:pso_q4k_embed];
            [enc setBuffer:buf_base_weights offset:0 atIndex:0];
            [enc setBuffer:buf_tok_ids      offset:0 atIndex:1];
            [enc setBuffer:buf_x_f32        offset:0 atIndex:2];
            [enc setBuffer:buf_tok_ids      offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256u, B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 2. Five DFlash-2 block-diffusion layers
        for (uint32_t il = 0; il < dcfg.n_layers; ++il) {
            const auto& DL = draft_layers[il];

            // Fused Pre-attn norm -> writes BOTH F32 (buf_df_conv_tmp) and F16 (buf_x_norm_f16) in 1 dispatch!
            {
                NormParamsHost np{doff(DL.attn_norm), B, D, 1u, dcfg.rms_eps};
                [enc setComputePipelineState:pso_rms_norm_f32_f16];
                [enc setBuffer:buf_x_f32         offset:0 atIndex:0];
                [enc setBuffer:buf_draft_weights offset:0 atIndex:1];
                [enc setBuffer:buf_df_conv_tmp   offset:0 atIndex:2];
                [enc setBuffer:buf_x_norm_f16    offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Dynamic attn conv1d (side = 0) -> direct FP16 output (eliminates f32_to_f16_pad!)
            encode_bf16_mm_b16(enc, buf_draft_weights, doff(DL.attn_conv_proj),
                               buf_x_norm_f16, buf_df_conv_dyn, B, D, D_conv);
            {
                DFlashConvParamsHost cp{B, D, dcfg.conv_kernel_size, dcfg.conv_group_size, 0u};
                [enc setComputePipelineState:pso_dflash_conv_f16];
                [enc setBuffer:buf_df_conv_tmp   offset:0 atIndex:0];
                [enc setBuffer:buf_df_conv_dyn   offset:0 atIndex:1];
                [enc setBuffer:buf_draft_weights offset:doff(DL.attn_conv_base) atIndex:2];
                [enc setBuffer:buf_x_norm_f16    offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Fused Q + K + V projections (1 dispatch instead of 3!)
            encode_q4k_qkvg(enc, buf_draft_weights,
                            doff(DL.attn_q), doff(DL.attn_k), doff(DL.attn_v), 0ULL,
                            buf_x_norm_f16, B, D, D_q, D_kv, 0u);

            // QK-norm + NEOX RoPE + temporary block KV write -> non-causal SWA attention
            const uint64_t k_off = uint64_t(il) * draft_kv_layer_stride * 2ULL;
            const uint64_t v_off = k_off + draft_kv_layer_stride;
            AttnParamsHost ap{
                k_off, v_off,
                doff(DL.attn_q_norm),
                doff(DL.attn_k_norm),
                B, pos0,
                dcfg.n_head,
                dcfg.n_head_kv,
                dcfg.head_dim,
                draft_kv_cap,
                dcfg.sliding_window,
                dcfg.causal_attn ? 1u : 0u, // non-causal (0)
                1u, // rope_type = NEOX
                1u,
                dcfg.rope_freq_base,
                dcfg.rms_eps,
                kq_scale
            };
            [enc setComputePipelineState:pso_qk_norm_rope_kv];
            [enc setBuffer:buf_q             offset:0 atIndex:0];
            [enc setBuffer:buf_k             offset:0 atIndex:1];
            [enc setBuffer:buf_v             offset:0 atIndex:2];
            [enc setBuffer:buf_draft_kv      offset:0 atIndex:3];
            [enc setBuffer:buf_draft_weights offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(dcfg.n_head + dcfg.n_head_kv, B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            uint32_t has_gate = 0u;
            [enc setComputePipelineState:pso_flash_attn_f16];
            [enc setBuffer:buf_q            offset:0 atIndex:0];
            [enc setBuffer:buf_draft_kv     offset:0 atIndex:1];
            [enc setBuffer:buf_q            offset:0 atIndex:2];
            [enc setBuffer:buf_attn_out_f16 offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(dcfg.n_head, B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Attn output + fused dynamic conv1d (side = 1) + residual add in 1 dispatch!
            encode_q4k_mm(enc, buf_draft_weights, doff(DL.attn_output),
                          buf_attn_out_f16, 0, buf_proj_out, 0, nullptr, B, D_q, D);
            {
                DFlashConvParamsHost cp{B, D, dcfg.conv_kernel_size, dcfg.conv_group_size, 1u};
                [enc setComputePipelineState:pso_dflash_conv_res];
                [enc setBuffer:buf_proj_out      offset:0 atIndex:0];
                [enc setBuffer:buf_df_conv_dyn   offset:0 atIndex:1];
                [enc setBuffer:buf_draft_weights offset:doff(DL.attn_conv_base) atIndex:2];
                [enc setBuffer:buf_x_f32         offset:0 atIndex:3];
                [enc setBuffer:buf_ffn_inp       offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Fused Pre-FFN norm -> F32 + F16 in 1 dispatch!
            {
                NormParamsHost np{doff(DL.ffn_norm), B, D, 1u, dcfg.rms_eps};
                [enc setComputePipelineState:pso_rms_norm_f32_f16];
                [enc setBuffer:buf_ffn_inp       offset:0 atIndex:0];
                [enc setBuffer:buf_draft_weights offset:0 atIndex:1];
                [enc setBuffer:buf_df_conv_tmp   offset:0 atIndex:2];
                [enc setBuffer:buf_x_norm_f16    offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_bf16_mm_b16(enc, buf_draft_weights, doff(DL.ffn_conv_proj),
                               buf_x_norm_f16, buf_df_conv_dyn, B, D, D_conv);
            {
                DFlashConvParamsHost cp{B, D, dcfg.conv_kernel_size, dcfg.conv_group_size, 0u};
                [enc setComputePipelineState:pso_dflash_conv_f16];
                [enc setBuffer:buf_df_conv_tmp   offset:0 atIndex:0];
                [enc setBuffer:buf_df_conv_dyn   offset:0 atIndex:1];
                [enc setBuffer:buf_draft_weights offset:doff(DL.ffn_conv_base) atIndex:2];
                [enc setBuffer:buf_x_norm_f16    offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Fused SwiGLU FFN + fused dynamic conv1d (side = 1) + residual add
            encode_q4k_swiglu(enc, buf_draft_weights, doff(DL.ffn_gate), doff(DL.ffn_up),
                              buf_x_norm_f16, buf_ffn_act_f16, B, D, D_ff);
            encode_q4k_mm(enc, buf_draft_weights, doff(DL.ffn_down), buf_ffn_act_f16, 0, buf_proj_out, 0, nullptr, B, D_ff, D);

            {
                DFlashConvParamsHost cp{B, D, dcfg.conv_kernel_size, dcfg.conv_group_size, 1u};
                [enc setComputePipelineState:pso_dflash_conv_res];
                [enc setBuffer:buf_proj_out      offset:0 atIndex:0];
                [enc setBuffer:buf_df_conv_dyn   offset:0 atIndex:1];
                [enc setBuffer:buf_draft_weights offset:doff(DL.ffn_conv_base) atIndex:2];
                [enc setBuffer:buf_ffn_inp       offset:0 atIndex:3];
                [enc setBuffer:buf_x_f32         offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 3. Final draft norm -> FP16 -> shared target LM head (raw logits) + selector gate
        {
            NormParamsHost np{doff(t_df_out_norm), B, D, 1u, dcfg.rms_eps};
            [enc setComputePipelineState:pso_rms_norm_f16];
            [enc setBuffer:buf_x_f32         offset:0 atIndex:0];
            [enc setBuffer:buf_draft_weights offset:0 atIndex:1];
            [enc setBuffer:buf_x_norm_f16    offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Shared LM head from base model (no softcap for DFlash-2 Muse Glimmer drafter)
        encode_q4k_mm(enc, buf_base_weights, boff(t_output),
                      buf_x_norm_f16, 0, buf_logits, 0, nullptr, B, D, cfg.vocab_size);

        // Selector hidden gate [6656 -> 256] BF16
        encode_bf16_mm_b16(enc, buf_draft_weights, doff(t_df_sel_hidden),
                           buf_x_norm_f16, buf_df_gate, B, D, dcfg.selector_rank);

        // GPU Exact Top-16 for positions 1..B-1
        {
            const uint32_t n_chunks = 64u;
            DFlashTopKParamsHost tkp{B - 1u, cfg.vocab_size, dcfg.selector_top_k, n_chunks};
            [enc setComputePipelineState:pso_dflash_topk1];
            [enc setBuffer:buf_logits            offset:0 atIndex:0];
            [enc setBuffer:buf_df_topk_part_ids  offset:0 atIndex:1];
            [enc setBuffer:buf_df_topk_part_vals offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_chunks, B - 1u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_dflash_topk2];
            [enc setBuffer:buf_df_topk_part_ids  offset:0 atIndex:0];
            [enc setBuffer:buf_df_topk_part_vals offset:0 atIndex:1];
            [enc setBuffer:buf_df_cand_ids       offset:0 atIndex:2];
            [enc setBuffer:buf_df_cand_unary     offset:0 atIndex:3];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, B - 1u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // GPU Direct BF16 Pairwise Lattice Scorer
        {
            DFlashLatticeBf16ParamsHost lp{
                doff(t_df_sel_prev),
                doff(t_df_sel_next),
                B,
                dcfg.selector_top_k,
                dcfg.selector_rank,
                anchor_tok,
                0.0f,
                0u
            };
            [enc setComputePipelineState:pso_dflash_lattice_bf16];
            [enc setBuffer:buf_draft_weights offset:0 atIndex:0];
            [enc setBuffer:buf_df_cand_ids   offset:0 atIndex:1];
            [enc setBuffer:buf_df_cand_unary offset:0 atIndex:2];
            [enc setBuffer:buf_df_gate       offset:0 atIndex:3];
            [enc setBuffer:buf_df_scores     offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(dcfg.selector_top_k, dcfg.selector_top_k, B - 1u)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
};

MetalEngine::MetalEngine() : impl_(std::make_unique<Impl>()) {}
MetalEngine::~MetalEngine() = default;

bool MetalEngine::init_metal(const std::string& kernel_dir, bool allow_mpp, std::string* err) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            if (err) *err = "No Apple Metal GPU device found";
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            if (err) *err = "Failed to create MTLCommandQueue";
            return false;
        }

        dev_info_.name = [[impl_->device name] UTF8String];
        dev_info_.recommended_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
        dev_info_.max_buffer_bytes = [impl_->device maxBufferLength];
        dev_info_.unified_memory = [impl_->device hasUnifiedMemory];

        bool mpp_ok = false;
        if (allow_mpp) {
            MTLCompileOptions* probe = [[MTLCompileOptions alloc] init];
            probe.languageVersion = (MTLLanguageVersion)0x40000;
            NSString* probe_src =
                @"#include <metal_stdlib>\n"
                 "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                 "using namespace metal;\n"
                 "using namespace mpp::tensor_ops;\n"
                 "kernel void glint_mpp_probe(device float* out [[buffer(0)]]) { out[0] = 1.0f; }\n";
            NSError* pe = nil;
            id<MTLLibrary> plib = [impl_->device newLibraryWithSource:probe_src options:probe error:&pe];
            mpp_ok = (plib != nil);
        }
        dev_info_.metal4_mpp_active = mpp_ok;

        auto t0 = std::chrono::steady_clock::now();

        id<MTLLibrary> lib_q4k  = impl_->compile_file(kernel_dir + "/q4k_gemm.metal", mpp_ok, err);
        if (!lib_q4k) return false;
        id<MTLLibrary> lib_attn = impl_->compile_file(kernel_dir + "/attention.metal", mpp_ok, err);
        if (!lib_attn) return false;
        id<MTLLibrary> lib_norm = impl_->compile_file(kernel_dir + "/norms_ffn.metal", false, err);
        if (!lib_norm) return false;
        id<MTLLibrary> lib_df2  = impl_->compile_file(kernel_dir + "/dflash2.metal", false, err);
        if (!lib_df2) return false;

        impl_->pso_q4k_gemv            = impl_->make_pso(lib_q4k,  "q4k_gemv_f32", err);
        impl_->pso_q4k_gemv_f16        = impl_->make_pso(lib_q4k,  "q4k_gemv_f16_f32", err);
        impl_->pso_q4k_gemm_b16        = impl_->make_pso(lib_q4k,  "q4k_gemm_b16_f32", err);
        impl_->pso_q4k_gemm_b16_n32    = impl_->make_pso(lib_q4k,  "q4k_gemm_b16_n32_f32", err);
        if (mpp_ok) {
            impl_->pso_q4k_sg1_splitk      = impl_->make_pso(lib_q4k, "q4k_gemm_b16_n16_sg1_splitk_f32", err);
            impl_->pso_q4k_n32_4sg_splitk  = impl_->make_pso(lib_q4k, "q4k_gemm_b16_n32_4sg_splitk_f32", err);
            impl_->pso_q4k_qkvg_sg1_splitk = impl_->make_pso(lib_q4k, "q4k_gemm_b16_qkvg_sg1_splitk_f32", err);
            impl_->pso_reduce_splitk_qkvg  = impl_->make_pso(lib_q4k, "reduce_splitk_qkvg_f32", err);
            impl_->pso_q4k_swiglu_sg1         = impl_->make_pso(lib_q4k, "q4k_gemm_b16_swiglu_sg1_f16", err);
            impl_->pso_q4k_gate_up_sg1_splitk = impl_->make_pso(lib_q4k, "q4k_gemm_b16_gate_up_sg1_splitk_f32", err);
            impl_->pso_swiglu_splitk_reduce   = impl_->make_pso(lib_q4k, "swiglu_splitk_reduce_f32_to_f16", err);
            impl_->pso_bf16_direct_splitk     = impl_->make_pso(lib_q4k, "bf16_gemm_b16_direct_splitk_f32", err);
            if (!impl_->pso_q4k_sg1_splitk || !impl_->pso_q4k_n32_4sg_splitk ||
                !impl_->pso_q4k_qkvg_sg1_splitk || !impl_->pso_reduce_splitk_qkvg ||
                !impl_->pso_q4k_swiglu_sg1 || !impl_->pso_q4k_gate_up_sg1_splitk ||
                !impl_->pso_swiglu_splitk_reduce || !impl_->pso_bf16_direct_splitk) return false;
        }
        impl_->pso_q4k_gemm_b64        = impl_->make_pso(lib_q4k,  "q4k_gemm_b64_f32", err);
        impl_->pso_rank1_lora          = impl_->make_pso(lib_q4k,  "apply_rank1_lora_f32", err);
        impl_->pso_rank1_lora_f16      = impl_->make_pso(lib_q4k,  "apply_rank1_lora_f16_f32", err);
        impl_->pso_lora_dot_f16        = impl_->make_pso(lib_q4k,  "lora_dot_f16", err);
        impl_->pso_q4k_embed           = impl_->make_pso(lib_q4k,  "q4k_embed_lookup_f32", err);
        impl_->pso_bf16_gemm_b16       = impl_->make_pso(lib_q4k,  "bf16_gemm_b16_f32", err);
        impl_->pso_q4k_gemv_qkvg       = impl_->make_pso(lib_q4k,  "q4k_gemv_f16_qkvg_f32", err);
        impl_->pso_q4k_gemm_b16_qkvg   = impl_->make_pso(lib_q4k,  "q4k_gemm_b16_qkvg_f32", err);
        impl_->pso_q4k_gemm_b64_qkvg   = impl_->make_pso(lib_q4k,  "q4k_gemm_b64_qkvg_f32", err);
        impl_->pso_q4k_gemv_swiglu     = impl_->make_pso(lib_q4k,  "q4k_gemv_f16_swiglu_f16", err);
        impl_->pso_q4k_gemm_b16_swiglu = impl_->make_pso(lib_q4k,  "q4k_gemm_b16_swiglu_f16", err);
        impl_->pso_q4k_gemm_b64_swiglu = impl_->make_pso(lib_q4k,  "q4k_gemm_b64_swiglu_f16", err);

        impl_->pso_qk_norm_rope_kv     = impl_->make_pso(lib_attn, "qk_norm_rope_write_kv_f32", err);
        impl_->pso_flash_attn_f32      = impl_->make_pso(lib_attn, "flash_attn_gated_gqa_f32", err);
        impl_->pso_flash_attn_f16      = impl_->make_pso(lib_attn, "flash_attn_gated_gqa_f16", err);
        impl_->pso_flash_splitk_part   = impl_->make_pso(lib_attn, "flash_attn_splitk_part_f32", err);
        impl_->pso_flash_splitk_red    = impl_->make_pso(lib_attn, "flash_attn_splitk_reduce_f16", err);
        if (mpp_ok) {
            impl_->pso_pack_q_gqa16           = impl_->make_pso(lib_attn, "pack_q_gqa16_f16", err);
            impl_->pso_flash_attn_gqa16_mpp   = impl_->make_pso(lib_attn, "flash_attn_gqa16_mpp_f16", err);
            impl_->pso_flash_splitk_gqa16_mpp = impl_->make_pso(lib_attn, "flash_attn_gqa16_mpp_splitk_part_f32", err);
            impl_->pso_flash_prefill_q4_mpp   = impl_->make_pso(lib_attn, "flash_attn_prefill_gqa16_q4_mpp_f16", err);
            if (!impl_->pso_pack_q_gqa16 || !impl_->pso_flash_attn_gqa16_mpp ||
                !impl_->pso_flash_splitk_gqa16_mpp || !impl_->pso_flash_prefill_q4_mpp) return false;
        }

        impl_->pso_rms_norm            = impl_->make_pso(lib_norm, "rms_norm_f32", err);
        impl_->pso_rms_norm_f16        = impl_->make_pso(lib_norm, "rms_norm_f32_to_f16", err);
        impl_->pso_rms_norm_f32_f16    = impl_->make_pso(lib_norm, "rms_norm_f32_and_f16", err);
        impl_->pso_post_norm_res       = impl_->make_pso(lib_norm, "post_norm_residual_add_f32", err);
        impl_->pso_post_norm_res_lora  = impl_->make_pso(lib_norm, "post_norm_res_lora_f32", err);
        impl_->pso_post_pre_norm_f16   = impl_->make_pso(lib_norm, "post_norm_res_and_prenorm_f16", err);
        impl_->pso_swiglu              = impl_->make_pso(lib_norm, "swiglu_f32", err);
        impl_->pso_swiglu_f16          = impl_->make_pso(lib_norm, "swiglu_f32_to_f16", err);
        impl_->pso_logit_cap           = impl_->make_pso(lib_norm, "logit_scale_softcap_f32", err);
        impl_->pso_add_residual        = impl_->make_pso(lib_norm, "add_residual_f32", err);
        impl_->pso_f32_to_f16_pad      = impl_->make_pso(lib_norm, "f32_to_f16_pad", err);
        impl_->pso_capture_hidden      = impl_->make_pso(lib_norm, "capture_layer_hidden_f16", err);
        impl_->pso_reduce_splitk       = impl_->make_pso(lib_norm, "reduce_splitk_f32", err);
        impl_->pso_gpu_argmax          = impl_->make_pso(lib_norm, "gpu_argmax_rows_f32", err);

        impl_->pso_dflash_conv         = impl_->make_pso(lib_df2,  "dflash2_dynamic_conv1d_f32", err);
        impl_->pso_dflash_conv_f16     = impl_->make_pso(lib_df2,  "dflash2_dynamic_conv1d_to_f16", err);
        impl_->pso_dflash_conv_res     = impl_->make_pso(lib_df2,  "dflash2_dynamic_conv1d_res_f32", err);
        impl_->pso_dflash_lattice      = impl_->make_pso(lib_df2,  "dflash2_score_lattice_f32", err);
        impl_->pso_dflash_topk1        = impl_->make_pso(lib_df2,  "dflash2_topk16_stage1_f32", err);
        impl_->pso_dflash_topk2        = impl_->make_pso(lib_df2,  "dflash2_topk16_stage2_f32", err);
        impl_->pso_dflash_lattice_bf16 = impl_->make_pso(lib_df2,  "dflash2_score_lattice_bf16_f32", err);

        if (!impl_->pso_q4k_gemv || !impl_->pso_q4k_gemv_f16 || !impl_->pso_q4k_gemm_b16 ||
            !impl_->pso_q4k_gemm_b16_n32 || !impl_->pso_q4k_gemm_b64 || !impl_->pso_rank1_lora ||
            !impl_->pso_rank1_lora_f16 || !impl_->pso_lora_dot_f16 || !impl_->pso_q4k_embed ||
            !impl_->pso_bf16_gemm_b16 ||
            !impl_->pso_q4k_gemv_qkvg || !impl_->pso_q4k_gemm_b16_qkvg || !impl_->pso_q4k_gemm_b64_qkvg ||
            !impl_->pso_q4k_gemv_swiglu || !impl_->pso_q4k_gemm_b16_swiglu || !impl_->pso_q4k_gemm_b64_swiglu ||
            !impl_->pso_qk_norm_rope_kv || !impl_->pso_flash_attn_f32 || !impl_->pso_flash_attn_f16 ||
            !impl_->pso_flash_splitk_part || !impl_->pso_flash_splitk_red || !impl_->pso_rms_norm ||
            !impl_->pso_rms_norm_f16 || !impl_->pso_rms_norm_f32_f16 || !impl_->pso_post_norm_res ||
            !impl_->pso_post_norm_res_lora || !impl_->pso_post_pre_norm_f16 ||
            !impl_->pso_swiglu || !impl_->pso_swiglu_f16 || !impl_->pso_logit_cap ||
            !impl_->pso_add_residual || !impl_->pso_f32_to_f16_pad || !impl_->pso_capture_hidden ||
            !impl_->pso_reduce_splitk || !impl_->pso_gpu_argmax ||
            !impl_->pso_dflash_conv || !impl_->pso_dflash_conv_f16 || !impl_->pso_dflash_conv_res ||
            !impl_->pso_dflash_lattice || !impl_->pso_dflash_topk1 || !impl_->pso_dflash_topk2 ||
            !impl_->pso_dflash_lattice_bf16) {
            return false;
        }

        auto t1 = std::chrono::steady_clock::now();
        dev_info_.shader_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }
}

bool MetalEngine::load(const EngineOptions& opts, std::string* err) {
    opts_ = opts;
    if (!impl_->device) {
        if (!init_metal(opts.kernel_dir, opts.use_mpp, err)) return false;
    }

    if (!base_gguf_.open(opts.model_path, err)) return false;
    cfg_ = GlimmerConfig::from_gguf(base_gguf_);
    if (!tokenizer_.load_from_gguf(base_gguf_, err)) return false;

    kv_layout_ = KvCacheLayout::build(cfg_, opts.max_ctx, kSwaRingPad);
    impl_->base_data_off = base_gguf_.data_offset();

    impl_->t_tok_embd    = base_gguf_.find_tensor("token_embd.weight");
    impl_->t_output_norm = base_gguf_.find_tensor("output_norm.weight");
    impl_->t_output      = base_gguf_.find_tensor("output.weight");
    if (!impl_->t_tok_embd || !impl_->t_output_norm || !impl_->t_output) {
        if (err) *err = "Base GGUF missing core embedding/output tensors";
        return false;
    }

    impl_->base_layers.resize(cfg_.n_layers);
    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        auto& L = impl_->base_layers[i];
        L.attn_norm           = base_gguf_.find_tensor(p + "attn_norm.weight");
        L.attn_q              = base_gguf_.find_tensor(p + "attn_q.weight");
        L.attn_k              = base_gguf_.find_tensor(p + "attn_k.weight");
        L.attn_v              = base_gguf_.find_tensor(p + "attn_v.weight");
        L.attn_q_norm         = base_gguf_.find_tensor(p + "attn_q_norm.weight");
        L.attn_k_norm         = base_gguf_.find_tensor(p + "attn_k_norm.weight");
        L.attn_gate           = base_gguf_.find_tensor(p + "attn_gate.weight");
        L.attn_output         = base_gguf_.find_tensor(p + "attn_output.weight");
        L.post_attention_norm = base_gguf_.find_tensor(p + "post_attention_norm.weight");
        L.ffn_norm            = base_gguf_.find_tensor(p + "ffn_norm.weight");
        L.ffn_gate            = base_gguf_.find_tensor(p + "ffn_gate.weight");
        L.ffn_up              = base_gguf_.find_tensor(p + "ffn_up.weight");
        L.ffn_down            = base_gguf_.find_tensor(p + "ffn_down.weight");
        L.post_ffw_norm       = base_gguf_.find_tensor(p + "post_ffw_norm.weight");
        if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_gate || !L.attn_output ||
            !L.attn_norm || !L.post_attention_norm || !L.ffn_norm || !L.ffn_gate ||
            !L.ffn_up || !L.ffn_down || !L.post_ffw_norm || !L.attn_q_norm || !L.attn_k_norm) {
            if (err) *err = "Missing Muse Glimmer tensor in layer " + std::to_string(i);
            return false;
        }
    }

    if (!opts.lora_path.empty()) {
        if (!lora_gguf_.open(opts.lora_path, err)) return false;
        impl_->lora_data_off = lora_gguf_.data_offset();
        float alpha = lora_gguf_.get_f32("adapter.lora_alpha", 1.0f);
        impl_->lora_tok_embd = {
            lora_gguf_.find_tensor("token_embd.weight.lora_a"),
            lora_gguf_.find_tensor("token_embd.weight.lora_b"),
            alpha
        };
        for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            impl_->base_layers[i].lora_attn_out = {
                lora_gguf_.find_tensor(p + "attn_output.weight.lora_a"),
                lora_gguf_.find_tensor(p + "attn_output.weight.lora_b"),
                alpha
            };
            impl_->base_layers[i].lora_ffn_down = {
                lora_gguf_.find_tensor(p + "ffn_down.weight.lora_a"),
                lora_gguf_.find_tensor(p + "ffn_down.weight.lora_b"),
                alpha
            };
        }
        has_lora_ = true;
    }

    if (!opts.draft_path.empty()) {
        if (!draft_gguf_.open(opts.draft_path, err)) return false;
        draft_cfg_ = DFlash2Config::from_gguf(draft_gguf_);
        impl_->draft_data_off = draft_gguf_.data_offset();

        impl_->t_df_fc         = draft_gguf_.find_tensor("fc.weight");
        impl_->t_df_enc_norm   = draft_gguf_.find_tensor("enc.output_norm.weight");
        impl_->t_df_out_norm   = draft_gguf_.find_tensor("output_norm.weight");
        impl_->t_df_sel_hidden = draft_gguf_.find_tensor("selector_hidden.weight");
        impl_->t_df_sel_prev   = draft_gguf_.find_tensor("selector_predecessor.weight");
        impl_->t_df_sel_next   = draft_gguf_.find_tensor("selector_successor.weight");
        if (!impl_->t_df_fc || !impl_->t_df_enc_norm || !impl_->t_df_out_norm ||
            !impl_->t_df_sel_hidden || !impl_->t_df_sel_prev || !impl_->t_df_sel_next) {
            if (err) *err = "DFlash-2 GGUF missing fc/norm/selector tensors";
            return false;
        }

        impl_->target_layer_to_slot.clear();
        for (size_t s = 0; s < draft_cfg_.target_layers.size(); ++s) {
            impl_->target_layer_to_slot[static_cast<uint32_t>(draft_cfg_.target_layers[s])] = static_cast<uint32_t>(s);
        }

        impl_->draft_layers.resize(draft_cfg_.n_layers);
        for (uint32_t i = 0; i < draft_cfg_.n_layers; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            auto& D = impl_->draft_layers[i];
            D.attn_norm      = draft_gguf_.find_tensor(p + "attn_norm.weight");
            D.attn_q         = draft_gguf_.find_tensor(p + "attn_q.weight");
            D.attn_k         = draft_gguf_.find_tensor(p + "attn_k.weight");
            D.attn_v         = draft_gguf_.find_tensor(p + "attn_v.weight");
            D.attn_q_norm    = draft_gguf_.find_tensor(p + "attn_q_norm.weight");
            D.attn_k_norm    = draft_gguf_.find_tensor(p + "attn_k_norm.weight");
            D.attn_output    = draft_gguf_.find_tensor(p + "attn_output.weight");
            D.attn_conv_base = draft_gguf_.find_tensor(p + "attn_conv_base");
            D.attn_conv_proj = draft_gguf_.find_tensor(p + "attn_conv_proj.weight");
            D.ffn_norm       = draft_gguf_.find_tensor(p + "ffn_norm.weight");
            D.ffn_gate       = draft_gguf_.find_tensor(p + "ffn_gate.weight");
            D.ffn_up         = draft_gguf_.find_tensor(p + "ffn_up.weight");
            D.ffn_down       = draft_gguf_.find_tensor(p + "ffn_down.weight");
            D.ffn_conv_base  = draft_gguf_.find_tensor(p + "ffn_conv_base");
            D.ffn_conv_proj  = draft_gguf_.find_tensor(p + "ffn_conv_proj.weight");
            if (!D.attn_q || !D.attn_k || !D.attn_v || !D.attn_output ||
                !D.attn_conv_base || !D.attn_conv_proj || !D.ffn_gate || !D.ffn_down ||
                !D.ffn_conv_base || !D.ffn_conv_proj) {
                if (err) *err = "Missing DFlash-2 tensor in draft layer " + std::to_string(i);
                return false;
            }
        }
        has_draft_ = true;
    }

    @autoreleasepool {
        // Zero-copy Apple Unified Memory wrapping of page-aligned mmap'd GGUF files
        auto wrap_mmap = [&](const GgufFile& gf) -> id<MTLBuffer> {
            const size_t page = 16384;
            const size_t len = ((gf.file_size() + page - 1) / page) * page;
            return [impl_->device newBufferWithBytesNoCopy:const_cast<uint8_t*>(gf.base_ptr())
                                                    length:len
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
        };

        impl_->buf_base_weights = wrap_mmap(base_gguf_);
        if (has_draft_) impl_->buf_draft_weights = wrap_mmap(draft_gguf_);
        if (has_lora_)  impl_->buf_lora_weights  = wrap_mmap(lora_gguf_);

        if (!impl_->buf_base_weights ||
            (has_draft_ && !impl_->buf_draft_weights) || (has_lora_ && !impl_->buf_lora_weights)) {
            if (err) *err = "Failed to bind zero-copy Unified Memory buffers on Metal device";
            return false;
        }
    }

    auto alloc_ok = [&]() -> bool {
        @autoreleasepool {
            auto alloc_shared = [&](size_t nbytes) -> id<MTLBuffer> {
                id<MTLBuffer> b = [impl_->device newBufferWithLength:std::max<size_t>(nbytes, 256)
                                                             options:MTLResourceStorageModeShared];
                if (b) std::memset([b contents], 0, [b length]);
                return b;
            };
            impl_->buf_kv_cache = alloc_shared(kv_layout_.total_bytes);
            if (!impl_->buf_kv_cache) return false;

            const uint32_t D    = cfg_.n_embd;
            const uint32_t D_ff = cfg_.n_ff;
            const uint32_t D_q  = cfg_.n_head * cfg_.head_dim;
            const uint32_t D_kv_max = std::max(cfg_.n_head_kv, has_draft_ ? draft_cfg_.n_head_kv : 2u) * cfg_.head_dim;

            impl_->buf_tok_ids      = alloc_shared(kMaxBatchTokens * sizeof(int32_t));
            impl_->buf_x_f32        = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
            impl_->buf_ffn_inp      = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
            impl_->buf_x_norm_f16   = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(uint16_t));
            impl_->buf_q            = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(float));
            impl_->buf_q_f16        = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(uint16_t));
            impl_->buf_k            = alloc_shared(size_t(kMaxBatchTokens) * D_kv_max * sizeof(float));
            impl_->buf_v            = alloc_shared(size_t(kMaxBatchTokens) * D_kv_max * sizeof(float));
            impl_->buf_attn_gate    = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(float));
            impl_->buf_attn_out_f16 = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(uint16_t));
            impl_->buf_proj_out     = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
            impl_->buf_proj_part    = alloc_shared(std::max<size_t>(size_t(6) * 32 * D, size_t(6) * 16 * D_ff) * sizeof(float));
            impl_->buf_qkvg_part    = alloc_shared(size_t(4) * 32 * (D_q + 2u * D_kv_max + D_q) * sizeof(float));
            impl_->buf_ffn_act_f16  = alloc_shared(size_t(kMaxBatchTokens) * D_ff * sizeof(uint16_t));
            impl_->buf_splitk_o     = alloc_shared(size_t(16) * cfg_.n_head * kSplitKParts * cfg_.head_dim * sizeof(float));
            impl_->buf_splitk_ml    = alloc_shared(size_t(16) * cfg_.n_head * kSplitKParts * 2 * sizeof(float));
            impl_->buf_lora_coeffs  = alloc_shared(size_t(kMaxBatchTokens) * sizeof(float));
            impl_->buf_argmax_ids   = alloc_shared(size_t(32) * sizeof(int32_t));
            impl_->buf_logits       = alloc_shared(size_t(16) * cfg_.vocab_size * sizeof(float));

            if (has_draft_) {
                impl_->draft_kv_cap = draft_cfg_.sliding_window + kSwaRingPad;
                impl_->draft_kv_layer_stride = size_t(impl_->draft_kv_cap) * draft_cfg_.n_head_kv * draft_cfg_.head_dim * sizeof(uint16_t);
                const size_t draft_kv_bytes = size_t(draft_cfg_.n_layers) * 2 * impl_->draft_kv_layer_stride;
                const size_t n_slots = draft_cfg_.target_layers.size();
                const uint32_t B = draft_cfg_.block_size;
                const uint32_t K = draft_cfg_.selector_top_k;
                const uint32_t D_conv = 2u * draft_cfg_.conv_kernel_size * (D / draft_cfg_.conv_group_size);

                impl_->buf_draft_kv          = alloc_shared(draft_kv_bytes);
                impl_->buf_cap_hidden_f16    = alloc_shared(size_t(kMaxBatchTokens) * n_slots * D * sizeof(uint16_t));
                impl_->buf_df_inp_g_f32      = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
                impl_->buf_df_inp_g_f16      = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(uint16_t));
                impl_->buf_df_conv_dyn       = alloc_shared(size_t(B) * D_conv * sizeof(float));
                impl_->buf_df_conv_tmp       = alloc_shared(size_t(B) * D * sizeof(float));
                impl_->buf_df_gate           = alloc_shared(size_t(B) * draft_cfg_.selector_rank * sizeof(float));
                impl_->buf_df_topk_part_ids  = alloc_shared(size_t(B) * 64 * K * sizeof(int32_t));
                impl_->buf_df_topk_part_vals = alloc_shared(size_t(B) * 64 * K * sizeof(float));
                impl_->buf_df_cand_ids       = alloc_shared(size_t(B) * K * sizeof(int32_t));
                impl_->buf_df_cand_unary     = alloc_shared(size_t(B) * K * sizeof(float));
                impl_->buf_df_scores         = alloc_shared(size_t(B) * K * K * sizeof(float));
            }
            return true;
        }
    };

    if (!alloc_ok()) {
        if (err) *err = "Failed to allocate Metal runtime KV/scratch buffers";
        return false;
    }

    impl_->cached_tokens.clear();
    impl_->draft_kv_synced = false;
    eco_mode_ = opts.eco_mode;
    eco_duty_pct_ = std::clamp<uint32_t>(opts.eco_duty_pct, 10u, 100u);
    loaded_ = true;
    resident_ = true;
    return true;
}

void MetalEngine::set_eco_mode(EcoMode mode, uint32_t duty_pct) {
    eco_mode_ = mode;
    eco_duty_pct_ = std::clamp<uint32_t>(duty_pct, 10u, 100u);
}

PowerStatus MetalEngine::query_power_status() const {
    PowerStatus ps;
    @autoreleasepool {
        CFDictionaryRef adapter = IOPSCopyExternalPowerAdapterDetails();
        if (adapter) {
            NSDictionary* ad = (__bridge_transfer NSDictionary*)adapter;
            NSNumber* watts = ad[@kIOPSPowerAdapterWattsKey];
            if (watts) ps.adapter_watts = [watts intValue];
            ps.on_ac = true;
        } else {
            ps.on_ac = false;
            ps.adapter_watts = 0;
        }

        CFTypeRef blob = IOPSCopyPowerSourcesInfo();
        if (blob) {
            CFArrayRef list = IOPSCopyPowerSourcesList(blob);
            if (list) {
                CFIndex cnt = CFArrayGetCount(list);
                for (CFIndex i = 0; i < cnt; ++i) {
                    CFDictionaryRef desc = IOPSGetPowerSourceDescription(blob, CFArrayGetValueAtIndex(list, i));
                    if (!desc) continue;
                    NSDictionary* d = (__bridge NSDictionary*)desc;
                    NSNumber* cur = d[@kIOPSCurrentCapacityKey];
                    NSNumber* maxc = d[@kIOPSMaxCapacityKey];
                    if (cur && maxc && [maxc intValue] > 0) {
                        ps.battery_pct = ([cur intValue] * 100) / [maxc intValue];
                    }
                    NSString* state = d[@kIOPSPowerSourceStateKey];
                    if (state && [state isEqualToString:@kIOPSACPowerValue]) {
                        ps.on_ac = true;
                    }
                    break;
                }
                CFRelease(list);
            }
            CFRelease(blob);
        }
    }

    if (eco_mode_ == EcoMode::Off) {
        ps.effective_duty_pct = 100u;
    } else if (eco_mode_ == EcoMode::On) {
        ps.effective_duty_pct = std::clamp<uint32_t>(eco_duty_pct_, 10u, 100u);
    } else {
        // EcoMode::Auto: adapt GPU duty cycle to live adapter wattage & battery level.
        if (ps.on_ac && ps.adapter_watts >= 120) {
            ps.effective_duty_pct = 100u;
        } else if (ps.on_ac && ps.adapter_watts >= 90) {
            // 96W-100W USB-C PD chargers sit just below sustained full-tilt peak draw;
            // hold 70% while recharging and 85% once >= 90% so overnight runs stay net-positive.
            ps.effective_duty_pct = (ps.battery_pct >= 90) ? 85u : 70u;
        } else if (ps.on_ac && ps.adapter_watts >= 60) {
            ps.effective_duty_pct = 60u;
        } else if (ps.on_ac && ps.adapter_watts >= 40) {
            ps.effective_duty_pct = 45u;
        } else {
            // 20W-35W adapter or battery power: match ~18-22W average system draw
            uint32_t d = std::clamp<uint32_t>(eco_duty_pct_, 10u, 50u);
            if (ps.battery_pct < 30) d = std::min<uint32_t>(d, 15u);
            ps.effective_duty_pct = d;
        }
    }
    return ps;
}

bool MetalEngine::release_idle_memory() {
    if (!loaded_) return false;
    std::lock_guard<std::mutex> lk(impl_->run_mtx);
    if (!resident_) return true;

    // 1. Flush active session and any hot RAM slots to NVMe (.glkv/.gldk) before releasing memory!
    if (!opts_.slot_cache_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(opts_.slot_cache_dir, ec);
        if (impl_->cached_tokens.size() >= 512u && impl_->buf_kv_cache != nil) {
            std::string cur_key = Impl::hash_session_prefix(impl_->cached_tokens, tokenizer_.eot_id());
            const std::string spath = opts_.slot_cache_dir + "/" + cur_key + ".glkv";
            if (save_kv_slot_nvme(spath, kv_layout_, static_cast<uint32_t>(impl_->cached_tokens.size()),
                                  [impl_->buf_kv_cache contents], nullptr)) {
                bool saved_dk = false;
                if (has_draft_ && impl_->draft_kv_synced && impl_->buf_draft_kv != nil) {
                    std::ofstream dout(opts_.slot_cache_dir + "/" + cur_key + ".gldk", std::ios::binary | std::ios::trunc);
                    if (dout) {
                        dout.write(static_cast<const char*>([impl_->buf_draft_kv contents]),
                                   static_cast<std::streamsize>([impl_->buf_draft_kv length]));
                        saved_dk = dout.good();
                    }
                }
                impl_->saved_slots[cur_key] = {cur_key, impl_->cached_tokens, saved_dk, ++impl_->slot_tick, true, {}, {}};
            }
        }
        // Flush any hot in-RAM slots to NVMe and free their RAM buffers while idle
        for (auto& kvp : impl_->saved_slots) {
            auto& sl = kvp.second;
            if (!sl.ram_kv.empty()) {
                if (!sl.on_nvme) {
                    const std::string spath = opts_.slot_cache_dir + "/" + sl.key + ".glkv";
                    if (write_ram_slot_to_nvme(spath, sl.ram_kv, nullptr)) {
                        sl.on_nvme = true;
                        if (sl.has_draft_kv && !sl.ram_draft.empty()) {
                            write_ram_slot_to_nvme(opts_.slot_cache_dir + "/" + sl.key + ".gldk", sl.ram_draft, nullptr);
                        }
                    }
                }
                std::vector<uint8_t>().swap(sl.ram_kv);
                std::vector<uint8_t>().swap(sl.ram_draft);
            }
        }
        ram_slots_used_.store(0, std::memory_order_relaxed);
    }

    // 2. Release all GPU KV + scratch activation buffers (frees ~1.1+ GiB wired Unified Memory)
    @autoreleasepool {
        impl_->buf_kv_cache          = nil;
        impl_->buf_tok_ids           = nil;
        impl_->buf_x_f32             = nil;
        impl_->buf_ffn_inp           = nil;
        impl_->buf_x_norm_f16        = nil;
        impl_->buf_q                 = nil;
        impl_->buf_q_f16             = nil;
        impl_->buf_k                 = nil;
        impl_->buf_v                 = nil;
        impl_->buf_attn_gate         = nil;
        impl_->buf_attn_out_f16      = nil;
        impl_->buf_proj_out          = nil;
        impl_->buf_proj_part         = nil;
        impl_->buf_qkvg_part         = nil;
        impl_->buf_ffn_act_f16       = nil;
        impl_->buf_splitk_o          = nil;
        impl_->buf_splitk_ml         = nil;
        impl_->buf_lora_coeffs       = nil;
        impl_->buf_argmax_ids        = nil;
        impl_->buf_logits            = nil;
        impl_->buf_draft_kv          = nil;
        impl_->buf_cap_hidden_f16    = nil;
        impl_->buf_df_inp_g_f32      = nil;
        impl_->buf_df_inp_g_f16      = nil;
        impl_->buf_df_conv_dyn       = nil;
        impl_->buf_df_conv_tmp       = nil;
        impl_->buf_df_gate           = nil;
        impl_->buf_df_topk_part_ids  = nil;
        impl_->buf_df_topk_part_vals = nil;
        impl_->buf_df_cand_ids       = nil;
        impl_->buf_df_cand_unary     = nil;
        impl_->buf_df_scores         = nil;
    }

    // 3. Advise macOS VM to reclaim mmap'd GGUF weight pages immediately
    if (base_gguf_.base_ptr() && base_gguf_.file_size() > 0) {
        ::madvise(const_cast<uint8_t*>(base_gguf_.base_ptr()), base_gguf_.file_size(), MADV_DONTNEED);
    }
    if (has_draft_ && draft_gguf_.base_ptr() && draft_gguf_.file_size() > 0) {
        ::madvise(const_cast<uint8_t*>(draft_gguf_.base_ptr()), draft_gguf_.file_size(), MADV_DONTNEED);
    }
    if (has_lora_ && lora_gguf_.base_ptr() && lora_gguf_.file_size() > 0) {
        ::madvise(const_cast<uint8_t*>(lora_gguf_.base_ptr()), lora_gguf_.file_size(), MADV_DONTNEED);
    }

    impl_->cached_tokens.clear();
    impl_->draft_kv_synced = false;
    active_ctx_tokens_.store(0, std::memory_order_relaxed);
    resident_ = false;
    return true;
}

void MetalEngine::reset_kv_cache() {
    std::lock_guard<std::mutex> lk(impl_->run_mtx);
    impl_->cached_tokens.clear();
    impl_->draft_kv_synced = false;
    active_ctx_tokens_.store(0, std::memory_order_relaxed);
}

bool MetalEngine::save_session_slot(const std::string& slot_key, std::string* err) {
    if (!loaded_ || opts_.slot_cache_dir.empty()) return false;
    std::lock_guard<std::mutex> lk(impl_->run_mtx);
    std::error_code ec;
    std::filesystem::create_directories(opts_.slot_cache_dir, ec);
    const std::string path = opts_.slot_cache_dir + "/" + slot_key + ".glkv";
    if (!save_kv_slot_nvme(path, kv_layout_, static_cast<uint32_t>(impl_->cached_tokens.size()),
                           [impl_->buf_kv_cache contents], err)) {
        return false;
    }
    bool saved_draft = false;
    if (has_draft_ && impl_->draft_kv_synced && impl_->buf_draft_kv != nil) {
        std::ofstream dout(opts_.slot_cache_dir + "/" + slot_key + ".gldk", std::ios::binary | std::ios::trunc);
        if (dout) {
            dout.write(static_cast<const char*>([impl_->buf_draft_kv contents]),
                       static_cast<std::streamsize>([impl_->buf_draft_kv length]));
            saved_draft = dout.good();
        }
    }
    impl_->saved_slots[slot_key] = {slot_key, impl_->cached_tokens, saved_draft, ++impl_->slot_tick, true, {}, {}};
    return true;
}

bool MetalEngine::load_session_slot(const std::string& slot_key, std::string* err) {
    if (!loaded_ || opts_.slot_cache_dir.empty()) return false;
    std::lock_guard<std::mutex> lk(impl_->run_mtx);
    auto it = impl_->saved_slots.find(slot_key);
    if (it == impl_->saved_slots.end()) {
        if (err) *err = "Unknown KV slot key: " + slot_key;
        return false;
    }
    const std::string path = opts_.slot_cache_dir + "/" + slot_key + ".glkv";
    uint32_t seq_len = 0;
    if (!load_kv_slot_nvme(path, kv_layout_, seq_len, [impl_->buf_kv_cache contents], err)) {
        return false;
    }
    impl_->cached_tokens = it->second.tokens;
    if (impl_->cached_tokens.size() > seq_len) impl_->cached_tokens.resize(seq_len);
    impl_->draft_kv_synced = false;
    if (has_draft_ && it->second.has_draft_kv && impl_->buf_draft_kv != nil) {
        std::ifstream din(opts_.slot_cache_dir + "/" + slot_key + ".gldk", std::ios::binary);
        if (din) {
            din.read(static_cast<char*>([impl_->buf_draft_kv contents]),
                     static_cast<std::streamsize>([impl_->buf_draft_kv length]));
            if (din.good()) impl_->draft_kv_synced = true;
        }
    }
    it->second.lru_tick = ++impl_->slot_tick;
    return true;
}

bool MetalEngine::eval_prompt_top_logprobs(const std::vector<int32_t>& prompt_tokens,
                                           uint32_t k,
                                           std::vector<TokenLogprob>& out_top,
                                           std::string* err) {
    if (!loaded_) {
        if (err) *err = "Model not loaded";
        return false;
    }
    if (prompt_tokens.empty()) {
        if (err) *err = "Empty prompt";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->run_mtx);
    @autoreleasepool {
        impl_->cached_tokens.clear();
        impl_->draft_kv_synced = false;

        const uint32_t total = static_cast<uint32_t>(prompt_tokens.size());
        uint32_t pos = 0;
        while (pos < total) {
            const uint32_t chunk = std::min<uint32_t>(kMaxBatchTokens, total - pos);
            const bool is_last = (pos + chunk == total);
            std::memcpy([impl_->buf_tok_ids contents], prompt_tokens.data() + pos, chunk * sizeof(int32_t));

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_target_forward(enc, cfg_, kv_layout_, has_lora_, false, chunk, pos, is_last ? 1u : 0u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                if (err) *err = "Metal command buffer failed during eval_prompt_top_logprobs";
                return false;
            }
            pos += chunk;
        }
        impl_->cached_tokens = prompt_tokens;

        const auto* logits = static_cast<const float*>([impl_->buf_logits contents]);
        const uint32_t V = cfg_.vocab_size;
        float max_l = logits[0];
        for (uint32_t i = 1; i < V; ++i) max_l = std::max(max_l, logits[i]);
        double sum_exp = 0.0;
        for (uint32_t i = 0; i < V; ++i) sum_exp += std::exp(double(logits[i] - max_l));
        const float log_z = max_l + static_cast<float>(std::log(sum_exp));

        std::vector<std::pair<float, int32_t>> top;
        top.reserve(k + 1);
        float min_v = -1e30f;
        for (uint32_t i = 0; i < V; ++i) {
            float v = logits[i];
            if (top.size() < k) {
                top.emplace_back(v, static_cast<int32_t>(i));
                if (top.size() == k) min_v = std::min_element(top.begin(), top.end())->first;
            } else if (v > min_v) {
                auto it = std::min_element(top.begin(), top.end());
                *it = {v, static_cast<int32_t>(i)};
                min_v = std::min_element(top.begin(), top.end())->first;
            }
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        out_top.clear();
        for (const auto& kv : top) {
            out_top.push_back({kv.second, kv.first - log_z});
        }
        return true;
    }
}

bool MetalEngine::generate(const std::vector<int32_t>& prompt_tokens,
                           const GenerateParams& params,
                           const std::function<bool(int32_t, const std::string&)>& on_token,
                           GenerateStats& out_stats,
                           std::string* err) {
    if (!loaded_) {
        if (err) *err = "Model not loaded; call MetalEngine::load() first";
        return false;
    }
    if (prompt_tokens.empty()) {
        if (err) *err = "Prompt cannot be empty";
        return false;
    }
    if (prompt_tokens.size() >= kv_layout_.max_ctx) {
        if (err) *err = "Prompt exceeds max_ctx";
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->run_mtx);
    @autoreleasepool {
        if (!resident_) {
            auto alloc_shared = [&](size_t nbytes) -> id<MTLBuffer> {
                id<MTLBuffer> b = [impl_->device newBufferWithLength:std::max<size_t>(nbytes, 256)
                                                             options:MTLResourceStorageModeShared];
                if (b) std::memset([b contents], 0, [b length]);
                return b;
            };
            impl_->buf_kv_cache = alloc_shared(kv_layout_.total_bytes);
            if (!impl_->buf_kv_cache) { if (err) *err = "Failed to re-allocate KV cache on wakeup"; return false; }
            const uint32_t D = cfg_.n_embd, D_ff = cfg_.n_ff, D_q = cfg_.n_head * cfg_.head_dim;
            const uint32_t D_kv_max = std::max(cfg_.n_head_kv, has_draft_ ? draft_cfg_.n_head_kv : 2u) * cfg_.head_dim;
            impl_->buf_tok_ids      = alloc_shared(kMaxBatchTokens * sizeof(int32_t));
            impl_->buf_x_f32        = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
            impl_->buf_ffn_inp      = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
            impl_->buf_x_norm_f16   = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(uint16_t));
            impl_->buf_q            = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(float));
            impl_->buf_q_f16        = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(uint16_t));
            impl_->buf_k            = alloc_shared(size_t(kMaxBatchTokens) * D_kv_max * sizeof(float));
            impl_->buf_v            = alloc_shared(size_t(kMaxBatchTokens) * D_kv_max * sizeof(float));
            impl_->buf_attn_gate    = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(float));
            impl_->buf_attn_out_f16 = alloc_shared(size_t(kMaxBatchTokens) * D_q * sizeof(uint16_t));
            impl_->buf_proj_out     = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
            impl_->buf_proj_part    = alloc_shared(std::max<size_t>(size_t(6) * 32 * D, size_t(6) * 16 * D_ff) * sizeof(float));
            impl_->buf_qkvg_part    = alloc_shared(size_t(4) * 32 * (D_q + 2u * D_kv_max + D_q) * sizeof(float));
            impl_->buf_ffn_act_f16  = alloc_shared(size_t(kMaxBatchTokens) * D_ff * sizeof(uint16_t));
            impl_->buf_splitk_o     = alloc_shared(size_t(16) * cfg_.n_head * kSplitKParts * cfg_.head_dim * sizeof(float));
            impl_->buf_splitk_ml    = alloc_shared(size_t(16) * cfg_.n_head * kSplitKParts * 2 * sizeof(float));
            impl_->buf_lora_coeffs  = alloc_shared(size_t(kMaxBatchTokens) * sizeof(float));
            impl_->buf_argmax_ids   = alloc_shared(size_t(32) * sizeof(int32_t));
            impl_->buf_logits       = alloc_shared(size_t(16) * cfg_.vocab_size * sizeof(float));
            if (has_draft_) {
                const size_t draft_kv_bytes = size_t(draft_cfg_.n_layers) * 2 * impl_->draft_kv_layer_stride;
                const size_t n_slots = draft_cfg_.target_layers.size();
                const uint32_t B = draft_cfg_.block_size, K = draft_cfg_.selector_top_k;
                const uint32_t D_conv = 2u * draft_cfg_.conv_kernel_size * (D / draft_cfg_.conv_group_size);
                impl_->buf_draft_kv          = alloc_shared(draft_kv_bytes);
                impl_->buf_cap_hidden_f16    = alloc_shared(size_t(kMaxBatchTokens) * n_slots * D * sizeof(uint16_t));
                impl_->buf_df_inp_g_f32      = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(float));
                impl_->buf_df_inp_g_f16      = alloc_shared(size_t(kMaxBatchTokens) * D * sizeof(uint16_t));
                impl_->buf_df_conv_dyn       = alloc_shared(size_t(B) * D_conv * sizeof(float));
                impl_->buf_df_conv_tmp       = alloc_shared(size_t(B) * D * sizeof(float));
                impl_->buf_df_gate           = alloc_shared(size_t(B) * draft_cfg_.selector_rank * sizeof(float));
                impl_->buf_df_topk_part_ids  = alloc_shared(size_t(B) * 64 * K * sizeof(int32_t));
                impl_->buf_df_topk_part_vals = alloc_shared(size_t(B) * 64 * K * sizeof(float));
                impl_->buf_df_cand_ids       = alloc_shared(size_t(B) * K * sizeof(int32_t));
                impl_->buf_df_cand_unary     = alloc_shared(size_t(B) * K * sizeof(float));
                impl_->buf_df_scores         = alloc_shared(size_t(B) * K * K * sizeof(float));
            }
            resident_ = true;
        }
        out_stats = GenerateStats{};
        out_stats.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

        auto cancelled = [&]() -> bool {
            return params.should_cancel && params.should_cancel();
        };
        if (cancelled()) {
            return true;
        }

        struct LiveGenGuard {
            std::atomic<bool>& gen;
            std::atomic<uint32_t>& phase;
            std::atomic<uint32_t>& turn_toks;
            LiveGenGuard(std::atomic<bool>& g, std::atomic<uint32_t>& p, std::atomic<uint32_t>& t)
                : gen(g), phase(p), turn_toks(t) {
                turn_toks.store(0, std::memory_order_relaxed);
                phase.store(1, std::memory_order_relaxed);
                gen.store(true, std::memory_order_relaxed);
            }
            ~LiveGenGuard() {
                phase.store(0, std::memory_order_relaxed);
                gen.store(false, std::memory_order_relaxed);
            }
        } live_guard(live_generating_, live_phase_, live_turn_tokens_);

        // 1. Determine reusable KV prefix (hot in-RAM 3-slot cache + NVMe .glkv spillover!)
        uint32_t lcp = Impl::compute_safe_lcp(impl_->cached_tokens, prompt_tokens, cfg_.sliding_window);

        if (!opts_.slot_cache_dir.empty() || opts_.max_ram_slots > 0u) {
            constexpr size_t kMaxSavedSlots = 12u;
            const size_t max_ram = opts_.max_ram_slots;
            auto count_ram_slots = [&]() -> uint32_t {
                uint32_t n = 0;
                for (const auto& kvp : impl_->saved_slots) {
                    if (!kvp.second.ram_kv.empty()) ++n;
                }
                return n;
            };
            auto save_live_slot = [&](const std::string& keep_key) {
                if (impl_->cached_tokens.size() < 512u) return;
                const std::string cur_key = Impl::hash_session_prefix(impl_->cached_tokens, tokenizer_.eot_id());
                std::error_code ec;

                if (max_ram > 0u) {
                    std::vector<uint8_t> rkv;
                    if (pack_kv_slot_ram(kv_layout_, static_cast<uint32_t>(impl_->cached_tokens.size()),
                                         [impl_->buf_kv_cache contents], rkv)) {
                        bool saved_dk = false;
                        std::vector<uint8_t> rdk;
                        if (has_draft_ && impl_->draft_kv_synced && impl_->buf_draft_kv != nil) {
                            const size_t dlen = static_cast<size_t>([impl_->buf_draft_kv length]);
                            rdk.resize(dlen);
                            std::memcpy(rdk.data(), [impl_->buf_draft_kv contents], dlen);
                            saved_dk = true;
                        }
                        auto& sl = impl_->saved_slots[cur_key];
                        sl.key = cur_key;
                        sl.tokens = impl_->cached_tokens;
                        sl.has_draft_kv = saved_dk;
                        sl.lru_tick = ++impl_->slot_tick;
                        sl.on_nvme = false;
                        sl.ram_kv = std::move(rkv);
                        sl.ram_draft = std::move(rdk);
                    }
                    // Demote LRU RAM slots to NVMe if exceeding max_ram_slots
                    while (count_ram_slots() > max_ram) {
                        auto oldest = impl_->saved_slots.end();
                        for (auto it = impl_->saved_slots.begin(); it != impl_->saved_slots.end(); ++it) {
                            if (it->second.ram_kv.empty() || it->first == keep_key || it->first == cur_key) continue;
                            if (oldest == impl_->saved_slots.end() || it->second.lru_tick < oldest->second.lru_tick) {
                                oldest = it;
                            }
                        }
                        if (oldest == impl_->saved_slots.end()) break;
                        auto& sl = oldest->second;
                        if (!opts_.slot_cache_dir.empty()) {
                            std::filesystem::create_directories(opts_.slot_cache_dir, ec);
                            if (write_ram_slot_to_nvme(opts_.slot_cache_dir + "/" + sl.key + ".glkv", sl.ram_kv, nullptr)) {
                                sl.on_nvme = true;
                                if (sl.has_draft_kv && !sl.ram_draft.empty()) {
                                    write_ram_slot_to_nvme(opts_.slot_cache_dir + "/" + sl.key + ".gldk", sl.ram_draft, nullptr);
                                }
                            }
                        }
                        std::vector<uint8_t>().swap(sl.ram_kv);
                        std::vector<uint8_t>().swap(sl.ram_draft);
                        if (!sl.on_nvme) impl_->saved_slots.erase(oldest);
                    }
                    ram_slots_used_.store(count_ram_slots(), std::memory_order_relaxed);
                } else if (!opts_.slot_cache_dir.empty()) {
                    std::filesystem::create_directories(opts_.slot_cache_dir, ec);
                    const std::string spath = opts_.slot_cache_dir + "/" + cur_key + ".glkv";
                    if (save_kv_slot_nvme(spath, kv_layout_, static_cast<uint32_t>(impl_->cached_tokens.size()),
                                          [impl_->buf_kv_cache contents], nullptr)) {
                        bool saved_dk = false;
                        if (has_draft_ && impl_->draft_kv_synced && impl_->buf_draft_kv != nil) {
                            std::ofstream dout(opts_.slot_cache_dir + "/" + cur_key + ".gldk", std::ios::binary | std::ios::trunc);
                            if (dout) {
                                dout.write(static_cast<const char*>([impl_->buf_draft_kv contents]),
                                           static_cast<std::streamsize>([impl_->buf_draft_kv length]));
                                saved_dk = dout.good();
                            }
                        }
                        impl_->saved_slots[cur_key] = {cur_key, impl_->cached_tokens, saved_dk, ++impl_->slot_tick, true, {}, {}};
                    }
                }

                while (impl_->saved_slots.size() > kMaxSavedSlots) {
                    auto oldest = impl_->saved_slots.end();
                    for (auto it = impl_->saved_slots.begin(); it != impl_->saved_slots.end(); ++it) {
                        if (it->first == keep_key || it->first == cur_key) continue;
                        if (oldest == impl_->saved_slots.end() || it->second.lru_tick < oldest->second.lru_tick) {
                            oldest = it;
                        }
                    }
                    if (oldest == impl_->saved_slots.end()) break;
                    if (!opts_.slot_cache_dir.empty()) {
                        std::filesystem::remove(opts_.slot_cache_dir + "/" + oldest->first + ".glkv", ec);
                        std::filesystem::remove(opts_.slot_cache_dir + "/" + oldest->first + ".gldk", ec);
                    }
                    impl_->saved_slots.erase(oldest);
                }
                ram_slots_used_.store(count_ram_slots(), std::memory_order_relaxed);
            };

            // Check if a cached RAM or NVMe session slot matches a longer prefix than live GPU KV
            std::string best_slot;
            uint32_t best_saved_lcp = lcp;
            for (const auto& kvp : impl_->saved_slots) {
                uint32_t slcp = Impl::compute_safe_lcp(kvp.second.tokens, prompt_tokens, cfg_.sliding_window);
                if (slcp > best_saved_lcp + 256u) {
                    best_saved_lcp = slcp;
                    best_slot = kvp.first;
                }
            }
            if (!best_slot.empty()) {
                save_live_slot(best_slot);
                auto& slot = impl_->saved_slots[best_slot];
                uint32_t restored_len = 0;
                bool restored = false;
                if (!slot.ram_kv.empty()) {
                    // Instant Unified Memory restore (zero SSD I/O!)
                    if (unpack_kv_slot_ram(slot.ram_kv, kv_layout_, restored_len, [impl_->buf_kv_cache contents], nullptr)) {
                        restored = true;
                        ram_slot_hits_.fetch_add(1, std::memory_order_relaxed);
                        impl_->draft_kv_synced = false;
                        if (has_draft_ && slot.has_draft_kv && !slot.ram_draft.empty() && impl_->buf_draft_kv != nil &&
                            slot.ram_draft.size() == static_cast<size_t>([impl_->buf_draft_kv length])) {
                            std::memcpy([impl_->buf_draft_kv contents], slot.ram_draft.data(), slot.ram_draft.size());
                            impl_->draft_kv_synced = true;
                        }
                    }
                } else if (!opts_.slot_cache_dir.empty()) {
                    const std::string lpath = opts_.slot_cache_dir + "/" + best_slot + ".glkv";
                    if (load_kv_slot_nvme(lpath, kv_layout_, restored_len, [impl_->buf_kv_cache contents], nullptr)) {
                        restored = true;
                        nvme_slot_hits_.fetch_add(1, std::memory_order_relaxed);
                        impl_->draft_kv_synced = false;
                        if (has_draft_ && slot.has_draft_kv && impl_->buf_draft_kv != nil) {
                            std::ifstream din(opts_.slot_cache_dir + "/" + best_slot + ".gldk", std::ios::binary);
                            if (din) {
                                din.read(static_cast<char*>([impl_->buf_draft_kv contents]),
                                         static_cast<std::streamsize>([impl_->buf_draft_kv length]));
                                if (din.good()) impl_->draft_kv_synced = true;
                            }
                        }
                    }
                }
                if (restored) {
                    impl_->cached_tokens = slot.tokens;
                    if (impl_->cached_tokens.size() > restored_len) impl_->cached_tokens.resize(restored_len);
                    slot.lru_tick = ++impl_->slot_tick;
                    lcp = Impl::compute_safe_lcp(impl_->cached_tokens, prompt_tokens, cfg_.sliding_window);
                }
            } else if ((impl_->cached_tokens.size() - lcp) >= 256u && impl_->cached_tokens.size() >= 512u) {
                // Diverging session: save outgoing agent's KV slot into RAM/NVMe before overwriting!
                save_live_slot("");
            }
        }

        if (lcp < impl_->cached_tokens.size()) {
            impl_->cached_tokens.resize(lcp);
        }
        if (lcp == 0) {
            impl_->draft_kv_synced = false;
        }
        const bool use_spec = has_draft_ && params.use_speculative && (params.max_tokens > 1u);
        const uint32_t total_prompt = static_cast<uint32_t>(prompt_tokens.size());
        const uint32_t draft_win_start = (total_prompt > draft_cfg_.sliding_window)
            ? (total_prompt - draft_cfg_.sliding_window)
            : 0u;

        // If draft KV fell out of sync (e.g. after a mid-prefill cancel), ensure we re-inject
        // the trailing 2048-token draft window so DFlash-2 speculative decoding stays active!
        if (use_spec && !impl_->draft_kv_synced && lcp > draft_win_start) {
            lcp = draft_win_start;
            impl_->cached_tokens.resize(lcp);
        }
        out_stats.cached_tokens = lcp;

        // 2. Prefill remaining prompt tokens (with full 512-tok chunks for 4x lower DRAM energy + cancel-aware eco pacing)
        uint32_t cur_duty = query_power_status().effective_duty_pct;
        const uint32_t prefill_chunk_cap = kMaxBatchTokens;

        auto eco_pace_sleep = [&](double active_ms, uint32_t duty_pct) -> bool {
            if (duty_pct >= 100u || active_ms <= 0.0) return !cancelled();
            double rem_ms = active_ms * double(100u - duty_pct) / double(duty_pct);
            while (rem_ms >= 1.0) {
                if (cancelled()) return false;
                const double slice = std::min(rem_ms, 50.0);
                std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(slice * 1000.0)));
                rem_ms -= slice;
            }
            return !cancelled();
        };

        auto t_prefill_0 = std::chrono::steady_clock::now();
        uint32_t pos = lcp;
        double prefill_burst_ms = 0.0;
        uint32_t prefill_burst_chunks = 0u;
        while (pos < total_prompt) {
            if (cancelled()) {
                if (pos > lcp) {
                    impl_->cached_tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + pos);
                    impl_->draft_kv_synced = false;
                }
                return true;
            }
            const uint32_t chunk = std::min<uint32_t>(prefill_chunk_cap, total_prompt - pos);
            const bool is_last   = (pos + chunk == total_prompt);
            const bool need_draft_inj = use_spec && ((pos + chunk) > draft_win_start);

            std::memcpy([impl_->buf_tok_ids contents], prompt_tokens.data() + pos, chunk * sizeof(int32_t));

            auto cb_t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_target_forward(enc, cfg_, kv_layout_, has_lora_,
                                         need_draft_inj, chunk, pos, is_last ? 1u : 0u);
            if (need_draft_inj) {
                impl_->encode_draft_inject(enc, draft_cfg_, chunk, pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                if (err) *err = "Metal command buffer error during prefill";
                return false;
            }
            auto cb_t1 = std::chrono::steady_clock::now();
            pos += chunk;
            cur_duty = query_power_status().effective_duty_pct;
            if (!is_last && cur_duty < 100u) {
                // Burst 4 chunks (2048 tokens) at full boost clock before resting so macOS DVFS
                // never drops to 350 MHz between every chunk (2x better Joules/tok & 2x faster prefill!)
                const double active_ms  = std::chrono::duration<double, std::milli>(cb_t1 - cb_t0).count();
                const double nominal_ms = double(chunk) * 2.5;
                prefill_burst_ms += std::min(active_ms, nominal_ms);
                prefill_burst_chunks++;
                if (prefill_burst_chunks >= 4u) {
                    if (!eco_pace_sleep(prefill_burst_ms, cur_duty)) {
                        impl_->cached_tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + pos);
                        impl_->draft_kv_synced = false;
                        return true;
                    }
                    prefill_burst_ms = 0.0;
                    prefill_burst_chunks = 0u;
                }
            }
        }
        auto t_prefill_1 = std::chrono::steady_clock::now();
        out_stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_1 - t_prefill_0).count();

        impl_->cached_tokens = prompt_tokens;
        active_ctx_tokens_.store(static_cast<uint32_t>(impl_->cached_tokens.size()), std::memory_order_relaxed);
        live_phase_.store(2, std::memory_order_relaxed);
        if (use_spec && lcp <= draft_win_start) {
            impl_->draft_kv_synced = true;
        }

        // Sample first token from prefill logits
        auto t_live_dec_0 = std::chrono::steady_clock::now();
        std::mt19937_64 step_rng(params.seed);
        const auto* logits_ptr = static_cast<const float*>([impl_->buf_logits contents]);
        int32_t next_tok = sample_token_logits(logits_ptr, cfg_.vocab_size,
                                               params.temperature, params.top_k, params.top_p, step_rng(),
                                               params.min_p, params.repeat_penalty, &impl_->cached_tokens);

        auto is_stop_tok = [&](int32_t tok) -> bool {
            if (params.ignore_eos) return false;
            return tok == static_cast<int32_t>(cfg_.eos_token_id) ||
                   tok == static_cast<int32_t>(cfg_.eot_token_id);
        };

        auto emit_tok = [&](int32_t tok) -> bool {
            out_stats.generated_tokens++;
            live_turn_tokens_.store(out_stats.generated_tokens, std::memory_order_relaxed);
            active_ctx_tokens_.store(static_cast<uint32_t>(impl_->cached_tokens.size()), std::memory_order_relaxed);
            if (out_stats.generated_tokens >= 2u) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_live_dec_0).count();
                if (ms > 10.0) {
                    const double tps = double(out_stats.generated_tokens) * 1000.0 / ms;
                    live_tps_x100_.store(static_cast<uint64_t>(tps * 100.0), std::memory_order_relaxed);
                }
            }
            if (on_token) {
                if (!on_token(tok, tokenizer_.decode_token(tok))) return false;
            }
            return true;
        };

        if (is_stop_tok(next_tok)) {
            return true;
        }
        if (!emit_tok(next_tok) || out_stats.generated_tokens >= params.max_tokens) {
            return true;
        }

        // 3. Decode loop: Full DFlash-2 block_size=16 speculative OR single-token GEMV
        auto t_dec_0 = std::chrono::steady_clock::now();
        uint32_t committed_len = total_prompt;
        int32_t  anchor_tok    = next_tok;

        const bool spec_active = use_spec && impl_->draft_kv_synced;

        if (spec_active) {
            const uint32_t B = draft_cfg_.block_size; // 16
            const uint32_t K = draft_cfg_.selector_top_k;
            DFlash2Lattice lat;
            lat.block_size = B;
            lat.top_k = K;
            lat.candidates.resize(B * K);
            lat.scores.resize(B * K * K);

            std::vector<int32_t> noise_block(B, static_cast<int32_t>(draft_cfg_.mask_token_id));
            std::vector<std::vector<std::pair<int32_t, float>>> draft_probs;
            const bool do_prof = (std::getenv("GLINT_PROFILE") != nullptr);
            double prof_draft_ms = 0.0, prof_verify_ms = 0.0, prof_cpu_ms = 0.0;
            uint32_t pending_inj_m = 0;
            uint32_t pending_inj_pos = 0;
            double eco_burst_active_ms = 0.0;
            uint32_t eco_burst_rounds = 0;

            while (out_stats.generated_tokens < params.max_tokens &&
                   committed_len + B < kv_layout_.max_ctx) {
                // 3a. Fused DFlash-2 KV Inject (from previous round) + 5-Layer Block Draft in 1 CB!
                noise_block[0] = anchor_tok;
                std::memcpy([impl_->buf_tok_ids contents], noise_block.data(), B * sizeof(int32_t));

                {
                    auto p0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (pending_inj_m > 0u) {
                        impl_->encode_draft_inject(enc, draft_cfg_, pending_inj_m, pending_inj_pos);
                        pending_inj_m = 0u;
                    }
                    impl_->encode_draft_block(enc, cfg_, draft_cfg_, anchor_tok, committed_len);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) {
                        if (err) *err = "Metal command buffer error during DFlash-2 draft";
                        return false;
                    }
                    auto p1 = std::chrono::steady_clock::now();
                    prof_draft_ms += std::chrono::duration<double, std::milli>(p1 - p0).count();
                }

                auto c0 = std::chrono::steady_clock::now();
                std::memcpy(lat.candidates.data(), [impl_->buf_df_cand_ids contents], B * K * sizeof(int32_t));
                std::memcpy(lat.scores.data(),     [impl_->buf_df_scores contents],   B * K * K * sizeof(float));

                // Always walk highest-probability DFlash-2 chain (matches llama.cpp default),
                // then verify losslessly against exact target distribution p(temp, top_k, top_p)!
                const bool use_prob = (params.temperature > 0.0f && params.top_k != 1u);
                std::vector<int32_t> draft_tokens = dflash2_walk_lattice(lat, anchor_tok, false);
                auto c1 = std::chrono::steady_clock::now();
                prof_cpu_ms += std::chrono::duration<double, std::milli>(c1 - c0).count();

                // 3b. Single-pass B=16 target verification + hidden feature capture
                //     For greedy (!use_prob), use logits_mode=3 (GPU argmax: skips 13MB softcap + 1.2ms CPU scan!)
                std::memcpy([impl_->buf_tok_ids contents], draft_tokens.data(), B * sizeof(int32_t));
                {
                    auto p0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_target_forward(enc, cfg_, kv_layout_, has_lora_,
                                                 true, B, committed_len, use_prob ? 2u : 3u);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) {
                        if (err) *err = "Metal command buffer error during DFlash-2 verify";
                        return false;
                    }
                    auto p1 = std::chrono::steady_clock::now();
                    prof_verify_ms += std::chrono::duration<double, std::milli>(p1 - p0).count();
                }

                auto c2 = std::chrono::steady_clock::now();
                SpeculativeVerifyResult vr;
                if (!use_prob) {
                    const auto* target_ids = static_cast<const int32_t*>([impl_->buf_argmax_ids contents]);
                    vr.drafted_count = B - 1u;
                    for (uint32_t i = 0; i < B - 1u; ++i) {
                        const int32_t t_tok = target_ids[i];
                        if (t_tok == draft_tokens[i + 1u]) {
                            vr.accepted_tokens.push_back(t_tok);
                            vr.accepted_count++;
                        } else {
                            vr.accepted_tokens.push_back(t_tok);
                            break;
                        }
                    }
                    if (vr.accepted_count == B - 1u) {
                        vr.accepted_tokens.push_back(target_ids[B - 1u]);
                    }
                } else {
                    vr = dflash2_verify_block(
                        draft_tokens,
                        static_cast<const float*>([impl_->buf_logits contents]),
                        cfg_.vocab_size,
                        params.temperature,
                        step_rng(),
                        params.top_k,
                        params.top_p,
                        nullptr,
                        params.min_p,
                        params.repeat_penalty,
                        &impl_->cached_tokens);
                }
                auto c3 = std::chrono::steady_clock::now();
                prof_cpu_ms += std::chrono::duration<double, std::milli>(c3 - c2).count();

                out_stats.spec_rounds++;
                out_stats.spec_drafted  += vr.drafted_count;
                out_stats.spec_accepted += vr.accepted_count;

                const uint32_t M = vr.accepted_count + 1u;
                for (uint32_t i = 0; i < M; ++i) {
                    impl_->cached_tokens.push_back(draft_tokens[i]);
                }

                // Defer draft KV inject to fuse with next round's draft command buffer!
                pending_inj_m   = M;
                pending_inj_pos = committed_len;
                committed_len  += M;

                bool keep_going = true;
                for (int32_t tok : vr.accepted_tokens) {
                    if (is_stop_tok(tok)) {
                        keep_going = false;
                        break;
                    }
                    if (!emit_tok(tok) || out_stats.generated_tokens >= params.max_tokens) {
                        keep_going = false;
                        break;
                    }
                }
                if (!keep_going || cancelled()) break;
                anchor_tok = vr.accepted_tokens.back();
                if ((out_stats.spec_rounds & 7u) == 0u) {
                    cur_duty = query_power_status().effective_duty_pct;
                }
                if (cur_duty < 100u) {
                    // Burst 8 speculative rounds at full boost clock before resting so macOS DVFS
                    // stays at peak energy-per-token efficiency!
                    const double avg_round_ms = (prof_draft_ms + prof_verify_ms) / double(out_stats.spec_rounds);
                    eco_burst_active_ms += std::min(avg_round_ms, 130.0);
                    eco_burst_rounds++;
                    if (eco_burst_rounds >= 8u) {
                        if (!eco_pace_sleep(eco_burst_active_ms, cur_duty)) break;
                        eco_burst_active_ms = 0.0;
                        eco_burst_rounds = 0u;
                    }
                }
            }

            // Flush final accepted features into draft KV so multi-turn follow-ups stay warm
            if (pending_inj_m > 0u) {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_draft_inject(enc, draft_cfg_, pending_inj_m, pending_inj_pos);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            if (do_prof && out_stats.spec_rounds > 0) {
                double r = double(out_stats.spec_rounds);
                std::cerr << "\n[PROFILE/round] inject+draft=" << (prof_draft_ms / r)
                          << " ms | target_verify=" << (prof_verify_ms / r)
                          << " ms | cpu_verify=" << (prof_cpu_ms / r) << " ms\n";
            }
        } else {
            // Non-speculative batch-1 decode loop
            while (out_stats.generated_tokens < params.max_tokens &&
                   committed_len + 1u < kv_layout_.max_ctx) {
                std::memcpy([impl_->buf_tok_ids contents], &anchor_tok, sizeof(int32_t));
                {
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_target_forward(enc, cfg_, kv_layout_, has_lora_,
                                                 false, 1u, committed_len, 1u);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) {
                        if (err) *err = "Metal command buffer error during decode";
                        return false;
                    }
                }
                impl_->cached_tokens.push_back(anchor_tok);
                committed_len++;

                const auto* row = static_cast<const float*>([impl_->buf_logits contents]);
                int32_t tok = sample_token_logits(row, cfg_.vocab_size,
                                                  params.temperature, params.top_k, params.top_p, step_rng(),
                                                  params.min_p, params.repeat_penalty, &impl_->cached_tokens);
                if (is_stop_tok(tok)) break;
                if (!emit_tok(tok) || cancelled()) break;
                anchor_tok = tok;
                if ((out_stats.generated_tokens & 7u) == 0u) {
                    cur_duty = query_power_status().effective_duty_pct;
                }
                if (cur_duty < 100u) {
                    if (!eco_pace_sleep(48.0, cur_duty)) break;
                }
            }
        }

        auto t_dec_1 = std::chrono::steady_clock::now();
        out_stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec_1 - t_dec_0).count();

        total_prompt_tokens_.fetch_add(out_stats.prompt_tokens, std::memory_order_relaxed);
        total_cached_tokens_.fetch_add(out_stats.cached_tokens, std::memory_order_relaxed);
        total_generated_tokens_.fetch_add(out_stats.generated_tokens, std::memory_order_relaxed);
        total_prefill_ms_       += out_stats.prefill_ms;
        total_decode_ms_        += out_stats.decode_ms;
        total_spec_drafted_     += out_stats.spec_drafted;
        total_spec_accepted_    += out_stats.spec_accepted;
        if (out_stats.decode_ms > 5.0 && out_stats.generated_tokens >= 2u) {
            live_tps_x100_.store(static_cast<uint64_t>(out_stats.decode_tps() * 100.0), std::memory_order_relaxed);
        }
        return true;
    }
}

bool MetalEngine::run_kernel_self_test(KernelBenchReport& out, std::string* err) {
    if (!impl_->device) {
        if (err) *err = "Metal device not initialized";
        return false;
    }

    @autoreleasepool {
        std::mt19937 rng(1337);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::uniform_int_distribution<int> u4(0, 15);
        std::uniform_int_distribution<int> u6(1, 31);

        // =====================================================================
        // TEST 1: Exact Q4_K GEMV + Metal 4 MPP GEMM (B=16 & B=64) + Rank-1 LoRA
        // =====================================================================
        {
            const uint32_t K = 512, N = 256, T_max = 64;
            const size_t n_blocks = K / 256;
            const size_t w_bytes  = size_t(N) * n_blocks * sizeof(BlockQ4K);

            id<MTLBuffer> bW   = [impl_->device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX   = [impl_->device newBufferWithLength:T_max * K * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXh  = [impl_->device newBufferWithLength:T_max * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY   = [impl_->device newBufferWithLength:T_max * N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bL   = [impl_->device newBufferWithLength:(K + N) * sizeof(float) options:MTLResourceStorageModeShared];

            auto* blocks = static_cast<BlockQ4K*>([bW contents]);
            for (size_t i = 0; i < size_t(N) * n_blocks; ++i) {
                blocks[i].d    = f32_to_fp16(0.015f);
                blocks[i].dmin = f32_to_fp16(0.005f);
                for (int s = 0; s < 12; ++s) blocks[i].scales[s] = static_cast<uint8_t>(u6(rng) & 0x3F);
                for (int q = 0; q < 128; ++q) blocks[i].qs[q] = static_cast<uint8_t>(u4(rng) | (u4(rng) << 4));
            }

            auto* X  = static_cast<float*>([bX contents]);
            auto* Xh = static_cast<uint16_t*>([bXh contents]);
            for (size_t i = 0; i < size_t(T_max) * K; ++i) {
                X[i]  = dist(rng);
                Xh[i] = f32_to_fp16(X[i]);
            }

            auto* L = static_cast<float*>([bL contents]);
            for (size_t i = 0; i < K + N; ++i) L[i] = dist(rng);

            std::vector<float> W_f32(size_t(N) * K);
            for (uint32_t n = 0; n < N; ++n) {
                dequantize_row_q4k(blocks + size_t(n) * n_blocks, K, W_f32.data() + size_t(n) * K);
            }

            // 1a. GEMV (T=1) with fused Rank-1 LoRA
            Q4KMatParamsHost p1{0, 0, K * sizeof(float), 1, K, N, 1, 0.5f};
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_q4k_gemv];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bX offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bL offset:0 atIndex:3];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            float max_err_lora = 0.0f;
            float lora_dot = 0.0f;
            for (uint32_t k = 0; k < K; ++k) lora_dot += X[k] * L[k];
            const auto* Y = static_cast<const float*>([bY contents]);
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) ref += W_f32[size_t(n) * K + k] * X[k];
                ref += 0.5f * lora_dot * L[K + n];
                max_err_lora = std::max(max_err_lora, std::fabs(Y[n] - ref));
            }
            out.max_abs_err_lora = max_err_lora;

            // 1b. Metal 4 MPP B=16 GEMM parity
            Q4KMatParamsHost p16{0, 0, K * sizeof(float), 16, K, N, 0, 0.0f};
            cb = [impl_->queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_q4k_gemm_b16];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bXh offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bL offset:0 atIndex:3];
            [enc setBytes:&p16 length:sizeof(p16) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            float max_err_q4k = 0.0f;
            for (uint32_t t = 0; t < 16; ++t) {
                for (uint32_t n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) ref += W_f32[size_t(n) * K + k] * X[size_t(t) * K + k];
                    max_err_q4k = std::max(max_err_q4k, std::fabs(Y[size_t(t) * N + n] - ref));
                }
            }
            out.max_abs_err_q4k = max_err_q4k;

            // Verify 1-simdgroup and 4-simdgroup Split-K Q4_K MPP kernels (sk=2 on K=512, N=128) against CPU reference!
            if (impl_->pso_q4k_sg1_splitk != nil) {
                const uint32_t sk = 2u;
                id<MTLBuffer> bPart = [impl_->device newBufferWithLength:sk * 16 * N * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRed  = [impl_->device newBufferWithLength:16 * N * sizeof(float) options:MTLResourceStorageModeShared];
                Q4KSplitKParamsHost sp{0, 16, K, N, sk};
                SplitKRedParamsHost rp{16 * N, sk};
                auto verify_splitk = [&](id<MTLComputePipelineState> pso, MTLSize grid, MTLSize tg) {
                    cb = [impl_->queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:bXh offset:0 atIndex:1];
                    [enc setBuffer:bPart offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc setComputePipelineState:impl_->pso_reduce_splitk];
                    [enc setBuffer:bPart offset:0 atIndex:0];
                    [enc setBuffer:bRed offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((16 * N / 4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const auto* y_sk = static_cast<const float*>([bRed contents]);
                    for (uint32_t t = 0; t < 16; ++t) {
                        for (uint32_t n = 0; n < N; ++n) {
                            float ref = 0.0f;
                            for (uint32_t k = 0; k < K; ++k) ref += W_f32[size_t(n) * K + k] * X[size_t(t) * K + k];
                            out.max_abs_err_q4k = std::max(out.max_abs_err_q4k, std::fabs(y_sk[size_t(t) * N + n] - ref));
                        }
                    }
                };
                verify_splitk(impl_->pso_q4k_sg1_splitk, MTLSizeMake((N + 15) / 16, 1, sk), MTLSizeMake(32, 1, 1));
                if (impl_->pso_q4k_n32_4sg_splitk != nil) {
                    verify_splitk(impl_->pso_q4k_n32_4sg_splitk, MTLSizeMake((N + 31) / 32, 1, sk), MTLSizeMake(128, 1, 1));
                }
            }

            // 1c. Fused FFN Gate + Up + SwiGLU -> FP16 Metal 4 MPP parity (1-simdgroup 2KiB SRAM!)
            id<MTLBuffer> bSwiOut = [impl_->device newBufferWithLength:16 * N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            Q4KFfnSwigluParamsHost swp{0, 0, 16, K, N};
            cb = [impl_->queue commandBuffer];
            enc = [cb computeCommandEncoder];
            if (impl_->pso_q4k_swiglu_sg1 != nil) {
                [enc setComputePipelineState:impl_->pso_q4k_swiglu_sg1];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bXh offset:0 atIndex:1];
                [enc setBuffer:bSwiOut offset:0 atIndex:2];
                [enc setBytes:&swp length:sizeof(swp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:impl_->pso_q4k_gemm_b16_swiglu];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bXh offset:0 atIndex:1];
                [enc setBuffer:bSwiOut offset:0 atIndex:2];
                [enc setBytes:&swp length:sizeof(swp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            float max_err_swiglu = 0.0f;
            const auto* swi = static_cast<const uint16_t*>([bSwiOut contents]);
            for (uint32_t t = 0; t < 16; ++t) {
                for (uint32_t n = 0; n < N; ++n) {
                    const float yg = Y[size_t(t) * N + n];
                    const float s_ref = (yg / (1.0f + std::exp(-yg))) * yg;
                    const float rel = std::fabs(fp16_to_f32(swi[size_t(t) * N + n]) - s_ref) / std::max(1.0f, std::fabs(s_ref));
                    max_err_swiglu = std::max(max_err_swiglu, rel);
                }
            }
            if (impl_->pso_q4k_gate_up_sg1_splitk != nil && impl_->pso_swiglu_splitk_reduce != nil) {
                const uint32_t sk = 2u;
                const uint32_t n4 = (16u * N) / 4u;
                id<MTLBuffer> bGuPart = [impl_->device newBufferWithLength:2 * sk * 16 * N * sizeof(float) options:MTLResourceStorageModeShared];
                cb = [impl_->queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_q4k_gate_up_sg1_splitk];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bXh offset:0 atIndex:1];
                [enc setBuffer:bGuPart offset:0 atIndex:2];
                [enc setBytes:&swp length:sizeof(swp) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 2 * sk) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:impl_->pso_swiglu_splitk_reduce];
                [enc setBuffer:bGuPart offset:0 atIndex:0];
                [enc setBuffer:bSwiOut offset:0 atIndex:1];
                [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                [enc setBytes:&n4 length:sizeof(n4) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                for (uint32_t t = 0; t < 16; ++t) {
                    for (uint32_t n = 0; n < N; ++n) {
                        const float yg = Y[size_t(t) * N + n];
                        const float s_ref = (yg / (1.0f + std::exp(-yg))) * yg;
                        const float rel = std::fabs(fp16_to_f32(swi[size_t(t) * N + n]) - s_ref) / std::max(1.0f, std::fabs(s_ref));
                        max_err_swiglu = std::max(max_err_swiglu, rel);
                    }
                }
            }
            out.max_abs_err_swiglu = max_err_swiglu;

            // 1d. BF16 Metal 4 MPP B=16 GEMM parity (used by DFlash-2 conv_proj & selector_hidden)
            id<MTLBuffer> bWbf = [impl_->device newBufferWithLength:size_t(N) * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            auto* wbf = static_cast<uint16_t*>([bWbf contents]);
            for (size_t i = 0; i < size_t(N) * K; ++i) {
                float v = dist(rng);
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                wbf[i] = static_cast<uint16_t>(bits >> 16);
            }
            Q4KMatParamsHost pbf{0, 0, 0, 16, K, N, 0, 0.0f};
            cb = [impl_->queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_bf16_gemm_b16];
            [enc setBuffer:bWbf offset:0 atIndex:0];
            [enc setBuffer:bXh offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&pbf length:sizeof(pbf) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            float max_err_bf16 = 0.0f;
            for (uint32_t t = 0; t < 16; ++t) {
                for (uint32_t n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) ref += bf16_to_f32(wbf[size_t(n) * K + k]) * X[size_t(t) * K + k];
                    max_err_bf16 = std::max(max_err_bf16, std::fabs(Y[size_t(t) * N + n] - ref));
                }
            }
            if (impl_->pso_bf16_direct_splitk != nil) {
                const uint32_t sk = 4u;
                id<MTLBuffer> bPart = [impl_->device newBufferWithLength:sk * 16 * N * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRed  = [impl_->device newBufferWithLength:16 * N * sizeof(float) options:MTLResourceStorageModeShared];
                Q4KSplitKParamsHost sp{0, 16, K, N, sk};
                SplitKRedParamsHost rp{16 * N, sk};
                cb = [impl_->queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_bf16_direct_splitk];
                [enc setBuffer:bWbf offset:0 atIndex:0];
                [enc setBuffer:bXh offset:0 atIndex:1];
                [enc setBuffer:bPart offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, sk) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:impl_->pso_reduce_splitk];
                [enc setBuffer:bPart offset:0 atIndex:0];
                [enc setBuffer:bRed offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((16 * N / 4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const auto* y_bf = static_cast<const float*>([bRed contents]);
                for (uint32_t t = 0; t < 16; ++t) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float ref = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) ref += bf16_to_f32(wbf[size_t(n) * K + k]) * X[size_t(t) * K + k];
                        max_err_bf16 = std::max(max_err_bf16, std::fabs(y_bf[size_t(t) * N + n] - ref));
                    }
                }
            }
            out.max_abs_err_bf16 = max_err_bf16;
        }

        // =====================================================================
        // TEST 2: DFlash-2 Fused Dynamic Grouped Conv1D (block=16, H=6656, K=2, G=16)
        // =====================================================================
        {
            const uint32_t B = 16, H = 6656, KS = 2, GS = 16, NG = H / GS;
            id<MTLBuffer> bH = [impl_->device newBufferWithLength:B * H * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bD = [impl_->device newBufferWithLength:B * 2 * KS * NG * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [impl_->device newBufferWithLength:2 * KS * H * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO = [impl_->device newBufferWithLength:B * H * sizeof(float) options:MTLResourceStorageModeShared];

            auto* pH = static_cast<float*>([bH contents]);
            auto* pD = static_cast<float*>([bD contents]);
            auto* pB = static_cast<float*>([bB contents]);
            for (size_t i = 0; i < B * H; ++i) pH[i] = dist(rng);
            for (size_t i = 0; i < B * 2 * KS * NG; ++i) pD[i] = dist(rng);
            for (size_t i = 0; i < 2 * KS * H; ++i) pB[i] = dist(rng);

            DFlashConvParamsHost cp{B, H, KS, GS, 1};
            auto run_conv = [&]() {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_dflash_conv];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bD offset:0 atIndex:1];
                [enc setBuffer:bB offset:0 atIndex:2];
                [enc setBuffer:bO offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((H + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };
            run_conv();

            std::vector<float> ref(B * H, 0.0f);
            dflash2_dynamic_conv1d_cpu(pH, pD, pB, B, H, KS, GS, 1, ref.data());
            const auto* pO = static_cast<const float*>([bO contents]);
            float max_err = 0.0f;
            for (size_t i = 0; i < B * H; ++i) max_err = std::max(max_err, std::fabs(pO[i] - ref[i]));
            out.max_abs_err_conv = max_err;

            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_dflash_conv];
            [enc setBuffer:bH offset:0 atIndex:0];
            [enc setBuffer:bD offset:0 atIndex:1];
            [enc setBuffer:bB offset:0 atIndex:2];
            [enc setBuffer:bO offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            for (int it = 0; it < 50; ++it) {
                [enc dispatchThreadgroups:MTLSizeMake((H + 255) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            out.dflash_conv_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;
        }

        // =====================================================================
        // TEST 2b: Zero-Barrier SIMD + Metal 4 MPP GQA-16 FlashAttention-2 Parity
        // =====================================================================
        {
            const uint32_t NH = 32, NKV = 2, HD = 128, KVLEN = 257;
            const size_t kv_half_bytes = size_t(KVLEN) * NKV * HD * sizeof(uint16_t);
            id<MTLBuffer> bQ  = [impl_->device newBufferWithLength:NH * HD * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bG  = [impl_->device newBufferWithLength:NH * HD * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKV = [impl_->device newBufferWithLength:2 * kv_half_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO1 = [impl_->device newBufferWithLength:NH * HD * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO2 = [impl_->device newBufferWithLength:NH * HD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO3 = [impl_->device newBufferWithLength:NH * HD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO4 = [impl_->device newBufferWithLength:NH * HD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPO = [impl_->device newBufferWithLength:NH * 8 * HD * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPM = [impl_->device newBufferWithLength:NH * 8 * 2 * sizeof(float) options:MTLResourceStorageModeShared];

            auto* q = static_cast<float*>([bQ contents]);
            auto* g = static_cast<float*>([bG contents]);
            auto* k = static_cast<uint16_t*>([bKV contents]);
            auto* v = k + size_t(KVLEN) * NKV * HD;
            for (uint32_t i = 0; i < NH * HD; ++i) { q[i] = dist(rng); g[i] = dist(rng); }
            for (size_t i = 0; i < size_t(KVLEN) * NKV * HD; ++i) {
                k[i] = f32_to_fp16(dist(rng));
                v[i] = f32_to_fp16(dist(rng));
            }

            const float kq_scale = 1.0f / std::sqrt(float(HD));
            AttnParamsHost ap{0, kv_half_bytes, 0, 0, 1, KVLEN - 1, NH, NKV, HD, KVLEN, 0, 1, 0, 8, 500000.0f, 1e-5f, kq_scale};
            uint32_t has_gate = 1u;

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_flash_attn_f32];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bKV offset:0 atIndex:1];
            [enc setBuffer:bG offset:0 atIndex:2];
            [enc setBuffer:bO1 offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:impl_->pso_flash_splitk_part];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bKV offset:0 atIndex:1];
            [enc setBuffer:bPO offset:0 atIndex:2];
            [enc setBuffer:bPM offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:impl_->pso_flash_splitk_red];
            [enc setBuffer:bPO offset:0 atIndex:0];
            [enc setBuffer:bPM offset:0 atIndex:1];
            [enc setBuffer:bG offset:0 atIndex:2];
            [enc setBuffer:bO2 offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (impl_->pso_flash_attn_gqa16_mpp != nil) {
                [enc setComputePipelineState:impl_->pso_flash_attn_gqa16_mpp];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKV offset:0 atIndex:1];
                [enc setBuffer:bG offset:0 atIndex:2];
                [enc setBuffer:bO3 offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(NKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:impl_->pso_flash_splitk_gqa16_mpp];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bKV offset:0 atIndex:1];
                [enc setBuffer:bPO offset:0 atIndex:2];
                [enc setBuffer:bPM offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(NKV, 1, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:impl_->pso_flash_splitk_red];
                [enc setBuffer:bPO offset:0 atIndex:0];
                [enc setBuffer:bPM offset:0 atIndex:1];
                [enc setBuffer:bG offset:0 atIndex:2];
                [enc setBuffer:bO4 offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            // Also verify Bq=4 M=64 prefill MPP FlashAttention-2 on T=6 causal queries!
            if (impl_->pso_flash_prefill_q4_mpp != nil) {
                const uint32_t TQ = 6, T_pad4 = 8;
                id<MTLBuffer> bQ6   = [impl_->device newBufferWithLength:TQ * NH * HD * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bQ6h  = [impl_->device newBufferWithLength:T_pad4 * NH * HD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bG6   = [impl_->device newBufferWithLength:TQ * NH * HD * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bO6   = [impl_->device newBufferWithLength:TQ * NH * HD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bO6ref= [impl_->device newBufferWithLength:TQ * NH * HD * sizeof(float) options:MTLResourceStorageModeShared];
                auto* q6 = static_cast<float*>([bQ6 contents]);
                auto* g6 = static_cast<float*>([bG6 contents]);
                for (uint32_t i = 0; i < TQ * NH * HD; ++i) { q6[i] = dist(rng); g6[i] = dist(rng); }
                AttnParamsHost ap6{0, kv_half_bytes, 0, 0, TQ, KVLEN - TQ, NH, NKV, HD, KVLEN, 0, 1, 0, 1, 500000.0f, 1e-5f, kq_scale};

                cb = [impl_->queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_flash_attn_f32];
                [enc setBuffer:bQ6 offset:0 atIndex:0];
                [enc setBuffer:bKV offset:0 atIndex:1];
                [enc setBuffer:bG6 offset:0 atIndex:2];
                [enc setBuffer:bO6ref offset:0 atIndex:3];
                [enc setBytes:&ap6 length:sizeof(ap6) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(NH, TQ, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:impl_->pso_pack_q_gqa16];
                [enc setBuffer:bQ6 offset:0 atIndex:0];
                [enc setBuffer:bQ6h offset:0 atIndex:1];
                [enc setBytes:&ap6 length:sizeof(ap6) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, T_pad4, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:impl_->pso_flash_prefill_q4_mpp];
                [enc setBuffer:bQ6h offset:0 atIndex:0];
                [enc setBuffer:bKV offset:0 atIndex:1];
                [enc setBuffer:bG6 offset:0 atIndex:2];
                [enc setBuffer:bO6 offset:0 atIndex:3];
                [enc setBytes:&ap6 length:sizeof(ap6) atIndex:4];
                [enc setBytes:&has_gate length:sizeof(has_gate) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(NKV, T_pad4 / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const auto* o6 = static_cast<const uint16_t*>([bO6 contents]);
                const auto* o6r = static_cast<const float*>([bO6ref contents]);
                float max_q4_err = 0.0f;
                for (uint32_t i = 0; i < TQ * NH * HD; ++i) {
                    max_q4_err = std::max(max_q4_err, std::fabs(fp16_to_f32(o6[i]) - o6r[i]));
                }
                out.max_abs_err_attn = std::max(out.max_abs_err_attn, max_q4_err);
            }

            // CPU reference
            float max_attn_err = 0.0f;
            const auto* o1 = static_cast<const float*>([bO1 contents]);
            const auto* o2 = static_cast<const uint16_t*>([bO2 contents]);
            const auto* o3 = static_cast<const uint16_t*>([bO3 contents]);
            const auto* o4 = static_cast<const uint16_t*>([bO4 contents]);
            for (uint32_t h = 0; h < NH; ++h) {
                uint32_t kvh = h / (NH / NKV);
                std::vector<float> scores(KVLEN);
                float smax = -1e30f;
                for (uint32_t t = 0; t < KVLEN; ++t) {
                    float s = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        s += q[h * HD + d] * kq_scale * fp16_to_f32(k[(t * NKV + kvh) * HD + d]);
                    }
                    scores[t] = s;
                    smax = std::max(smax, s);
                }
                double lsum = 0.0;
                for (uint32_t t = 0; t < KVLEN; ++t) { scores[t] = std::exp(scores[t] - smax); lsum += scores[t]; }
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t < KVLEN; ++t) acc += scores[t] * fp16_to_f32(v[(t * NKV + kvh) * HD + d]);
                    float ref = float(acc / lsum) * (1.0f / (1.0f + std::exp(-g[h * HD + d])));
                    max_attn_err = std::max(max_attn_err, std::fabs(o1[h * HD + d] - ref));
                    max_attn_err = std::max(max_attn_err, std::fabs(fp16_to_f32(o2[h * HD + d]) - ref));
                    if (impl_->pso_flash_attn_gqa16_mpp != nil) {
                        max_attn_err = std::max(max_attn_err, std::fabs(fp16_to_f32(o3[h * HD + d]) - ref));
                        max_attn_err = std::max(max_attn_err, std::fabs(fp16_to_f32(o4[h * HD + d]) - ref));
                    }
                }
            }
            out.max_abs_err_attn = std::max(out.max_abs_err_attn, max_attn_err);
        }

        // =====================================================================
        // TEST 3: Real Muse Glimmer 1.5 FFN Layer Dimensions [K=6656 -> N=19968]
        // =====================================================================
        {
            const uint32_t K = 6656, N = 19968;
            const size_t n_blocks = K / 256;
            const size_t w_bytes  = size_t(N) * n_blocks * sizeof(BlockQ4K);

            id<MTLBuffer> bW  = [impl_->device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX  = [impl_->device newBufferWithLength:256 * K * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXh = [impl_->device newBufferWithLength:256 * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY  = [impl_->device newBufferWithLength:256 * N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bL  = [impl_->device newBufferWithLength:(K + N) * sizeof(float) options:MTLResourceStorageModeShared];

            auto* blocks = static_cast<BlockQ4K*>([bW contents]);
            uint16_t h_one = f32_to_fp16(0.01f);
            for (size_t i = 0; i < size_t(N) * n_blocks; ++i) {
                blocks[i].d = h_one;
                blocks[i].dmin = 0;
            }
            std::memset([bX contents], 0, 256 * K * sizeof(float));
            std::memset([bXh contents], 0, 256 * K * sizeof(uint16_t));

            auto bench_kernel = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> xbuf, uint32_t T, MTLSize grid, int iters) -> double {
                Q4KMatParamsHost p{0, 0, K * sizeof(float), T, K, N, 0, 0.0f};
                double best_ms = 1e9;
                for (int trial = 0; trial < 3; ++trial) {
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:xbuf offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    [enc setBuffer:bL offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    for (int i = 0; i < iters; ++i) {
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / double(iters);
                    if (gpu_ms > 0.0 && gpu_ms < best_ms) best_ms = gpu_ms;
                }
                return best_ms;
            };

            const double ms_b1   = bench_kernel(impl_->pso_q4k_gemv,         bX,  1,   MTLSizeMake((N + 7) / 8, 1, 1), 8);
            double ms_b16 = 0.0;
            if (impl_->pso_q4k_sg1_splitk != nil) {
                Q4KSplitKParamsHost sp{0, 16, K, N, 1u};
                double best_ms = 1e9;
                for (int trial = 0; trial < 3; ++trial) {
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:impl_->pso_q4k_sg1_splitk];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:bXh offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    for (int i = 0; i < 8; ++i) {
                        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / 8.0;
                    if (gpu_ms > 0.0 && gpu_ms < best_ms) best_ms = gpu_ms;
                }
                ms_b16 = best_ms;
            } else {
                ms_b16 = bench_kernel(impl_->pso_q4k_gemm_b16_n32, bXh, 16, MTLSizeMake((N + 31) / 32, 1, 1), 8);
            }
            const double ms_b256 = bench_kernel(impl_->pso_q4k_gemm_b64,     bXh, 256, MTLSizeMake((N + 63) / 64, 4, 1), 4);

            const double flops_per_tok = 2.0 * double(K) * double(N);
            out.q4k_gemv_gbps       = (double(w_bytes) / 1e9) / (ms_b1 / 1e3);
            out.q4k_gemm_b16_ms     = ms_b16;
            out.q4k_gemm_b16_tflops = (flops_per_tok * 16.0 / 1e12) / (ms_b16 / 1e3);
            out.q4k_gemm_b64_ms     = ms_b256;
            out.q4k_gemm_b64_tflops = (flops_per_tok * 256.0 / 1e12) / (ms_b256 / 1e3);

            const double weight_ratio = 14.61 * 1024.0 / (double(w_bytes) / (1024.0 * 1024.0));
            out.est_layer_verify_ms   = ms_b16 * weight_ratio;
            const double round_ms     = out.est_layer_verify_ms * 1.15;
            out.est_code_decode_tps   = 12.0 * 1000.0 / round_ms;
            out.est_prefill_tps       = 256.0 * 1000.0 / (ms_b256 * weight_ratio);
        }

        return true;
    }
}

} // namespace glint

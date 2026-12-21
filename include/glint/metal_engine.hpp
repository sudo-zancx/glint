#pragma once

#include "glint/dflash2.hpp"
#include "glint/gguf.hpp"
#include "glint/kv_cache.hpp"
#include "glint/model.hpp"
#include "glint/tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace glint {

enum class EcoMode { Off, On, Auto };

struct PowerStatus {
    int      adapter_watts      = 0;
    int      battery_pct        = 100;
    bool     on_ac              = true;
    uint32_t effective_duty_pct = 100; // 100 = full power, 20-30 = 20W-safe eco pacing
};

struct EngineOptions {
    std::string model_path;
    std::string draft_path;       // Optional DFlash-2 GGUF (block_size = 16)
    std::string lora_path;        // Optional Rank-1 LoRA GGUF (fused dot product)
    std::string kernel_dir;       // Path to src/metal/kernels
    std::string slot_cache_dir;   // Optional NVMe directory for <150ms KV slot paging
    uint32_t    max_ctx    = 65536;
    uint32_t    max_ram_slots = 3; // Hot in-RAM KV slots for instant multi-agent switching (0 = NVMe only)
    uint32_t    draft_len  = 15;  // Full DFlash-2 block_size - 1 = 15 tokens/round!
    bool        use_mpp    = true;
    EcoMode     eco_mode   = EcoMode::Off;
    uint32_t    eco_duty_pct = 25; // Target GPU duty cycle (%) when eco mode is active
};

struct GenerateParams {
    uint32_t max_tokens       = 256;
    float    temperature      = 0.0f;
    float    top_p            = 0.95f;
    uint32_t top_k            = 64;
    float    min_p            = 0.05f;
    float    repeat_penalty   = 1.0f;
    bool     use_speculative  = true;
    bool     ignore_eos       = false;
    uint64_t seed             = 42;
    std::function<bool()> should_cancel; // Optional live disconnect / abort check
};

struct TokenLogprob {
    int32_t id = 0;
    float   logprob = 0.0f;
};

struct GenerateStats {
    uint32_t prompt_tokens       = 0;
    uint32_t cached_tokens       = 0;
    uint32_t generated_tokens    = 0;
    double   prefill_ms          = 0.0;
    double   decode_ms           = 0.0;
    uint32_t spec_rounds         = 0;
    uint32_t spec_drafted        = 0;
    uint32_t spec_accepted       = 0;

    double prefill_tps() const { return prefill_ms > 0.0 ? (prompt_tokens - cached_tokens) * 1000.0 / prefill_ms : 0.0; }
    double decode_tps()  const { return decode_ms  > 0.0 ? generated_tokens * 1000.0 / decode_ms : 0.0; }
    double spec_accept_rate() const { return spec_drafted > 0 ? double(spec_accepted) / double(spec_drafted) : 0.0; }
};

struct MetalDeviceInfo {
    std::string name;
    uint64_t    recommended_working_set_bytes = 0;
    uint64_t    max_buffer_bytes              = 0;
    bool        unified_memory                = false;
    bool        metal4_mpp_active             = false;
    double      shader_compile_ms             = 0.0;
};

// Kernel-level microbenchmark report (can run standalone with <32 MB RAM!)
struct KernelBenchReport {
    double q4k_gemv_gbps         = 0.0; // Effective memory bandwidth for batch=1 Q4_K matvec
    double q4k_gemm_b16_tflops   = 0.0; // Effective TFLOPS for batch=16 DFlash-2 verify GEMM (Metal 4 MPP)
    double q4k_gemm_b16_ms       = 0.0; // Single [6656 -> 19968] Q4_K matmul latency at T=16
    double q4k_gemm_b64_tflops   = 0.0; // Effective TFLOPS for batch=64 prefill GEMM (Metal 4 MPP)
    double q4k_gemm_b64_ms       = 0.0; // Single [6656 -> 19968] Q4_K matmul latency at T=64
    double dflash_conv_us        = 0.0; // Fused DFlash-2 dynamic conv1d latency (microseconds)
    double rms_swiglu_us         = 0.0; // Fused RMSNorm + SwiGLU latency (microseconds)
    double est_layer_verify_ms   = 0.0; // Projected 52-layer batch=16 verify time
    double est_code_decode_tps   = 0.0; // Projected tok/s at 12 accepted tokens/round
    double est_prefill_tps       = 0.0; // Projected prefill tok/s at T=64
    float  max_abs_err_q4k       = 0.0f;
    float  max_abs_err_conv      = 0.0f;
    float  max_abs_err_attn      = 0.0f;
    float  max_abs_err_lora      = 0.0f;
    float  max_abs_err_bf16      = 0.0f;
    float  max_abs_err_swiglu    = 0.0f;
};

// Native Apple Silicon Metal 4 inference runtime for Muse Glimmer 1.5 + DFlash-2.
class MetalEngine {
public:
    MetalEngine();
    ~MetalEngine();

    MetalEngine(const MetalEngine&) = delete;
    MetalEngine& operator=(const MetalEngine&) = delete;

    // Initializes Metal device and compiles all Metal 4 MPP kernels (requires <20 MB RAM).
    bool init_metal(const std::string& kernel_dir, bool allow_mpp = true, std::string* err = nullptr);

    // Maps target Muse Glimmer 1.5 + optional DFlash-2 + optional Rank-1 LoRA zero-copy into Unified Memory.
    bool load(const EngineOptions& opts, std::string* err = nullptr);

    // Runs CPU-vs-Metal numerical parity & real M5 Max kernel throughput microbenchmarks (<32 MB RAM).
    bool run_kernel_self_test(KernelBenchReport& out, std::string* err = nullptr);

    // Full end-to-end streaming generation (supports DFlash-2 block=16 speculative decoding).
    bool generate(const std::vector<int32_t>& prompt_tokens,
                  const GenerateParams& params,
                  const std::function<bool(int32_t token_id, const std::string& text)>& on_token,
                  GenerateStats& out_stats,
                  std::string* err = nullptr);

    // Evaluates prompt_tokens and returns top-K logprobs for the next token (for parity tests).
    bool eval_prompt_top_logprobs(const std::vector<int32_t>& prompt_tokens,
                                  uint32_t k,
                                  std::vector<TokenLogprob>& out_top,
                                  std::string* err = nullptr);

    // Resets active KV cache state (and optionally saves/loads named NVMe session slots).
    void reset_kv_cache();
    bool save_session_slot(const std::string& slot_key, std::string* err = nullptr);
    bool load_session_slot(const std::string& slot_key, std::string* err = nullptr);

    // Zero-RAM idle unload: pages active session to NVMe (.glkv/.gldk), frees GPU KV/scratch
    // buffers, and advises the OS to reclaim mmap'd weight pages until the next request arrives.
    bool release_idle_memory();
    bool is_resident() const { return resident_; }

    // Power-aware Apple Silicon Eco Mode (duty-cycles GPU bursts to match 20W-65W adapters)
    void        set_eco_mode(EcoMode mode, uint32_t duty_pct = 25);
    EcoMode     eco_mode() const { return eco_mode_; }
    uint32_t    eco_duty_pct() const { return eco_duty_pct_; }
    PowerStatus query_power_status() const;

    // Live telemetry metrics for /metrics and /stats endpoints
    double   kv_cache_mib() const { return double(kv_layout_.total_bytes) / (1024.0 * 1024.0); }
    uint32_t max_ctx() const { return kv_layout_.max_ctx; }
    uint64_t total_prompt_tokens() const { return total_prompt_tokens_.load(std::memory_order_relaxed); }
    uint64_t total_cached_tokens() const { return total_cached_tokens_.load(std::memory_order_relaxed); }
    uint64_t total_generated_tokens() const { return total_generated_tokens_.load(std::memory_order_relaxed); }
    double   avg_prefill_tps() const { return total_prefill_ms_ > 0.0 ? double(total_prompt_tokens() - total_cached_tokens()) * 1000.0 / total_prefill_ms_ : 0.0; }
    double   avg_decode_tps()  const { return total_decode_ms_  > 0.0 ? double(total_generated_tokens()) * 1000.0 / total_decode_ms_ : 0.0; }
    double   spec_accept_rate() const { return total_spec_drafted_ > 0 ? double(total_spec_accepted_) / double(total_spec_drafted_) : 0.0; }
    bool     live_generating() const { return live_generating_.load(std::memory_order_relaxed); }
    uint32_t live_phase() const { return live_phase_.load(std::memory_order_relaxed); } // 0=idle, 1=prefill, 2=decode
    double   live_tps() const { return double(live_tps_x100_.load(std::memory_order_relaxed)) / 100.0; }
    uint32_t live_turn_tokens() const { return live_turn_tokens_.load(std::memory_order_relaxed); }
    uint32_t active_ctx_tokens() const { return active_ctx_tokens_.load(std::memory_order_relaxed); }
    uint32_t ram_slots_used() const { return ram_slots_used_.load(std::memory_order_relaxed); }
    uint64_t ram_slot_hits() const { return ram_slot_hits_.load(std::memory_order_relaxed); }
    uint64_t nvme_slot_hits() const { return nvme_slot_hits_.load(std::memory_order_relaxed); }

    const MetalDeviceInfo& device_info() const { return dev_info_; }
    const GlimmerConfig&   config() const { return cfg_; }
    const DFlash2Config&   draft_config() const { return draft_cfg_; }
    const Tokenizer&       tokenizer() const { return tokenizer_; }
    bool                   has_draft() const { return has_draft_; }
    bool                   has_lora()  const { return has_lora_; }
    bool                   is_loaded() const { return loaded_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    MetalDeviceInfo dev_info_;
    EngineOptions   opts_;
    GlimmerConfig   cfg_;
    DFlash2Config   draft_cfg_;
    KvCacheLayout   kv_layout_;
    Tokenizer       tokenizer_;

    GgufFile        base_gguf_;
    GgufFile        draft_gguf_;
    GgufFile        lora_gguf_;

    bool            has_draft_ = false;
    bool            has_lora_  = false;
    bool            loaded_    = false;
    bool            resident_  = false;
    EcoMode         eco_mode_  = EcoMode::Off;
    uint32_t        eco_duty_pct_ = 25;

    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_cached_tokens_{0};
    std::atomic<uint64_t> total_generated_tokens_{0};
    double                total_prefill_ms_       = 0.0;
    double                total_decode_ms_        = 0.0;
    uint64_t              total_spec_drafted_     = 0;
    uint64_t              total_spec_accepted_    = 0;

    std::atomic<bool>     live_generating_{false};
    std::atomic<uint32_t> live_phase_{0};
    std::atomic<uint64_t> live_tps_x100_{0};
    std::atomic<uint32_t> live_turn_tokens_{0};
    std::atomic<uint32_t> active_ctx_tokens_{0};
    std::atomic<uint32_t> ram_slots_used_{0};
    std::atomic<uint64_t> ram_slot_hits_{0};
    std::atomic<uint64_t> nvme_slot_hits_{0};
};

} // namespace glint

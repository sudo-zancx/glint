#pragma once

#include "glint/model.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glint {

// Hybrid SWA-2048 + Global KV cache layout tailored for Muse Glimmer 1.5 (16:1 GQA).
// Because 39 of 52 layers use a 2048-token sliding window and n_head_kv = 2:
//   - 39 SWA layers  = 39 * 2048 * 2 * 128 * 2B * 2 (K+V) =  78.0 MiB fixed!
//   - 13 Full layers = 13 * max_ctx * 2 * 128 * 2B * 2     = 507.8 MiB @ 40k ctx!
// Total FP16 KV cache at 40k tokens is only 585.8 MiB per slot.
struct KvLayerSlice {
    uint32_t layer_id      = 0;
    bool     is_swa        = true;
    uint32_t capacity_toks = 2048; // 2048 for SWA layers, max_ctx for global layers
    uint64_t k_offset      = 0;    // byte offset in unified KV buffer
    uint64_t v_offset      = 0;    // byte offset in unified KV buffer
    size_t   bytes_per_tok = 512;  // n_head_kv * head_dim * sizeof(fp16)
};

struct KvCacheLayout {
    uint32_t max_ctx         = 65536;
    uint32_t sliding_window  = 2048;
    uint32_t n_head_kv       = 2;
    uint32_t head_dim        = 128;
    size_t   total_bytes     = 0;
    size_t   swa_bytes       = 0;
    size_t   global_bytes    = 0;
    std::vector<KvLayerSlice> layers;

    static KvCacheLayout build(const GlimmerConfig& cfg, uint32_t max_ctx, uint32_t swa_pad = 0);
};

// Binary NVMe slot snapshot for <150 ms session switching instead of 80-100 s re-prefill.
struct KvSlotHeader {
    uint32_t magic       = 0x474C4B56; // "GLKV"
    uint32_t version     = 1;
    uint32_t n_layers    = 0;
    uint32_t seq_len     = 0;
    uint32_t max_ctx     = 0;
    uint32_t swa_window  = 0;
    uint64_t payload_len = 0;
};

bool save_kv_slot_nvme(const std::string& path,
                       const KvCacheLayout& layout,
                       uint32_t seq_len,
                       const void* kv_base_ptr,
                       std::string* err = nullptr);

bool load_kv_slot_nvme(const std::string& path,
                       const KvCacheLayout& layout,
                       uint32_t& out_seq_len,
                       void* kv_base_ptr,
                       std::string* err = nullptr);

// Compact in-RAM hot slot snapshots for instant unified-memory multi-agent switching (zero SSD I/O).
bool pack_kv_slot_ram(const KvCacheLayout& layout,
                      uint32_t seq_len,
                      const void* kv_base_ptr,
                      std::vector<uint8_t>& out_buf);

bool unpack_kv_slot_ram(const std::vector<uint8_t>& buf,
                        const KvCacheLayout& layout,
                        uint32_t& out_seq_len,
                        void* kv_base_ptr,
                        std::string* err = nullptr);

bool write_ram_slot_to_nvme(const std::string& path,
                            const std::vector<uint8_t>& buf,
                            std::string* err = nullptr);

} // namespace glint

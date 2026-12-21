#include "glint/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace glint {

KvCacheLayout KvCacheLayout::build(const GlimmerConfig& cfg, uint32_t max_ctx, uint32_t swa_pad) {
    KvCacheLayout layout;
    layout.max_ctx        = max_ctx;
    layout.sliding_window = cfg.sliding_window;
    layout.n_head_kv      = cfg.n_head_kv;
    layout.head_dim       = cfg.head_dim;
    layout.layers.reserve(cfg.n_layers);

    const size_t bytes_per_tok = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(uint16_t);
    uint64_t cursor = 0;

    for (uint32_t i = 0; i < cfg.n_layers; ++i) {
        const bool is_swa = (i < cfg.is_swa_layer.size()) ? cfg.is_swa_layer[i] : ((i % 4) != 3);
        const uint32_t cap = is_swa ? std::min(max_ctx, cfg.sliding_window + swa_pad) : max_ctx;
        const size_t half_bytes = static_cast<size_t>(cap) * bytes_per_tok;

        // 256-byte align each tensor slice for optimal Apple Silicon Metal cache lines
        cursor = (cursor + 255u) & ~uint64_t(255u);
        KvLayerSlice sl;
        sl.layer_id      = i;
        sl.is_swa        = is_swa;
        sl.capacity_toks = cap;
        sl.bytes_per_tok = bytes_per_tok;
        sl.k_offset      = cursor;
        cursor          += half_bytes;
        cursor           = (cursor + 255u) & ~uint64_t(255u);
        sl.v_offset      = cursor;
        cursor          += half_bytes;

        if (is_swa) layout.swa_bytes    += 2 * half_bytes;
        else        layout.global_bytes += 2 * half_bytes;

        layout.layers.push_back(sl);
    }

    layout.total_bytes = static_cast<size_t>((cursor + 4095u) & ~uint64_t(4095u));
    return layout;
}

bool save_kv_slot_nvme(const std::string& path,
                       const KvCacheLayout& layout,
                       uint32_t seq_len,
                       const void* kv_base_ptr,
                       std::string* err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (err) *err = "Failed to open NVMe KV slot file for write: " + path;
        return false;
    }
    const auto* base = static_cast<const char*>(kv_base_ptr);

    // Compact write: only write active tokens [0..min(seq_len, cap)] per layer!
    uint64_t payload = 0;
    for (const auto& sl : layout.layers) {
        uint32_t active = std::min(seq_len, sl.capacity_toks);
        payload += 2ull * active * sl.bytes_per_tok;
    }

    KvSlotHeader hdr;
    hdr.n_layers    = static_cast<uint32_t>(layout.layers.size());
    hdr.seq_len     = seq_len;
    hdr.max_ctx     = layout.max_ctx;
    hdr.swa_window  = layout.sliding_window;
    hdr.payload_len = payload;
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    for (const auto& sl : layout.layers) {
        const size_t active_bytes = static_cast<size_t>(std::min(seq_len, sl.capacity_toks)) * sl.bytes_per_tok;
        out.write(base + sl.k_offset, static_cast<std::streamsize>(active_bytes));
        out.write(base + sl.v_offset, static_cast<std::streamsize>(active_bytes));
    }

    if (!out.good()) {
        if (err) *err = "I/O error writing NVMe KV slot file: " + path;
        return false;
    }
    return true;
}

bool load_kv_slot_nvme(const std::string& path,
                       const KvCacheLayout& layout,
                       uint32_t& out_seq_len,
                       void* kv_base_ptr,
                       std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "Failed to open NVMe KV slot file for read: " + path;
        return false;
    }
    KvSlotHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in.good() || hdr.magic != 0x474C4B56 || hdr.version != 1) {
        if (err) *err = "Invalid NVMe KV slot header";
        return false;
    }
    if (hdr.n_layers != layout.layers.size() || hdr.seq_len > layout.max_ctx) {
        if (err) *err = "NVMe KV slot dimensions incompatible with active layout";
        return false;
    }

    auto* base = static_cast<char*>(kv_base_ptr);
    for (const auto& sl : layout.layers) {
        const size_t active_bytes = static_cast<size_t>(std::min(hdr.seq_len, sl.capacity_toks)) * sl.bytes_per_tok;
        in.read(base + sl.k_offset, static_cast<std::streamsize>(active_bytes));
        in.read(base + sl.v_offset, static_cast<std::streamsize>(active_bytes));
    }
    if (!in.good()) {
        if (err) *err = "Truncated NVMe KV slot file";
        return false;
    }
    out_seq_len = hdr.seq_len;
    return true;
}

bool pack_kv_slot_ram(const KvCacheLayout& layout,
                      uint32_t seq_len,
                      const void* kv_base_ptr,
                      std::vector<uint8_t>& out_buf) {
    if (!kv_base_ptr || seq_len > layout.max_ctx) return false;
    const auto* base = static_cast<const uint8_t*>(kv_base_ptr);

    uint64_t payload = 0;
    for (const auto& sl : layout.layers) {
        const uint32_t active = std::min(seq_len, sl.capacity_toks);
        payload += 2ull * active * sl.bytes_per_tok;
    }

    KvSlotHeader hdr;
    hdr.n_layers    = static_cast<uint32_t>(layout.layers.size());
    hdr.seq_len     = seq_len;
    hdr.max_ctx     = layout.max_ctx;
    hdr.swa_window  = layout.sliding_window;
    hdr.payload_len = payload;

    out_buf.resize(sizeof(KvSlotHeader) + static_cast<size_t>(payload));
    uint8_t* dst = out_buf.data();
    std::memcpy(dst, &hdr, sizeof(KvSlotHeader));
    dst += sizeof(KvSlotHeader);

    for (const auto& sl : layout.layers) {
        const size_t active_bytes = static_cast<size_t>(std::min(seq_len, sl.capacity_toks)) * sl.bytes_per_tok;
        if (active_bytes > 0) {
            std::memcpy(dst, base + sl.k_offset, active_bytes);
            dst += active_bytes;
            std::memcpy(dst, base + sl.v_offset, active_bytes);
            dst += active_bytes;
        }
    }
    return true;
}

bool unpack_kv_slot_ram(const std::vector<uint8_t>& buf,
                        const KvCacheLayout& layout,
                        uint32_t& out_seq_len,
                        void* kv_base_ptr,
                        std::string* err) {
    if (!kv_base_ptr || buf.size() < sizeof(KvSlotHeader)) {
        if (err) *err = "RAM KV slot buffer too small";
        return false;
    }
    KvSlotHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(KvSlotHeader));
    if (hdr.magic != 0x474C4B56 || hdr.version != 1) {
        if (err) *err = "Invalid RAM KV slot header";
        return false;
    }
    if (hdr.n_layers != layout.layers.size() || hdr.seq_len > layout.max_ctx) {
        if (err) *err = "RAM KV slot dimensions incompatible with active layout";
        return false;
    }
    if (buf.size() < sizeof(KvSlotHeader) + static_cast<size_t>(hdr.payload_len)) {
        if (err) *err = "Truncated RAM KV slot buffer";
        return false;
    }

    const uint8_t* src = buf.data() + sizeof(KvSlotHeader);
    auto* base = static_cast<uint8_t*>(kv_base_ptr);
    for (const auto& sl : layout.layers) {
        const size_t active_bytes = static_cast<size_t>(std::min(hdr.seq_len, sl.capacity_toks)) * sl.bytes_per_tok;
        if (active_bytes > 0) {
            std::memcpy(base + sl.k_offset, src, active_bytes);
            src += active_bytes;
            std::memcpy(base + sl.v_offset, src, active_bytes);
            src += active_bytes;
        }
    }
    out_seq_len = hdr.seq_len;
    return true;
}

bool write_ram_slot_to_nvme(const std::string& path,
                            const std::vector<uint8_t>& buf,
                            std::string* err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (err) *err = "Failed to open NVMe KV slot file for write: " + path;
        return false;
    }
    if (!buf.empty()) {
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    if (!out.good()) {
        if (err) *err = "I/O error writing RAM KV slot to NVMe: " + path;
        return false;
    }
    return true;
}

} // namespace glint

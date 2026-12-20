#include "glint/gguf.hpp"
#include "glint/model.hpp"

#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace glint {

size_t ggml_type_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return 1;
        case GgmlType::F16:  return 1;
        case GgmlType::BF16: return 1;
        case GgmlType::Q4_0: return 32;
        case GgmlType::Q4_1: return 32;
        case GgmlType::Q8_0: return 32;
        case GgmlType::Q4_K: return 256;
        case GgmlType::Q6_K: return 256;
        default:             return 1;
    }
}

size_t ggml_type_byte_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return 4;
        case GgmlType::F16:  return 2;
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;
        case GgmlType::Q4_1: return 20;
        case GgmlType::Q8_0: return 34;
        case GgmlType::Q4_K: return 144;
        case GgmlType::Q6_K: return 210;
        default:             return 4;
    }
}

size_t ggml_tensor_bytes(GgmlType t, const std::vector<uint64_t>& dims) {
    if (dims.empty()) return 0;
    uint64_t ne = 1;
    for (uint64_t d : dims) ne *= d;
    size_t bs = ggml_type_block_size(t);
    size_t bb = ggml_type_byte_size(t);
    return static_cast<size_t>((ne / bs) * bb);
}

const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return "F32";
        case GgmlType::F16:  return "F16";
        case GgmlType::BF16: return "BF16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q6_K: return "Q6_K";
        default:             return "UNKNOWN";
    }
}

float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1u; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t  exp  = int32_t((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10u) | (mant >> 13u));
}

float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16u;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline void get_scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]      >> 6) << 4);
    }
}

void dequantize_row_q4k(const BlockQ4K* blocks, size_t n_elements, float* out) {
    const size_t nb = n_elements / 256;
    for (size_t i = 0; i < nb; ++i) {
        const float d    = fp16_to_f32(blocks[i].d);
        const float dmin = fp16_to_f32(blocks[i].dmin);
        const uint8_t* q = blocks[i].qs;
        float* y = out + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_cpu(is + 0, blocks[i].scales, sc, m);
            const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_cpu(is + 1, blocks[i].scales, sc, m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) y[j + l]      = d1 * float(q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * float(q[l] >> 4)   - m2;
            q  += 32;
            is += 2;
        }
    }
}

namespace {

struct Cursor {
    const uint8_t* ptr = nullptr;
    const uint8_t* end = nullptr;

    bool ok(size_t n) const { return ptr + n <= end; }

    template <typename T>
    bool read(T& out) {
        if (!ok(sizeof(T))) return false;
        std::memcpy(&out, ptr, sizeof(T));
        ptr += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !ok(static_cast<size_t>(len))) return false;
        out.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return true;
    }
};

bool skip_gguf_val(Cursor& c, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: if (!c.ok(1)) return false; c.ptr += 1; return true;
        case 2: case 3:         if (!c.ok(2)) return false; c.ptr += 2; return true;
        case 4: case 5: case 6: if (!c.ok(4)) return false; c.ptr += 4; return true;
        case 10: case 11: case 12: if (!c.ok(8)) return false; c.ptr += 8; return true;
        case 8: { std::string s; return c.read_string(s); }
        case 9: {
            uint32_t et = 0; uint64_t n = 0;
            if (!c.read(et) || !c.read(n)) return false;
            for (uint64_t i = 0; i < n; ++i) {
                if (!skip_gguf_val(c, et)) return false;
            }
            return true;
        }
        default: return false;
    }
}

bool read_gguf_value(Cursor& c, uint32_t vt, GgufValue& out, bool keep_large_array) {
    switch (vt) {
        case 0:  { uint8_t  v; if (!c.read(v)) return false; out = v; return true; }
        case 1:  { int8_t   v; if (!c.read(v)) return false; out = v; return true; }
        case 2:  { uint16_t v; if (!c.read(v)) return false; out = v; return true; }
        case 3:  { int16_t  v; if (!c.read(v)) return false; out = v; return true; }
        case 4:  { uint32_t v; if (!c.read(v)) return false; out = v; return true; }
        case 5:  { int32_t  v; if (!c.read(v)) return false; out = v; return true; }
        case 6:  { float    v; if (!c.read(v)) return false; out = v; return true; }
        case 7:  { uint8_t  v; if (!c.read(v)) return false; out = (v != 0); return true; }
        case 8:  { std::string s; if (!c.read_string(s)) return false; out = std::move(s); return true; }
        case 10: { uint64_t v; if (!c.read(v)) return false; out = v; return true; }
        case 11: { int64_t  v; if (!c.read(v)) return false; out = v; return true; }
        case 12: { double   v; if (!c.read(v)) return false; out = v; return true; }
        case 9: {
            uint32_t et = 0; uint64_t n = 0;
            if (!c.read(et) || !c.read(n)) return false;
            if (!keep_large_array && n > 1024) {
                for (uint64_t i = 0; i < n; ++i) {
                    if (!skip_gguf_val(c, et)) return false;
                }
                out = uint64_t(n);
                return true;
            }
            if (et == 5) {
                std::vector<int32_t> arr(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) if (!c.read(arr[i])) return false;
                out = std::move(arr);
                return true;
            }
            if (et == 4) {
                std::vector<uint32_t> arr(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) if (!c.read(arr[i])) return false;
                out = std::move(arr);
                return true;
            }
            if (et == 6) {
                std::vector<float> arr(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) if (!c.read(arr[i])) return false;
                out = std::move(arr);
                return true;
            }
            if (et == 7) {
                std::vector<bool> arr(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) {
                    uint8_t b = 0;
                    if (!c.read(b)) return false;
                    arr[i] = (b != 0);
                }
                out = std::move(arr);
                return true;
            }
            if (et == 8) {
                std::vector<std::string> arr;
                arr.reserve(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) {
                    std::string s;
                    if (!c.read_string(s)) return false;
                    arr.push_back(std::move(s));
                }
                out = std::move(arr);
                return true;
            }
            for (uint64_t i = 0; i < n; ++i) if (!skip_gguf_val(c, et)) return false;
            out = uint64_t(n);
            return true;
        }
        default: return false;
    }
}

} // namespace

GgufFile::~GgufFile() { close(); }

GgufFile::GgufFile(GgufFile&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      mapped_(other.mapped_),
      file_size_(other.file_size_),
      data_offset_(other.data_offset_),
      kv_(std::move(other.kv_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)) {
    other.fd_ = -1;
    other.mapped_ = nullptr;
    other.file_size_ = 0;
}

GgufFile& GgufFile::operator=(GgufFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        mapped_ = other.mapped_;
        file_size_ = other.file_size_;
        data_offset_ = other.data_offset_;
        kv_ = std::move(other.kv_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.file_size_ = 0;
    }
    return *this;
}

void GgufFile::close() {
#if !defined(_WIN32)
    if (mapped_ != nullptr && file_size_ > 0) {
        munmap(mapped_, file_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
    mapped_ = nullptr;
    fd_ = -1;
    file_size_ = 0;
    data_offset_ = 0;
    kv_.clear();
    tensors_.clear();
    tensor_index_.clear();
}

bool GgufFile::open(const std::string& path, std::string* err) {
    close();
#if defined(_WIN32)
    if (err) *err = "Zero-copy mmap GGUF loader targets macOS / POSIX";
    return false;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        if (err) *err = "Invalid GGUF file size: " + path;
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
        if (err) *err = "mmap failed for GGUF file: " + path;
        close();
        return false;
    }
    mapped_ = static_cast<uint8_t*>(p);
    path_ = path;

    Cursor c{mapped_, mapped_ + file_size_};
    char magic[4]{};
    if (!c.ok(4)) { close(); return false; }
    std::memcpy(magic, c.ptr, 4);
    c.ptr += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        if (err) *err = "Not a valid GGUF file (bad magic)";
        close();
        return false;
    }

    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.read(version) || !c.read(n_tensors) || !c.read(n_kv)) {
        if (err) *err = "Truncated GGUF header";
        close();
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!c.read_string(key) || !c.read(vt)) {
            if (err) *err = "Truncated GGUF metadata entry";
            close();
            return false;
        }
        bool keep_large = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
        GgufValue val;
        if (!read_gguf_value(c, vt, val, keep_large)) {
            if (err) *err = "Failed reading GGUF metadata key: " + key;
            close();
            return false;
        }
        kv_.emplace(std::move(key), std::move(val));
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo info;
        uint32_t n_dims = 0;
        uint32_t tt = 0;
        if (!c.read_string(info.name) || !c.read(n_dims)) {
            if (err) *err = "Truncated GGUF tensor table";
            close();
            return false;
        }
        info.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!c.read(info.dims[d])) { close(); return false; }
        }
        if (!c.read(tt) || !c.read(info.offset)) { close(); return false; }
        info.type = static_cast<GgmlType>(tt);
        info.nbytes = ggml_tensor_bytes(info.type, info.dims);
        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    uint64_t align = get_u32("general.alignment", 32);
    if (align == 0) align = 32;
    uint64_t pos = static_cast<uint64_t>(c.ptr - mapped_);
    data_offset_ = ((pos + align - 1) / align) * align;
    return true;
#endif
}

const TensorInfo* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return (it == tensor_index_.end()) ? nullptr : &tensors_[it->second];
}

std::string GgufFile::get_string(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    if (it != kv_.end()) if (auto* p = std::get_if<std::string>(&it->second)) return *p;
    return def;
}

uint32_t GgufFile::get_u32(const std::string& key, uint32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<uint32_t>(&it->second)) return *p;
    if (auto* p = std::get_if<int32_t>(&it->second))  return static_cast<uint32_t>(*p);
    if (auto* p = std::get_if<uint64_t>(&it->second)) return static_cast<uint32_t>(*p);
    return def;
}

int32_t GgufFile::get_i32(const std::string& key, int32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<int32_t>(&it->second))  return *p;
    if (auto* p = std::get_if<uint32_t>(&it->second)) return static_cast<int32_t>(*p);
    return def;
}

float GgufFile::get_f32(const std::string& key, float def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<float>(&it->second))  return *p;
    if (auto* p = std::get_if<double>(&it->second)) return static_cast<float>(*p);
    return def;
}

bool GgufFile::get_bool(const std::string& key, bool def) const {
    auto it = kv_.find(key);
    if (it != kv_.end()) if (auto* p = std::get_if<bool>(&it->second)) return *p;
    return def;
}

std::vector<int32_t> GgufFile::get_i32_array(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* p = std::get_if<std::vector<int32_t>>(&it->second)) return *p;
    if (auto* p = std::get_if<std::vector<uint32_t>>(&it->second)) {
        std::vector<int32_t> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = static_cast<int32_t>((*p)[i]);
        return out;
    }
    return {};
}

std::vector<bool> GgufFile::get_bool_array(const std::string& key) const {
    auto it = kv_.find(key);
    if (it != kv_.end()) if (auto* p = std::get_if<std::vector<bool>>(&it->second)) return *p;
    return {};
}

std::vector<std::string> GgufFile::get_str_array(const std::string& key) const {
    auto it = kv_.find(key);
    if (it != kv_.end()) if (auto* p = std::get_if<std::vector<std::string>>(&it->second)) return *p;
    return {};
}

GlimmerConfig GlimmerConfig::from_gguf(const GgufFile& f) {
    GlimmerConfig c;
    c.n_layers       = f.get_u32("muse-glimmer.block_count", 52);
    c.n_embd         = f.get_u32("muse-glimmer.embedding_length", 6656);
    c.n_ff           = f.get_u32("muse-glimmer.feed_forward_length", 19968);
    c.n_head         = f.get_u32("muse-glimmer.attention.head_count", 32);
    c.n_head_kv      = f.get_u32("muse-glimmer.attention.head_count_kv", 2);
    c.head_dim       = f.get_u32("muse-glimmer.attention.key_length", 128);
    c.vocab_size     = f.get_u32("muse-glimmer.vocab_size", 202048);
    c.sliding_window = f.get_u32("muse-glimmer.attention.sliding_window", 2048);
    c.rope_freq_base = f.get_f32("muse-glimmer.rope.freq_base", 500000.0f);
    c.rope_freq_swa  = f.get_f32("muse-glimmer.rope.freq_base_swa", c.rope_freq_base);
    c.rms_eps        = f.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    c.logit_scale    = f.get_f32("muse-glimmer.logit_scale", 0.196116135f);
    c.logit_softcap  = f.get_f32("muse-glimmer.final_logit_softcapping", 20.0f);
    c.bos_token_id   = f.get_u32("tokenizer.ggml.bos_token_id", 200000);
    c.eos_token_id   = f.get_u32("tokenizer.ggml.eos_token_id", 200001);
    c.eot_token_id   = f.get_u32("tokenizer.ggml.eot_token_id", 200008);
    c.is_swa_layer   = f.get_bool_array("muse-glimmer.attention.sliding_window_pattern");
    if (c.is_swa_layer.size() != c.n_layers) {
        c.is_swa_layer.resize(c.n_layers);
        for (uint32_t i = 0; i < c.n_layers; ++i) c.is_swa_layer[i] = ((i % 4) != 3);
    }
    return c;
}

DFlash2Config DFlash2Config::from_gguf(const GgufFile& f) {
    DFlash2Config c;
    c.n_layers         = f.get_u32("dflash.block_count", 5);
    c.n_embd           = f.get_u32("dflash.embedding_length", 6656);
    c.n_ff             = f.get_u32("dflash.feed_forward_length", 19968);
    c.n_head           = f.get_u32("dflash.attention.head_count", 32);
    c.n_head_kv        = f.get_u32("dflash.attention.head_count_kv", 8);
    c.head_dim         = f.get_u32("dflash.attention.key_length", 128);
    c.block_size       = f.get_u32("dflash.block_size", 16);
    c.conv_kernel_size = f.get_u32("dflash.conv_kernel_size", 2);
    c.conv_group_size  = f.get_u32("dflash.conv_group_size", 16);
    c.selector_rank    = f.get_u32("dflash.selector_rank", 256);
    c.selector_top_k   = f.get_u32("dflash.selector_top_k", 16);
    c.sliding_window   = f.get_u32("dflash.attention.sliding_window", 2048);
    c.mask_token_id    = f.get_u32("tokenizer.ggml.mask_token_id", 201818);
    c.rope_freq_base   = f.get_f32("dflash.rope.freq_base", 500000.0f);
    c.rms_eps          = f.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    c.causal_attn      = f.get_bool("dflash.attention.causal", false);
    c.target_layers    = f.get_i32_array("dflash.target_layers");
    if (c.target_layers.empty()) c.target_layers = {2, 14, 26, 38, 50};
    return c;
}

} // namespace glint

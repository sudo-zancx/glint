#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace glint {

// GGML tensor quantization types used by Muse Glimmer 1.5, DFlash-2, and Rank-1 LoRA
enum class GgmlType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
    BF16 = 30,
};

// Exact binary layout of GGML Q4_K super-block (256 weights = 144 bytes, 4.5 bits/weight)
struct alignas(2) BlockQ4K {
    uint16_t d;           // FP16 super-block scale for quantized scales
    uint16_t dmin;        // FP16 super-block scale for quantized mins
    uint8_t  scales[12];  // 8x 6-bit scales + 8x 6-bit mins packed in 12 bytes
    uint8_t  qs[128];     // 256x 4-bit weights (4 chunks of 64: low nibbles 0..31, high nibbles 32..63)
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be exactly 144 bytes");

size_t ggml_type_block_size(GgmlType t);
size_t ggml_type_byte_size(GgmlType t);
size_t ggml_tensor_bytes(GgmlType t, const std::vector<uint64_t>& dims);
const char* ggml_type_name(GgmlType t);

// Scalar & array metadata value from GGUF v3 header
using GgufValue = std::variant<
    uint8_t, int8_t, uint16_t, int16_t,
    uint32_t, int32_t, uint64_t, int64_t,
    float, double, bool, std::string,
    std::vector<int32_t>,
    std::vector<uint32_t>,
    std::vector<float>,
    std::vector<bool>,
    std::vector<std::string>
>;

struct TensorInfo {
    std::string           name;
    std::vector<uint64_t> dims;   // GGML order: dims[0] is fastest-varying (K for weights [K, N])
    GgmlType              type = GgmlType::F32;
    uint64_t              offset = 0; // byte offset from data_offset
    size_t                nbytes = 0;
};

// Zero-copy memory-mapped GGUF v3 reader.
// Maps the entire model directly into Apple Silicon Unified Memory without copying weights.
class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&& other) noexcept;
    GgufFile& operator=(GgufFile&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    bool is_open() const { return mapped_ != nullptr; }
    const std::string& path() const { return path_; }
    const uint8_t* base_ptr() const { return mapped_; }
    size_t file_size() const { return file_size_; }
    uint64_t data_offset() const { return data_offset_; }

    const TensorInfo* find_tensor(const std::string& name) const;
    const uint8_t* tensor_data(const TensorInfo& t) const { return mapped_ + data_offset_ + t.offset; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    // Typed metadata helpers
    std::string get_string(const std::string& key, const std::string& def = "") const;
    uint32_t    get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t     get_i32(const std::string& key, int32_t def = 0) const;
    float       get_f32(const std::string& key, float def = 0.0f) const;
    bool        get_bool(const std::string& key, bool def = false) const;
    std::vector<int32_t>     get_i32_array(const std::string& key) const;
    std::vector<bool>        get_bool_array(const std::string& key) const;
    std::vector<std::string> get_str_array(const std::string& key) const;

private:
    std::string path_;
    int         fd_ = -1;
    uint8_t*    mapped_ = nullptr;
    size_t      file_size_ = 0;
    uint64_t    data_offset_ = 0;

    std::unordered_map<std::string, GgufValue> kv_;
    std::vector<TensorInfo>                    tensors_;
    std::unordered_map<std::string, size_t>    tensor_index_;
};

// CPU reference helpers for Q4_K / FP16 / BF16 verification in tests
float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
float bf16_to_f32(uint16_t b);
void dequantize_row_q4k(const BlockQ4K* blocks, size_t n_elements, float* out);

} // namespace glint

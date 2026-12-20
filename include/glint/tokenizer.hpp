#pragma once

#include "glint/gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace glint {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // Raw JSON object string
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json; // Raw JSON schema string
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
};

// Fast byte-level BPE tokenizer loaded directly from Muse Glimmer 1.5 GGUF metadata.
class Tokenizer {
public:
    bool load_from_gguf(const GgufFile& f, std::string* err = nullptr);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string          decode(const std::vector<int32_t>& ids) const;
    std::string          decode_token(int32_t id) const;

    // Renders Muse Glimmer 1.5 native chat template (<|start|>role<|message|>...<|eot|>)
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt = true,
                            const std::string& reasoning_effort = "medium",
                            const std::vector<ToolDef>& tools = {}) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_piece_.size()); }
    int32_t  bos_id() const { return bos_id_; }
    int32_t  eos_id() const { return eos_id_; }
    int32_t  eot_id() const { return eot_id_; }

private:
    std::vector<std::string>              id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    int32_t bos_id_ = 200000;
    int32_t eos_id_ = 200001;
    int32_t eot_id_ = 200008;
};

} // namespace glint

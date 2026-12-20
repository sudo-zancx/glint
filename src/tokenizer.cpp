#include "glint/tokenizer.hpp"

#include <algorithm>
#include <limits>
#include <sstream>

namespace glint {

namespace {

// Standard GPT-2 reversible byte-to-UTF-8-char table used by Muse Glimmer's BPE vocab
std::string byte_to_gpt2_utf8(uint8_t b) {
    auto encode_cp = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };

    static std::vector<std::string> table = [&]() {
        std::vector<int> bs;
        for (int i = 33; i <= 126; ++i) bs.push_back(i);
        for (int i = 161; i <= 172; ++i) bs.push_back(i);
        for (int i = 174; i <= 255; ++i) bs.push_back(i);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b0 = 0; b0 < 256; ++b0) {
            if (std::find(bs.begin(), bs.end(), b0) == bs.end()) {
                bs.push_back(b0);
                cs.push_back(256 + n);
                ++n;
            }
        }
        std::vector<std::string> out(256);
        for (size_t i = 0; i < bs.size(); ++i) {
            out[bs[i]] = encode_cp(static_cast<uint32_t>(cs[i]));
        }
        return out;
    }();
    return table[b];
}

const std::unordered_map<std::string, uint8_t>& gpt2_utf8_to_byte() {
    static std::unordered_map<std::string, uint8_t> rev = []() {
        std::unordered_map<std::string, uint8_t> m;
        for (int b = 0; b < 256; ++b) {
            m[byte_to_gpt2_utf8(static_cast<uint8_t>(b))] = static_cast<uint8_t>(b);
        }
        return m;
    }();
    return rev;
}

} // namespace

bool Tokenizer::load_from_gguf(const GgufFile& f, std::string* err) {
    id_to_piece_ = f.get_str_array("tokenizer.ggml.tokens");
    if (id_to_piece_.empty()) {
        if (err) *err = "GGUF missing tokenizer.ggml.tokens";
        return false;
    }
    piece_to_id_.clear();
    special_to_id_.clear();
    piece_to_id_.reserve(id_to_piece_.size() * 2);

    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const auto& p = id_to_piece_[i];
        piece_to_id_[p] = static_cast<int32_t>(i);
        if (p.size() >= 4 && p.rfind("<|", 0) == 0 && p.substr(p.size() - 2) == "|>") {
            special_to_id_[p] = static_cast<int32_t>(i);
        }
    }

    auto merges = f.get_str_array("tokenizer.ggml.merges");
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i]] = static_cast<int32_t>(i);
    }

    bos_id_ = f.get_i32("tokenizer.ggml.bos_token_id", 200000);
    eos_id_ = f.get_i32("tokenizer.ggml.eos_token_id", 200001);
    eot_id_ = f.get_i32("tokenizer.ggml.eot_token_id", 200008);
    return true;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    // Encode byte-level BPE while preserving <|...|> control tokens atomically
    auto encode_chunk = [&](const std::string& chunk) {
        if (chunk.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char c : chunk) syms.push_back(byte_to_gpt2_utf8(c));

        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t  best_pos  = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merge_ranks_.find(pair);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == syms.size()) break;
            syms[best_pos] += syms[best_pos + 1];
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
        }

        for (const auto& s : syms) {
            auto it = piece_to_id_.find(s);
            if (it != piece_to_id_.end()) out.push_back(it->second);
        }
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t sp = text.find("<|", pos);
        if (sp == std::string::npos) {
            encode_chunk(text.substr(pos));
            break;
        }
        size_t ep = text.find("|>", sp + 2);
        if (ep == std::string::npos) {
            encode_chunk(text.substr(pos));
            break;
        }
        std::string tok = text.substr(sp, (ep + 2) - sp);
        auto it = special_to_id_.find(tok);
        if (it != special_to_id_.end()) {
            if (sp > pos) encode_chunk(text.substr(pos, sp - pos));
            out.push_back(it->second);
            pos = ep + 2;
        } else {
            encode_chunk(text.substr(pos, (sp + 2) - pos));
            pos = sp + 2;
        }
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
    const std::string& p = id_to_piece_[id];
    if (special_to_id_.count(p)) return p;

    const auto& rev = gpt2_utf8_to_byte();
    std::string out;
    for (size_t i = 0; i < p.size();) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        if (i + len > p.size()) len = p.size() - i;
        std::string ch = p.substr(i, len);
        auto it = rev.find(ch);
        if (it != rev.end()) out.push_back(static_cast<char>(it->second));
        else out += ch;
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   bool add_generation_prompt,
                                   const std::string& reasoning_effort) const {
    std::ostringstream oss;
    oss << "<|start|>system<|message|>Reasoning: " << reasoning_effort << "<|eot|>";
    for (const auto& m : messages) {
        if (m.role == "system") {
            oss << "<|start|>system<|message|>" << m.content << "<|eot|>";
        } else if (m.role == "user") {
            oss << "<|start|>user<|message|>" << m.content << "<|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                oss << "<|start|>assistant to=self<|message|>" << m.reasoning_content << "<|eom|>";
            }
            oss << "<|start|>assistant to=user<|message|>" << m.content << "<|eot|>";
        }
    }
    if (add_generation_prompt) {
        oss << "<|start|>assistant";
    }
    return oss.str();
}

} // namespace glint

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

    // Pre-tokenize text into GPT-2 / Llama-4 / Inkling2 style short segments so
    // BPE never merges across word boundaries and 40k+ prompts encode in milliseconds.
    auto is_ascii_letter = [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    auto is_ascii_digit = [](unsigned char c) {
        return (c >= '0' && c <= '9');
    };
    auto is_letter_byte = [&](unsigned char c) {
        return is_ascii_letter(c) || c >= 0x80; // UTF-8 multibyte letters/symbols
    };
    auto is_space_only = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\v' || c == '\f';
    };
    auto is_newline = [](unsigned char c) {
        return c == '\n' || c == '\r';
    };
    auto is_ws = [&](unsigned char c) {
        return is_space_only(c) || is_newline(c);
    };
    auto match_contraction = [](const std::string& s, size_t p) -> size_t {
        if (p + 1 >= s.size() || s[p] != '\'') return 0;
        unsigned char c1 = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(s[p + 1])));
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (p + 2 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(s[p + 2])));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    };

    auto encode_word = [&](const std::string& word) {
        if (word.empty()) return;
        // Fast path: check if entire mapped word is directly in vocab
        std::vector<std::string> syms;
        syms.reserve(word.size());
        std::string whole;
        whole.reserve(word.size() * 2);
        for (unsigned char c : word) {
            const std::string& g = byte_to_gpt2_utf8(c);
            syms.push_back(g);
            whole += g;
        }
        auto whole_it = piece_to_id_.find(whole);
        if (whole_it != piece_to_id_.end()) {
            out.push_back(whole_it->second);
            return;
        }

        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t  best_pos  = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair;
                pair.reserve(syms[i].size() + 1 + syms[i + 1].size());
                pair += syms[i];
                pair.push_back(' ');
                pair += syms[i + 1];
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

    auto encode_chunk = [&](const std::string& chunk) {
        const size_t n = chunk.size();
        size_t i = 0;
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(chunk[i]);

            // Rule 1 (Inkling2 / Llama-4): [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
            const bool direct_letter = is_letter_byte(c);
            const bool prefixed_letter = !direct_letter && !is_newline(c) && !is_ascii_digit(c)
                                      && (i + 1 < n) && is_letter_byte(static_cast<unsigned char>(chunk[i + 1]));
            if (direct_letter || prefixed_letter) {
                size_t j = prefixed_letter ? (i + 1) : i;
                while (j < n && is_letter_byte(static_cast<unsigned char>(chunk[j]))) ++j;
                j += match_contraction(chunk, j);
                encode_word(chunk.substr(i, j - i));
                i = j;
                continue;
            }

            // Rule 2: Digits (1..3 digits per chunk)
            if (is_ascii_digit(c)) {
                size_t j = i + 1;
                while (j < n && (j - i) < 3 && is_ascii_digit(static_cast<unsigned char>(chunk[j]))) ++j;
                encode_word(chunk.substr(i, j - i));
                i = j;
                continue;
            }

            // Rule 3:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            const bool is_punct = !is_ws(c) && !is_letter_byte(c) && !is_ascii_digit(c);
            const bool space_punct = (c == ' ') && (i + 1 < n)
                                  && !is_ws(static_cast<unsigned char>(chunk[i + 1]))
                                  && !is_letter_byte(static_cast<unsigned char>(chunk[i + 1]))
                                  && !is_ascii_digit(static_cast<unsigned char>(chunk[i + 1]));
            if (is_punct || space_punct) {
                size_t j = space_punct ? (i + 2) : (i + 1);
                while (j < n) {
                    unsigned char ch = static_cast<unsigned char>(chunk[j]);
                    if (is_ws(ch) || is_letter_byte(ch) || is_ascii_digit(ch)) break;
                    ++j;
                }
                while (j < n) {
                    unsigned char ch = static_cast<unsigned char>(chunk[j]);
                    if (is_newline(ch) || ch == '/') ++j;
                    else break;
                }
                encode_word(chunk.substr(i, j - i));
                i = j;
                continue;
            }

            // Rule 4: \s*[\r\n]+
            if (is_ws(c)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_ws(static_cast<unsigned char>(chunk[j]))) {
                    if (is_newline(static_cast<unsigned char>(chunk[j]))) last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    encode_word(chunk.substr(i, (last_nl + 1) - i));
                    i = last_nl + 1;
                    continue;
                }
                // Rule 5: \s+(?!\S) -> leave trailing single whitespace if followed by non-whitespace
                if (j > i + 1 && j < n && !is_ws(static_cast<unsigned char>(chunk[j]))) {
                    --j;
                }
                // Rule 6: \s+
                encode_word(chunk.substr(i, j - i));
                i = j;
                continue;
            }

            encode_word(chunk.substr(i, 1));
            ++i;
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

namespace {

std::string esc_template_text(const std::string& in) {
    std::string s = in;
    auto replace_all = [&](const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all("<|", "< |");
    replace_all("<image>", "< image>");
    replace_all("<video>", "< video>");
    return s;
}

std::string esc_header_text(const std::string& in) {
    std::string s = esc_template_text(in);
    for (char& c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

std::string esc_attr_text(const std::string& in) {
    std::string s = esc_header_text(in);
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;";  break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;";  break;
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

std::string json_quote_str(const std::string& in) {
    std::string out = "\"";
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

// Parse flat or nested JSON object string {"k": v, ...} into ATEM <atem:parameter> blocks
std::string render_atem_call(const ToolCall& tc) {
    std::ostringstream oss;
    oss << "<atem:function_calls>\n<atem:invoke name=\"" << esc_attr_text(tc.name) << "\">\n";
    const std::string& js = tc.arguments_json;
    size_t i = 0, n = js.size();
    auto skip_ws = [&]() { while (i < n && (js[i] == ' ' || js[i] == '\t' || js[i] == '\n' || js[i] == '\r')) ++i; };
    auto parse_str = [&](std::string& out) -> bool {
        skip_ws();
        if (i >= n || js[i] != '"') return false;
        ++i;
        out.clear();
        while (i < n && js[i] != '"') {
            if (js[i] == '\\' && i + 1 < n) {
                ++i;
                switch (js[i]) {
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    default: out.push_back(js[i]); break;
                }
            } else {
                out.push_back(js[i]);
            }
            ++i;
        }
        if (i < n && js[i] == '"') ++i;
        return true;
    };

    skip_ws();
    if (i < n && js[i] == '{') {
        ++i;
        while (i < n) {
            skip_ws();
            if (i >= n || js[i] == '}') break;
            std::string key;
            if (!parse_str(key)) break;
            skip_ws();
            if (i < n && js[i] == ':') ++i;
            skip_ws();
            std::string val;
            if (i < n && js[i] == '"') {
                parse_str(val);
            } else {
                size_t start = i;
                int depth = 0;
                bool in_s = false;
                while (i < n) {
                    char c = js[i];
                    if (in_s) {
                        if (c == '\\' && i + 1 < n) { i += 2; continue; }
                        if (c == '"') in_s = false;
                    } else {
                        if (c == '"') in_s = true;
                        else if (c == '{' || c == '[') ++depth;
                        else if (c == '}' || c == ']') {
                            if (depth == 0) break;
                            --depth;
                        } else if (c == ',' && depth == 0) {
                            break;
                        }
                    }
                    ++i;
                }
                val = js.substr(start, i - start);
                while (!val.empty() && (val.back() == ' ' || val.back() == '\n' || val.back() == '\r' || val.back() == '\t')) {
                    val.pop_back();
                }
            }
            oss << "<atem:parameter name=\"" << esc_attr_text(key) << "\">"
                << esc_template_text(val) << "</atem:parameter>\n";
            skip_ws();
            if (i < n && js[i] == ',') ++i;
        }
    }
    oss << "</atem:invoke>\n</atem:function_calls>";
    return oss.str();
}

} // namespace

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   bool add_generation_prompt,
                                   const std::string& reasoning_effort,
                                   const std::vector<ToolDef>& tools) const {
    int strength = 32;
    if (reasoning_effort == "low" || reasoning_effort == "off" || reasoning_effort == "none") strength = 8;
    else if (reasoning_effort == "medium") strength = 32;
    else if (reasoning_effort == "high") strength = 256;
    else if (reasoning_effort == "xhigh") strength = 512;

    std::string sys_instructions;
    size_t start_idx = 0;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
        sys_instructions = esc_template_text(messages[0].content);
        start_idx = 1;
    }

    std::ostringstream sys;
    sys << "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        << "Knowledge cutoff: 2026-02-28.";
    if (!sys_instructions.empty()) {
        sys << "\n\n" << sys_instructions;
    }

    if (!tools.empty()) {
        sys << "\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            << "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            << "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
            << "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
            << "</atem:invoke>\n</atem:function_calls>\n\n"
            << "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            << "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
            << "Here are the functions available in JSONSchema format:\n"
            << "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const auto& t : tools) {
            std::string params = t.parameters_json.empty()
                ? "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                : t.parameters_json;
            sys << "\n{\"name\": " << esc_template_text(json_quote_str(t.name))
                << ", \"description\": " << esc_template_text(json_quote_str(t.description))
                << ", \"parameters\": " << esc_template_text(params) << "}";
        }
        sys << "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
            << "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
            << "to=example_tool_name_1.example_function_name_1\n\n"
            << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
            << "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
            << "</atem:invoke>\n</atem:function_calls>\n\n"
            << "to=example_tool_name_2.example_function_name_2\n\n"
            << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
            << "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
            << "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
            << "</atem:invoke>\n</atem:function_calls>\n\n"
            << "Tool Use Constraints:\n"
            << "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, "
            << "emit them across separate messages in the same assistant turn, one per message.";
    }

    sys << "\n\nReasoning strength: " << strength << ".\n\n"
        << "Use the appropriate recipient for each message:\n\n"
        << "- \"self\": private reasoning and tool planning.\n"
        << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
        << "including messages sent to the user before or between tool calls.\n";
    if (!tools.empty()) {
        sys << "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    sys << "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
        << "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        << "# Valid recipients: \"self\", \"commentary\"";
    if (!tools.empty()) {
        sys << ", \"[func_name] (e.g., " << esc_header_text(tools[0].name) << ")\"";
    }
    sys << ", \"user\".";

    std::ostringstream oss;
    oss << "<|start|>system<|message|>" << sys.str() << "<|eot|>";

    for (size_t idx = start_idx; idx < messages.size(); ++idx) {
        const auto& m = messages[idx];
        const bool same_next = (idx + 1 < messages.size() && messages[idx + 1].role == m.role);
        const char* end_tok = same_next ? "<|eom|>" : "<|eot|>";

        if (m.role == "system" || m.role == "developer") {
            oss << "<|start|>" << m.role << "<|message|>" << esc_template_text(m.content) << "<|eot|>";
        } else if (m.role == "user") {
            oss << "<|start|>user<|message|>" << esc_template_text(m.content) << "<|eot|>";
        } else if (m.role == "tool") {
            std::string tname = m.name;
            if (tname.empty() && !m.tool_call_id.empty()) {
                for (const auto& prev : messages) {
                    for (const auto& tc : prev.tool_calls) {
                        if (tc.id == m.tool_call_id) { tname = tc.name; break; }
                    }
                    if (!tname.empty()) break;
                }
            }
            if (tname.empty()) tname = "tool";
            oss << "<|start|>tool " << esc_header_text(tname)
                << "<|message|><tool_output name=\"" << esc_attr_text(tname) << "\">\n"
                << esc_template_text(m.content) << "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                oss << "<|start|>assistant to=self<|message|>"
                    << esc_template_text(m.reasoning_content) << "<|eom|>";
            }
            std::string body = esc_template_text(m.content);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) {
                    oss << "<|start|>assistant to=commentary<|message|>" << body << "<|eom|>";
                }
                for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    oss << "<|start|>assistant to=" << esc_header_text(tc.name) << "<|message|>"
                        << render_atem_call(tc)
                        << ((j + 1 == m.tool_calls.size()) ? end_tok : "<|eom|>");
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                oss << "<|start|>assistant to=user<|message|>" << body << "<|eot|>";
            }
        }
    }
    if (add_generation_prompt) {
        oss << "<|start|>assistant";
    }
    return oss.str();
}

} // namespace glint

#include "glint/server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include <variant>
#include <vector>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace glint {

namespace {

// ============================================================================
// Minimal Zero-Dependency JSON Parser & Serializer
// ============================================================================

struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;

struct JsonVal {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj> v = nullptr;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_num()  const { return std::holds_alternative<double>(v); }
    bool is_str()  const { return std::holds_alternative<std::string>(v); }
    bool is_arr()  const { return std::holds_alternative<JsonArr>(v); }
    bool is_obj()  const { return std::holds_alternative<JsonObj>(v); }

    bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(v) : def; }
    double as_num(double def = 0.0) const { return is_num() ? std::get<double>(v) : def; }
    const std::string& as_str() const { static const std::string e; return is_str() ? std::get<std::string>(v) : e; }
    const JsonArr& as_arr() const { static const JsonArr e; return is_arr() ? std::get<JsonArr>(v) : e; }
    const JsonObj& as_obj() const { static const JsonObj e; return is_obj() ? std::get<JsonObj>(v) : e; }

    const JsonVal* get(const std::string& key) const {
        if (!is_obj()) return nullptr;
        const auto& o = std::get<JsonObj>(v);
        auto it = o.find(key);
        return (it == o.end()) ? nullptr : &it->second;
    }
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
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
    return out;
}

std::string json_dump(const JsonVal& j) {
    if (j.is_null()) return "null";
    if (j.is_bool()) return j.as_bool() ? "true" : "false";
    if (j.is_num()) {
        double d = j.as_num();
        if (std::floor(d) == d && std::fabs(d) < 1e15) {
            return std::to_string(static_cast<int64_t>(d));
        }
        std::ostringstream oss;
        oss << std::setprecision(10) << d;
        return oss.str();
    }
    if (j.is_str()) return "\"" + json_escape(j.as_str()) + "\"";
    if (j.is_arr()) {
        std::string out = "[";
        const auto& a = j.as_arr();
        for (size_t i = 0; i < a.size(); ++i) {
            if (i > 0) out += ",";
            out += json_dump(a[i]);
        }
        out += "]";
        return out;
    }
    std::string out = "{";
    const auto& o = j.as_obj();
    bool first = true;
    for (const auto& kv : o) {
        if (!first) out += ",";
        first = false;
        out += "\"" + json_escape(kv.first) + "\":" + json_dump(kv.second);
    }
    out += "}";
    return out;
}

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') out |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= uint32_t(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            std::string str;
            if (!parse_str(str)) return false;
            out.v = std::move(str);
            return true;
        }
        if (c == '{') {
            ++pos_;
            JsonObj obj;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string key;
                if (!parse_str(key)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                JsonVal val;
                if (!parse_val(val)) return false;
                obj[std::move(key)] = std::move(val);
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos_;
            JsonArr arr;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
            while (pos_ < s_.size()) {
                JsonVal val;
                if (!parse_val(val)) return false;
                arr.push_back(std::move(val));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
                return false;
            }
            return false;
        }
        if (s_.compare(pos_, 4, "true") == 0)  { pos_ += 4; out.v = true;    return true; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.v = false;   return true; }
        if (s_.compare(pos_, 4, "null") == 0)  { pos_ += 4; out.v = nullptr; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s_.c_str() + pos_;
            char* end = nullptr;
            double d = std::strtod(start, &end);
            if (end == start) return false;
            pos_ = static_cast<size_t>(end - s_.c_str());
            out.v = d;
            return true;
        }
        return false;
    }
};

// ============================================================================
// Muse Glimmer 1.5 Native Output Parser (Reasoning + Content + ATEM Tool Calls)
// ============================================================================

std::string unescape_xml_attr(const std::string& in) {
    std::string s = in;
    auto rep = [&](const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    rep("&quot;", "\"");
    rep("&#39;", "'");
    rep("&lt;", "<");
    rep("&gt;", ">");
    rep("&amp;", "&");
    return s;
}

// Map of tool_name -> (param_name -> JSONSchema "type", e.g. "string", "number", "boolean", "array", "object")
using ToolParamTypes = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

// Parse <atem:function_calls><atem:invoke name="..."><atem:parameter name="k">v</atem:parameter>...</atem:invoke></atem:function_calls>
// Also gracefully handles <parameter name="...">, single-quoted attributes, or raw JSON object bodies.
bool parse_atem_tool_call(const std::string& body,
                          const std::string& fallback_name,
                          const std::string& call_id,
                          ToolCall& out,
                          const ToolParamTypes* param_types = nullptr) {
    out.id = call_id;
    out.name = fallback_name;

    auto extract_name_attr = [](const std::string& s, size_t from, size_t& out_end) -> std::string {
        size_t npos = s.find("name=", from);
        if (npos == std::string::npos) return "";
        size_t qpos = npos + 5;
        while (qpos < s.size() && s[qpos] == ' ') ++qpos;
        if (qpos >= s.size() || (s[qpos] != '"' && s[qpos] != '\'')) return "";
        char quote = s[qpos++];
        size_t qend = s.find(quote, qpos);
        if (qend == std::string::npos) return "";
        out_end = qend + 1;
        return unescape_xml_attr(s.substr(qpos, qend - qpos));
    };

    size_t inv = body.find("<atem:invoke");
    if (inv == std::string::npos) inv = body.find("<invoke");
    if (inv != std::string::npos) {
        size_t nend = 0;
        std::string nm = extract_name_attr(body, inv, nend);
        if (!nm.empty()) out.name = nm;
    }

    std::ostringstream args;
    args << "{";
    size_t pos = 0;
    bool first = true;
    while (true) {
        size_t p_atem = body.find("<atem:parameter", pos);
        size_t p_bare = body.find("<parameter", pos);
        bool is_atem = (p_atem != std::string::npos && (p_bare == std::string::npos || p_atem <= p_bare));
        size_t pstart = is_atem ? p_atem : p_bare;
        if (pstart == std::string::npos) break;

        size_t kend = 0;
        std::string key = extract_name_attr(body, pstart, kend);
        if (key.empty()) break;

        size_t gt = body.find('>', kend);
        if (gt == std::string::npos) break;
        const std::string close_tag = is_atem ? "</atem:parameter>" : "</parameter>";
        size_t close = body.find(close_tag, gt + 1);
        if (close == std::string::npos) break;
        std::string val = body.substr(gt + 1, close - (gt + 1));

        if (!first) args << ",";
        first = false;
        args << "\"" << json_escape(key) << "\":";

        // Respect declared JSONSchema type: if the tool expects a "string" (e.g. grep.pattern,
        // write.content, edit.oldString), NEVER coerce "{...}" or "[...]" or digits into raw JSON!
        std::string declared_type;
        if (param_types) {
            auto tit = param_types->find(out.name);
            if (tit != param_types->end()) {
                auto pit = tit->second.find(key);
                if (pit != tit->second.end()) declared_type = pit->second;
            }
        }

        // Preserve valid JSON scalars/arrays/objects when not declared as string
        std::string trimmed = val;
        while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\n' || trimmed.front() == '\r' || trimmed.front() == '\t')) trimmed.erase(trimmed.begin());
        while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\n' || trimmed.back() == '\r' || trimmed.back() == '\t')) trimmed.pop_back();

        bool raw_json = false;
        if (declared_type != "string") {
            if (trimmed == "true" || trimmed == "false" || trimmed == "null") {
                raw_json = true;
            } else if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
                JsonVal test_v;
                JsonParser jp(trimmed);
                if (jp.parse(test_v)) raw_json = true;
            } else if (!trimmed.empty() && (trimmed.front() == '-' || (trimmed.front() >= '0' && trimmed.front() <= '9'))) {
                char* endp = nullptr;
                (void)std::strtod(trimmed.c_str(), &endp);
                if (endp == trimmed.c_str() + trimmed.size()) raw_json = true;
            }
        }

        if (raw_json) args << trimmed;
        else args << "\"" << json_escape(val) << "\"";

        pos = close + close_tag.size();
    }
    args << "}";
    out.arguments_json = args.str();

    // Fallback: if model emitted a raw JSON object directly instead of ATEM XML tags
    if (first) {
        size_t lb = body.find('{');
        size_t rb = body.rfind('}');
        if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
            std::string cand = body.substr(lb, rb - lb + 1);
            JsonVal jv;
            if (JsonParser(cand).parse(jv) && jv.is_obj()) {
                if (const JsonVal* fn = jv.get("name"); fn && fn->is_str() && !fn->as_str().empty()) {
                    out.name = fn->as_str();
                }
                if (const JsonVal* ar = jv.get("arguments"); ar && ar->is_obj()) {
                    out.arguments_json = json_dump(*ar);
                } else {
                    out.arguments_json = json_dump(jv);
                }
            }
        }
    }
    return !out.name.empty();
}

// Streaming state machine routing Muse Glimmer segments into reasoning_content, content, and tool_calls
struct GlimmerStreamParser {
    enum class State { Header, Body };
    State       state = State::Header;
    std::string header_buf;
    std::string recipient;
    std::string tool_buf;
    int         tool_index = 0;

    std::string full_reasoning;
    std::string full_content;
    std::vector<ToolCall> tool_calls;

    std::function<void(const std::string&)> on_reasoning;
    std::function<void(const std::string&)> on_content;
    std::function<void(int idx, const ToolCall&)> on_tool_call;
    const ToolParamTypes* param_types = nullptr;

    void flush_tool_segment() {
        if (recipient.empty() || recipient == "self" || recipient == "user" || recipient == "commentary") return;
        if (tool_buf.find("<atem:function_calls>") != std::string::npos ||
            tool_buf.find("<atem:invoke") != std::string::npos || !tool_buf.empty()) {
            ToolCall tc;
            std::string cid = "call_glint_" + std::to_string(tool_index);
            if (parse_atem_tool_call(tool_buf, recipient, cid, tc, param_types)) {
                int idx = tool_index++;
                tool_calls.push_back(tc);
                if (on_tool_call) on_tool_call(idx, tc);
            }
        }
        tool_buf.clear();
    }

    void feed(const std::string& piece) {
        if (piece == "<|eot|>" || piece == "<|end_of_text|>") {
            if (state == State::Body) flush_tool_segment();
            return;
        }
        if (piece == "<|eom|>") {
            if (state == State::Body) flush_tool_segment();
            state = State::Header;
            header_buf.clear();
            recipient.clear();
            return;
        }
        if (piece == "<|start|>") {
            state = State::Header;
            header_buf.clear();
            recipient.clear();
            return;
        }
        if (piece == "<|message|>") {
            // Parse "to=<recipient>" from header_buf
            size_t to_pos = header_buf.find("to=");
            if (to_pos != std::string::npos) {
                recipient = header_buf.substr(to_pos + 3);
                while (!recipient.empty() && (recipient.back() == ' ' || recipient.back() == '\n' || recipient.back() == '\r')) {
                    recipient.pop_back();
                }
            } else {
                recipient = "user";
            }
            state = State::Body;
            header_buf.clear();
            tool_buf.clear();
            return;
        }

        if (state == State::Header) {
            header_buf += piece;
            // Fallback if model emits plain text directly without a header
            if (header_buf.size() > 64 && header_buf.find("to=") == std::string::npos) {
                recipient = "user";
                state = State::Body;
                full_content += header_buf;
                if (on_content) on_content(header_buf);
                header_buf.clear();
            }
            return;
        }

        if (recipient == "self") {
            full_reasoning += piece;
            if (on_reasoning) on_reasoning(piece);
        } else if (recipient == "user" || recipient == "commentary" || recipient.empty()) {
            full_content += piece;
            if (on_content) on_content(piece);
        } else {
            tool_buf += piece;
        }
    }

    void finish() {
        if (state == State::Body) {
            flush_tool_segment();
        } else if (!header_buf.empty() && header_buf.find("to=") == std::string::npos) {
            full_content += header_buf;
            if (on_content) on_content(header_buf);
        }
    }
};

// ============================================================================
// POSIX Socket HTTP/1.1 Transport Helpers
// ============================================================================

bool is_client_disconnected(int fd) {
#if !defined(_WIN32)
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int r = ::poll(&pfd, 1, 0);
    if (r < 0) return true;
    if (r == 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char b = 0;
        ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true; // Peer sent FIN
    }
    return false;
#else
    (void)fd;
    return false;
#endif
}

bool send_all(int fd, const std::string& data) {
#if !defined(_WIN32)
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
#else
    (void)fd; (void)data;
    return false;
#endif
}

void send_response(int fd, int status, const char* status_text, const char* content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(fd, oss.str());
}

void send_json(int fd, int status, const std::string& body) {
    send_response(fd, status, (status == 200 ? "OK" : (status == 400 ? "Bad Request" : "Error")),
                  "application/json", body);
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
#if defined(_WIN32)
    (void)fd; (void)method; (void)path; (void)body;
    return false;
#else
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 262144 && hdr_end == std::string::npos) return false;
    }

    const std::string headers = raw.substr(0, hdr_end);
    body = raw.substr(hdr_end + 4);

    std::istringstream hss(headers);
    std::string req_line;
    if (!std::getline(hss, req_line)) return false;
    {
        std::istringstream rl(req_line);
        rl >> method >> path;
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);
    }

    size_t content_length = 0;
    bool is_chunked = false;
    bool expect_100 = false;
    std::string line;
    while (std::getline(hss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = line.substr(0, col);
        std::string v = line.substr(col + 1);
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        while (!v.empty() && v.front() == ' ') v.erase(v.begin());
        if (k == "content-length") {
            content_length = static_cast<size_t>(std::stoull(v));
        } else if (k == "transfer-encoding") {
            std::string vl = v;
            std::transform(vl.begin(), vl.end(), vl.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (vl.find("chunked") != std::string::npos) is_chunked = true;
        } else if (k == "expect") {
            std::string vl = v;
            std::transform(vl.begin(), vl.end(), vl.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (vl.find("100-continue") != std::string::npos) expect_100 = true;
        }
    }

    if (expect_100 && body.empty()) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    constexpr size_t kMaxBodyBytes = 32ull * 1024 * 1024;
    if (content_length > kMaxBodyBytes) return false;

    if (content_length > 0) {
        body.reserve(content_length);
        while (body.size() < content_length) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, static_cast<size_t>(n));
        }
        if (body.size() > content_length) body.resize(content_length);
    } else if (is_chunked) {
        std::string decoded;
        std::string rem = std::move(body);
        while (true) {
            size_t crlf = rem.find("\r\n");
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                rem.append(buf, static_cast<size_t>(n));
                crlf = rem.find("\r\n");
            }
            if (crlf == std::string::npos) break;
            size_t chunk_sz = std::stoull(rem.substr(0, crlf), nullptr, 16);
            rem.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            while (rem.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                rem.append(buf, static_cast<size_t>(n));
            }
            decoded.append(rem.data(), std::min(chunk_sz, rem.size()));
            if (rem.size() >= chunk_sz + 2) rem.erase(0, chunk_sz + 2);
            else rem.clear();
        }
        body = std::move(decoded);
    }
    return true;
#endif
}

std::string extract_content_str(const JsonVal* cval) {
    if (!cval || cval->is_null()) return "";
    if (cval->is_str()) return cval->as_str();
    if (cval->is_arr()) {
        std::string out;
        for (const auto& part : cval->as_arr()) {
            const JsonVal* t = part.get("type");
            if (t && t->is_str() && (t->as_str() == "text" || t->as_str() == "input_text" || t->as_str() == "output_text")) {
                const JsonVal* txt = part.get("text");
                if (txt && txt->is_str()) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->as_str();
                }
            }
        }
        return out;
    }
    return "";
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t comma = s.find(',', i);
        std::string tok = (comma == std::string::npos) ? s.substr(i) : s.substr(i, comma - i);
        while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
        while (!tok.empty() && tok.back() == ' ') tok.pop_back();
        if (!tok.empty()) out.push_back(std::move(tok));
        if (comma == std::string::npos) break;
        i = comma + 1;
    }
    if (out.empty()) out.push_back("muse-glimmer-1.5");
    return out;
}

int64_t unix_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

} // namespace

HttpServer::HttpServer(MetalEngine& engine, const ServerConfig& cfg)
    : engine_(engine), cfg_(cfg) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::stop() {
    stop_.store(true);
#if !defined(_WIN32)
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
#endif
}

bool HttpServer::run(std::string* err) {
#if defined(_WIN32)
    if (err) *err = "POSIX HTTP server targets macOS";
    return false;
#else
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err) *err = "socket() failed";
        return false;
    }
    int opt = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg_.port);
    inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err) *err = "bind() failed on port " + std::to_string(cfg_.port);
        stop();
        return false;
    }
    if (::listen(listen_fd_, 64) != 0) {
        if (err) *err = "listen() failed";
        stop();
        return false;
    }

    last_req_s_.store(unix_now_s());
    std::cout << "[glint] Listening on http://" << cfg_.host << ":" << cfg_.port
              << " (aliases=" << cfg_.model_alias
              << ", metal4_mpp=" << (engine_.device_info().metal4_mpp_active ? "on" : "fallback")
              << ", dflash2=" << (engine_.has_draft() ? "block16" : "off")
              << ", kv_mib=" << std::fixed << std::setprecision(1) << engine_.kv_cache_mib()
              << ", idle_unload_s=" << cfg_.idle_unload_sec
              << ")\n" << std::flush;

    std::thread idle_watchdog;
    if (cfg_.idle_unload_sec > 0u) {
        idle_watchdog = std::thread([this]() {
            while (!stop_.load()) {
                std::this_thread::sleep_for(std::chrono::seconds(5));
                if (stop_.load()) break;
                if (engine_.is_resident() && inflight_.load() == 0) {
                    const int64_t idle_s = unix_now_s() - last_req_s_.load();
                    if (idle_s >= static_cast<int64_t>(cfg_.idle_unload_sec)) {
                        if (engine_.release_idle_memory()) {
                            std::cout << "[glint] Idle for " << idle_s
                                      << "s: saved KV slot to NVMe and released GPU/weight pages (<15 MiB RSS)\n"
                                      << std::flush;
                        }
                    }
                }
            }
        });
    }

    while (!stop_.load()) {
        int cfd = ::accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) continue;
#if defined(SO_NOSIGPIPE)
        int one = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        std::thread(&HttpServer::handle_client, this, cfd).detach();
    }
    if (idle_watchdog.joinable()) idle_watchdog.join();
    return true;
#endif
}

void HttpServer::handle_client(int client_fd) {
#if !defined(_WIN32)
    std::string method, path, body;
    if (!read_http_request(client_fd, method, path, body)) {
        ::close(client_fd);
        return;
    }

    if (method == "OPTIONS") {
        send_response(client_fd, 204, "No Content", "text/plain", "");
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        const auto ps = engine_.query_power_status();
        const char* eco_str = (engine_.eco_mode() == EcoMode::Auto) ? "auto"
                            : (engine_.eco_mode() == EcoMode::On ? "on" : "off");
        std::ostringstream js;
        js << "{\"status\":\"ok\",\"engine\":\"glint\",\"version\":\"0.6.0\",\"device\":\""
           << json_escape(engine_.device_info().name)
           << "\",\"metal4_mpp\":" << (engine_.device_info().metal4_mpp_active ? "true" : "false")
           << ",\"resident\":" << (engine_.is_resident() ? "true" : "false")
           << ",\"eco_mode\":\"" << eco_str << "\""
           << ",\"duty_pct\":" << ps.effective_duty_pct
           << ",\"adapter_watts\":" << ps.adapter_watts
           << ",\"battery_pct\":" << ps.battery_pct
           << ",\"dflash2_block_size\":" << (engine_.has_draft() ? engine_.draft_config().block_size : 0)
           << ",\"max_ctx\":" << engine_.max_ctx() << "}";
        send_json(client_fd, 200, js.str());
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/eco") {
        JsonVal req;
        EcoMode mode = engine_.eco_mode();
        uint32_t duty = engine_.eco_duty_pct();
        if (!body.empty() && JsonParser(body).parse(req) && req.is_obj()) {
            if (const JsonVal* mv = req.get("mode"); mv && mv->is_str()) {
                const std::string& ms = mv->as_str();
                if (ms == "auto") mode = EcoMode::Auto;
                else if (ms == "on") mode = EcoMode::On;
                else if (ms == "off") mode = EcoMode::Off;
            }
            if (const JsonVal* dv = req.get("duty_pct"); dv && dv->is_num()) {
                duty = static_cast<uint32_t>(std::clamp(dv->as_num(25.0), 10.0, 100.0));
            }
        }
        engine_.set_eco_mode(mode, duty);
        const auto ps = engine_.query_power_status();
        const char* eco_str = (mode == EcoMode::Auto) ? "auto" : (mode == EcoMode::On ? "on" : "off");
        std::ostringstream js;
        js << "{\"ok\":true,\"eco_mode\":\"" << eco_str
           << "\",\"duty_pct\":" << ps.effective_duty_pct
           << ",\"adapter_watts\":" << ps.adapter_watts
           << ",\"battery_pct\":" << ps.battery_pct << "}";
        send_json(client_fd, 200, js.str());
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/unload") {
        const bool ok = (inflight_.load() == 0) && engine_.release_idle_memory();
        send_json(client_fd, ok ? 200 : 409,
                  ok ? "{\"status\":\"unloaded\",\"resident\":false}"
                     : "{\"status\":\"busy\",\"resident\":true}");
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        auto aliases = split_csv(cfg_.model_alias);
        std::ostringstream js;
        js << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < aliases.size(); ++i) {
            if (i > 0) js << ",";
            js << "{\"id\":\"" << json_escape(aliases[i])
               << "\",\"object\":\"model\",\"owned_by\":\"glint\",\"context_length\":"
               << engine_.max_ctx() << "}";
        }
        js << "]}";
        send_json(client_fd, 200, js.str());
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/stats") {
        const uint32_t ph = engine_.live_phase();
        const char* phase_str = (ph == 1u) ? "reading" : ((ph == 2u) ? "writing" : "idle");
        const PowerStatus ps = engine_.query_power_status();
        const char* eco_str = (engine_.eco_mode() == EcoMode::On) ? "on"
                            : (engine_.eco_mode() == EcoMode::Auto) ? "auto" : "off";
        std::ostringstream js;
        js << std::fixed << std::setprecision(2)
           << "{\"engine\":\"glint\",\"version\":\"0.6.0\",\"device\":\""
           << json_escape(engine_.device_info().name)
           << "\",\"metal4_mpp\":" << (engine_.device_info().metal4_mpp_active ? "true" : "false")
           << ",\"resident\":" << (engine_.is_resident() ? "true" : "false")
           << ",\"inflight\":" << inflight_.load()
           << ",\"live_generating\":" << (engine_.live_generating() ? "true" : "false")
           << ",\"live_phase\":\"" << phase_str << "\""
           << ",\"live_tps\":" << engine_.live_tps()
           << ",\"live_turn_tokens\":" << engine_.live_turn_tokens()
           << ",\"active_ctx_tokens\":" << engine_.active_ctx_tokens()
           << ",\"kv_mib\":" << engine_.kv_cache_mib()
           << ",\"max_ctx\":" << engine_.max_ctx()
           << ",\"avg_prefill_tps\":" << engine_.avg_prefill_tps()
           << ",\"avg_decode_tps\":" << engine_.avg_decode_tps()
           << ",\"total_prompt_tokens\":" << engine_.total_prompt_tokens()
           << ",\"total_cached_tokens\":" << engine_.total_cached_tokens()
           << ",\"total_generated_tokens\":" << engine_.total_generated_tokens()
           << ",\"spec_accept_rate\":" << engine_.spec_accept_rate()
           << ",\"ram_slots_used\":" << engine_.ram_slots_used()
           << ",\"ram_slot_hits\":" << engine_.ram_slot_hits()
           << ",\"nvme_slot_hits\":" << engine_.nvme_slot_hits()
           << ",\"eco_mode\":\"" << eco_str << "\""
           << ",\"eco_duty_pct\":" << ps.effective_duty_pct
           << ",\"adapter_watts\":" << ps.adapter_watts
           << ",\"battery_pct\":" << ps.battery_pct << "}";
        send_json(client_fd, 200, js.str());
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/metrics") {
        if (cfg_.prometheus_metrics) {
            std::ostringstream pm;
            pm << std::fixed << std::setprecision(2)
               << "# HELP llamacpp:prompt_tokens_total Total prompt tokens processed\n"
               << "llamacpp:prompt_tokens_total " << engine_.total_prompt_tokens() << "\n"
               << "# HELP llamacpp:tokens_predicted_total Total generated tokens\n"
               << "llamacpp:tokens_predicted_total " << engine_.total_generated_tokens() << "\n"
               << "# HELP llamacpp:prompt_tokens_seconds Average prompt throughput\n"
               << "llamacpp:prompt_tokens_seconds " << engine_.avg_prefill_tps() << "\n"
               << "# HELP llamacpp:predicted_tokens_seconds Average decode throughput\n"
               << "llamacpp:predicted_tokens_seconds " << engine_.avg_decode_tps() << "\n"
               << "# HELP glint_live_tps Instantaneous decode throughput\n"
               << "glint_live_tps " << engine_.live_tps() << "\n"
               << "# HELP glint_kv_cache_mib FP16 hybrid KV cache size in MiB\n"
               << "glint_kv_cache_mib " << engine_.kv_cache_mib() << "\n"
               << "# HELP glint_spec_accept_rate DFlash-2 block16 acceptance ratio\n"
               << "glint_spec_accept_rate " << engine_.spec_accept_rate() << "\n"
               << "# HELP glint_ram_slot_hits Hot in-RAM KV slot cache hits\n"
               << "glint_ram_slot_hits " << engine_.ram_slot_hits() << "\n"
               << "# HELP glint_nvme_slot_hits NVMe KV slot cache hits\n"
               << "glint_nvme_slot_hits " << engine_.nvme_slot_hits() << "\n";
            send_response(client_fd, 200, "OK", "text/plain; version=0.0.4", pm.str());
        } else {
            std::ostringstream js;
            js << std::fixed << std::setprecision(2)
               << "{\"engine\":\"glint\",\"version\":\"0.5.0\",\"device\":\""
               << json_escape(engine_.device_info().name)
               << "\",\"metal4_mpp\":" << (engine_.device_info().metal4_mpp_active ? "true" : "false")
               << ",\"resident\":" << (engine_.is_resident() ? "true" : "false")
               << ",\"kv_mib\":" << engine_.kv_cache_mib()
               << ",\"max_ctx\":" << engine_.max_ctx()
               << ",\"live_tps\":" << engine_.live_tps()
               << ",\"avg_prefill_tps\":" << engine_.avg_prefill_tps()
               << ",\"avg_decode_tps\":" << engine_.avg_decode_tps()
               << ",\"total_prompt_tokens\":" << engine_.total_prompt_tokens()
               << ",\"total_cached_tokens\":" << engine_.total_cached_tokens()
               << ",\"total_generated_tokens\":" << engine_.total_generated_tokens()
               << ",\"spec_accept_rate\":" << engine_.spec_accept_rate()
               << ",\"ram_slots_used\":" << engine_.ram_slots_used()
               << ",\"ram_slot_hits\":" << engine_.ram_slot_hits()
               << ",\"nvme_slot_hits\":" << engine_.nvme_slot_hits() << "}";
            send_json(client_fd, 200, js.str());
        }
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/tokenize") {
        JsonVal req;
        if (!JsonParser(body).parse(req) || !req.is_obj()) {
            send_json(client_fd, 400, "{\"error\":{\"message\":\"invalid JSON\"}}");
            ::close(client_fd);
            return;
        }
        std::string content = req.get("content") ? req.get("content")->as_str() : "";
        bool add_special = req.get("add_special") ? req.get("add_special")->as_bool(false) : false;
        auto toks = engine_.tokenizer().encode(content, add_special);
        std::ostringstream js;
        js << "{\"tokens\":[";
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i > 0) js << ",";
            js << toks[i];
        }
        js << "]}";
        send_json(client_fd, 200, js.str());
        ::close(client_fd);
        return;
    }

    if (method == "POST" && (path == "/v1/chat/completions" || path == "/completion" || path == "/v1/completions")) {
        JsonVal req;
        if (!JsonParser(body).parse(req) || !req.is_obj()) {
            send_json(client_fd, 400, "{\"error\":{\"message\":\"invalid JSON body\"}}");
            ::close(client_fd);
            return;
        }

        const bool is_chat = (path == "/v1/chat/completions");
        const auto aliases = split_csv(cfg_.model_alias);
        std::string req_model = (req.get("model") && req.get("model")->is_str())
            ? req.get("model")->as_str() : aliases[0];

        const bool stream = req.get("stream") ? req.get("stream")->as_bool(false) : false;
        GenerateParams gp;
        if (const JsonVal* mt = req.get("max_completion_tokens")) gp.max_tokens = static_cast<uint32_t>(std::max(1.0, mt->as_num(8192)));
        else if (const JsonVal* mt2 = req.get("max_tokens")) gp.max_tokens = static_cast<uint32_t>(std::max(1.0, mt2->as_num(8192)));
        else if (const JsonVal* np = req.get("n_predict")) gp.max_tokens = static_cast<uint32_t>(std::max(1.0, np->as_num(8192)));
        else gp.max_tokens = 8192;

        if (const JsonVal* t = req.get("temperature"); t && t->is_num()) gp.temperature = static_cast<float>(std::max(0.0, t->as_num(0.35)));
        else gp.temperature = 0.35f;
        if (const JsonVal* tp = req.get("top_p"); tp && tp->is_num()) gp.top_p = static_cast<float>(tp->as_num(0.95));
        if (const JsonVal* tk = req.get("top_k"); tk && tk->is_num()) gp.top_k = static_cast<uint32_t>(std::max(1.0, tk->as_num(64)));
        if (const JsonVal* mp = req.get("min_p"); mp && mp->is_num()) gp.min_p = static_cast<float>(std::clamp(mp->as_num(0.05), 0.0, 1.0));
        else gp.min_p = 0.05f;
        if (const JsonVal* rp = req.get("repeat_penalty"); rp && rp->is_num()) gp.repeat_penalty = static_cast<float>(std::clamp(rp->as_num(1.0), 1.0, 2.0));
        else if (const JsonVal* rp2 = req.get("repetition_penalty"); rp2 && rp2->is_num()) gp.repeat_penalty = static_cast<float>(std::clamp(rp2->as_num(1.0), 1.0, 2.0));
        else gp.repeat_penalty = 1.0f;
        if (const JsonVal* sd = req.get("seed"); sd && sd->is_num()) gp.seed = static_cast<uint64_t>(sd->as_num(42));
        else gp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

        std::vector<std::string> stop_strs;
        if (const JsonVal* st = req.get("stop")) {
            if (st->is_str() && !st->as_str().empty()) stop_strs.push_back(st->as_str());
            else if (st->is_arr()) {
                for (const auto& s : st->as_arr()) if (s.is_str() && !s.as_str().empty()) stop_strs.push_back(s.as_str());
            }
        }

        std::string prompt_text;
        ToolParamTypes tool_param_types;
        if (is_chat) {
            std::vector<ChatMessage> msgs;
            if (const JsonVal* ma = req.get("messages"); ma && ma->is_arr()) {
                for (const auto& mj : ma->as_arr()) {
                    if (!mj.is_obj()) continue;
                    ChatMessage cm;
                    cm.role = mj.get("role") ? mj.get("role")->as_str() : "user";
                    cm.content = extract_content_str(mj.get("content"));
                    if (const JsonVal* rc = mj.get("reasoning_content"); rc && rc->is_str()) cm.reasoning_content = rc->as_str();
                    else if (const JsonVal* r2 = mj.get("reasoning"); r2 && r2->is_str()) cm.reasoning_content = r2->as_str();
                    if (const JsonVal* nm = mj.get("name"); nm && nm->is_str()) cm.name = nm->as_str();
                    if (const JsonVal* tc = mj.get("tool_call_id"); tc && tc->is_str()) cm.tool_call_id = tc->as_str();
                    if (const JsonVal* tcs = mj.get("tool_calls"); tcs && tcs->is_arr()) {
                        for (const auto& item : tcs->as_arr()) {
                            ToolCall call;
                            if (const JsonVal* idv = item.get("id"); idv && idv->is_str()) call.id = idv->as_str();
                            if (const JsonVal* fn = item.get("function"); fn && fn->is_obj()) {
                                if (const JsonVal* fnm = fn->get("name"); fnm && fnm->is_str()) call.name = fnm->as_str();
                                if (const JsonVal* farg = fn->get("arguments")) {
                                    call.arguments_json = farg->is_str() ? farg->as_str() : json_dump(*farg);
                                }
                            }
                            if (!call.name.empty()) cm.tool_calls.push_back(std::move(call));
                        }
                    }
                    msgs.push_back(std::move(cm));
                }
            }

            std::vector<ToolDef> tools;
            if (const JsonVal* ta = req.get("tools"); ta && ta->is_arr()) {
                for (const auto& tj : ta->as_arr()) {
                    const JsonVal* fn = tj.get("function") ? tj.get("function") : &tj;
                    if (!fn || !fn->is_obj()) continue;
                    ToolDef td;
                    if (const JsonVal* nm = fn->get("name"); nm && nm->is_str()) td.name = nm->as_str();
                    if (const JsonVal* ds = fn->get("description"); ds && ds->is_str()) td.description = ds->as_str();
                    if (const JsonVal* pr = fn->get("parameters"); pr && pr->is_obj()) {
                        td.parameters_json = json_dump(*pr);
                        if (const JsonVal* props = pr->get("properties"); props && props->is_obj() && !td.name.empty()) {
                            auto& pmap = tool_param_types[td.name];
                            for (const auto& kv : props->as_obj()) {
                                if (kv.second.is_obj()) {
                                    if (const JsonVal* pt = kv.second.get("type"); pt && pt->is_str()) {
                                        pmap[kv.first] = pt->as_str();
                                    }
                                }
                            }
                        }
                    }
                    if (!td.name.empty()) tools.push_back(std::move(td));
                }
            }

            std::string effort = "medium";
            if (const JsonVal* re = req.get("reasoning_effort"); re && re->is_str()) effort = re->as_str();
            if (const JsonVal* ctk = req.get("chat_template_kwargs"); ctk && ctk->is_obj()) {
                if (const JsonVal* re = ctk->get("reasoning_effort"); re && re->is_str()) effort = re->as_str();
                if (const JsonVal* et = ctk->get("enable_thinking"); et && et->is_bool() && !et->as_bool()) effort = "low";
            }

            prompt_text = engine_.tokenizer().format_chat(msgs, true, effort, tools);
        } else {
            prompt_text = (req.get("prompt") && req.get("prompt")->is_str()) ? req.get("prompt")->as_str() : "";
        }

        auto prompt_toks = engine_.tokenizer().encode(prompt_text, true);
        if (prompt_toks.empty()) {
            send_json(client_fd, 400, "{\"error\":{\"message\":\"empty prompt\"}}");
            ::close(client_fd);
            return;
        }

        struct InflightGuard {
            std::atomic<int>& cnt;
            std::atomic<int64_t>& ts;
            InflightGuard(std::atomic<int>& c, std::atomic<int64_t>& t) : cnt(c), ts(t) {
                cnt.fetch_add(1);
                ts.store(unix_now_s());
            }
            ~InflightGuard() {
                ts.store(unix_now_s());
                cnt.fetch_sub(1);
            }
        } inflight_guard(inflight_, last_req_s_);

        const int64_t created = unix_now_s();
        const std::string comp_id = "chatcmpl-glint-" + std::to_string(created);

        if (stream && is_chat) {
            std::ostringstream hdr;
            hdr << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/event-stream\r\n"
                << "Cache-Control: no-cache\r\n"
                << "Access-Control-Allow-Origin: *\r\n"
                << "Connection: close\r\n\r\n";
            if (!send_all(client_fd, hdr.str())) { ::close(client_fd); return; }

            auto emit_sse = [&](const std::string& delta_json, const char* finish_reason = nullptr) -> bool {
                std::ostringstream ch;
                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created << ",\"model\":\"" << json_escape(req_model)
                   << "\",\"choices\":[{\"index\":0,\"delta\":" << delta_json << ",\"finish_reason\":";
                if (finish_reason) ch << "\"" << finish_reason << "\"";
                else ch << "null";
                ch << "}]}\n\n";
                return send_all(client_fd, ch.str());
            };

            // Initial role chunk
            bool alive = emit_sse("{\"role\":\"assistant\"}");
            auto last_wire_tp = std::chrono::steady_clock::now();

            auto emit_sse_tracked = [&](const std::string& dj) -> bool {
                last_wire_tp = std::chrono::steady_clock::now();
                return emit_sse(dj);
            };

            gp.should_cancel = [&]() -> bool {
                if (!alive || is_client_disconnected(client_fd)) {
                    alive = false;
                    return true;
                }
                auto now_tp = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now_tp - last_wire_tp).count() >= 4.0) {
                    last_wire_tp = now_tp;
                    if (!send_all(client_fd, ": keepalive\n\n")) {
                        alive = false;
                        return true;
                    }
                }
                return false;
            };

            GlimmerStreamParser parser;
            parser.param_types = &tool_param_types;
            parser.on_reasoning = [&](const std::string& r) {
                if (alive && !r.empty()) alive = emit_sse_tracked("{\"reasoning_content\":\"" + json_escape(r) + "\"}");
            };
            parser.on_content = [&](const std::string& c) {
                if (alive && !c.empty()) alive = emit_sse_tracked("{\"content\":\"" + json_escape(c) + "\"}");
            };
            parser.on_tool_call = [&](int idx, const ToolCall& tc) {
                if (!alive) return;
                std::ostringstream dj;
                dj << "{\"tool_calls\":[{\"index\":" << idx << ",\"id\":\"" << json_escape(tc.id)
                   << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tc.name)
                   << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}}]}";
                alive = emit_sse_tracked(dj.str());
            };

            GenerateStats stats;
            std::string err;
            engine_.generate(prompt_toks, gp, [&](int32_t /*tok*/, const std::string& piece) {
                parser.feed(piece);
                if (!stop_strs.empty()) {
                    for (const auto& s : stop_strs) {
                        if (parser.full_content.size() >= s.size() &&
                            parser.full_content.compare(parser.full_content.size() - s.size(), s.size(), s) == 0) {
                            return false;
                        }
                    }
                }
                return alive;
            }, stats, &err);

            parser.finish();
            if (alive) {
                const char* fr = !parser.tool_calls.empty() ? "tool_calls"
                    : (stats.generated_tokens >= gp.max_tokens ? "length" : "stop");
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created << ",\"model\":\"" << json_escape(req_model)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fr << "\"}]"
                    << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                    << ",\"completion_tokens\":" << stats.generated_tokens
                    << ",\"total_tokens\":" << (stats.prompt_tokens + stats.generated_tokens)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}}"
                    << ",\"timings\":{\"cache_n\":" << stats.cached_tokens
                    << ",\"prompt_n\":" << (stats.prompt_tokens - stats.cached_tokens)
                    << ",\"prompt_ms\":" << std::fixed << std::setprecision(2) << stats.prefill_ms
                    << ",\"prompt_per_second\":" << stats.prefill_tps()
                    << ",\"predicted_n\":" << stats.generated_tokens
                    << ",\"predicted_ms\":" << stats.decode_ms
                    << ",\"predicted_per_second\":" << stats.decode_tps()
                    << ",\"draft_n\":" << stats.spec_drafted
                    << ",\"draft_n_accepted\":" << stats.spec_accepted << "}}\n\n"
                    << "data: [DONE]\n\n";
                send_all(client_fd, fin.str());
            }
            ::close(client_fd);
            return;
        }

        // Non-streaming chat or raw completion
        gp.should_cancel = [&]() -> bool {
            return is_client_disconnected(client_fd);
        };
        GenerateStats stats;
        std::string err;
        GlimmerStreamParser parser;
        parser.param_types = &tool_param_types;
        std::string raw_out;

        bool ok = engine_.generate(prompt_toks, gp, [&](int32_t /*tok*/, const std::string& piece) {
            if (is_chat) parser.feed(piece);
            else raw_out += piece;
            if (!stop_strs.empty()) {
                const std::string& hay = is_chat ? parser.full_content : raw_out;
                for (const auto& s : stop_strs) {
                    if (hay.size() >= s.size() && hay.compare(hay.size() - s.size(), s.size(), s) == 0) {
                        return false;
                    }
                }
            }
            return true;
        }, stats, &err);

        if (!ok) {
            send_json(client_fd, 500, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
            ::close(client_fd);
            return;
        }

        if (is_chat) {
            parser.finish();
            const char* fr = !parser.tool_calls.empty() ? "tool_calls"
                : (stats.generated_tokens >= gp.max_tokens ? "length" : "stop");

            std::ostringstream js;
            js << std::fixed << std::setprecision(2)
               << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":" << created
               << ",\"model\":\"" << json_escape(req_model)
               << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
               << json_escape(parser.full_content) << "\"";
            if (!parser.full_reasoning.empty()) {
                js << ",\"reasoning_content\":\"" << json_escape(parser.full_reasoning) << "\"";
            }
            if (!parser.tool_calls.empty()) {
                js << ",\"tool_calls\":[";
                for (size_t i = 0; i < parser.tool_calls.size(); ++i) {
                    if (i > 0) js << ",";
                    const auto& tc = parser.tool_calls[i];
                    js << "{\"id\":\"" << json_escape(tc.id) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                       << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}}";
                }
                js << "]";
            }
            js << "},\"finish_reason\":\"" << fr << "\"}]"
               << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.generated_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.generated_tokens)
               << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}}"
               << ",\"timings\":{\"cache_n\":" << stats.cached_tokens
               << ",\"prompt_n\":" << (stats.prompt_tokens - stats.cached_tokens)
               << ",\"prompt_ms\":" << stats.prefill_ms
               << ",\"prompt_per_second\":" << stats.prefill_tps()
               << ",\"predicted_n\":" << stats.generated_tokens
               << ",\"predicted_ms\":" << stats.decode_ms
               << ",\"predicted_per_second\":" << stats.decode_tps()
               << ",\"draft_n\":" << stats.spec_drafted
               << ",\"draft_n_accepted\":" << stats.spec_accepted << "}}";
            send_json(client_fd, 200, js.str());
        } else {
            std::ostringstream js;
            js << std::fixed << std::setprecision(2)
               << "{\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":" << created
               << ",\"model\":\"" << json_escape(req_model)
               << "\",\"content\":\"" << json_escape(raw_out)
               << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(raw_out)
               << "\",\"finish_reason\":\"" << (stats.generated_tokens >= gp.max_tokens ? "length" : "stop") << "\"}]"
               << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.generated_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.generated_tokens) << "}"
               << ",\"timings\":{\"cache_n\":" << stats.cached_tokens
               << ",\"prompt_n\":" << (stats.prompt_tokens - stats.cached_tokens)
               << ",\"prompt_ms\":" << stats.prefill_ms
               << ",\"prompt_per_second\":" << stats.prefill_tps()
               << ",\"predicted_n\":" << stats.generated_tokens
               << ",\"predicted_ms\":" << stats.decode_ms
               << ",\"predicted_per_second\":" << stats.decode_tps()
               << ",\"draft_n\":" << stats.spec_drafted
               << ",\"draft_n_accepted\":" << stats.spec_accepted << "}}";
            send_json(client_fd, 200, js.str());
        }
        ::close(client_fd);
        return;
    }

    send_json(client_fd, 404, "{\"error\":{\"message\":\"not found\"}}");
    ::close(client_fd);
#else
    (void)client_fd;
#endif
}

} // namespace glint

#pragma once

#include "glint/metal_engine.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace glint {

struct ServerConfig {
    std::string host = "0.0.0.0";
    uint16_t    port = 8089;
    std::string model_alias = "muse-glimmer-1.5";
    bool        prometheus_metrics = false;
    uint32_t    idle_unload_sec = 0; // 0 = keep resident; >0 = release GPU/mmap pages after N idle seconds
};

// Zero-dependency OpenAI-compatible HTTP/1.1 + SSE streaming server.
// Endpoints:
//   GET  /health
//   GET  /metrics
//   GET  /v1/models
//   POST /tokenize
//   POST /completion & /v1/completions
//   POST /v1/chat/completions (streaming SSE & non-streaming, tools, reasoning)
class HttpServer {
public:
    HttpServer(MetalEngine& engine, const ServerConfig& cfg);
    ~HttpServer();

    bool run(std::string* err = nullptr);
    void stop();

private:
    void handle_client(int client_fd);

    MetalEngine&         engine_;
    ServerConfig         cfg_;
    std::atomic<bool>    stop_{false};
    std::atomic<int64_t> last_req_s_{0};
    std::atomic<int>     inflight_{0};
    int                  listen_fd_ = -1;
};

} // namespace glint

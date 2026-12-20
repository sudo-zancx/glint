#include "glint/server.hpp"

#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace glint {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

void send_all(int fd, const std::string& data) {
#if !defined(_WIN32)
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
#else
    (void)fd; (void)data;
#endif
}

void send_json(int fd, int status, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << (status == 200 ? " OK" : " Error") << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(fd, oss.str());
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
    if (::listen(listen_fd_, 32) != 0) {
        if (err) *err = "listen() failed";
        stop();
        return false;
    }

    std::cout << "[glint] Listening on http://" << cfg_.host << ":" << cfg_.port
              << " (model=" << cfg_.model_alias
              << ", metal4_mpp=" << (engine_.device_info().metal4_mpp_active ? "on" : "fallback")
              << ", dflash2=" << (engine_.has_draft() ? "block16" : "off") << ")\n" << std::flush;

    while (!stop_.load()) {
        int cfd = ::accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) continue;
        std::thread(&HttpServer::handle_client, this, cfd).detach();
    }
    return true;
#endif
}

void HttpServer::handle_client(int client_fd) {
#if !defined(_WIN32)
    std::string req;
    char buf[4096];
    ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
    if (n > 0) req.assign(buf, static_cast<size_t>(n));

    std::string method, path;
    {
        std::istringstream iss(req);
        iss >> method >> path;
    }

    if (method == "GET" && path == "/health") {
        std::ostringstream js;
        js << "{\"status\":\"ok\",\"engine\":\"glint\",\"device\":\""
           << json_escape(engine_.device_info().name)
           << "\",\"metal4_mpp\":" << (engine_.device_info().metal4_mpp_active ? "true" : "false")
           << ",\"dflash2_block_size\":" << (engine_.has_draft() ? engine_.draft_config().block_size : 0)
           << "}";
        send_json(client_fd, 200, js.str());
    } else if (method == "GET" && path == "/v1/models") {
        std::ostringstream js;
        js << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg_.model_alias)
           << "\",\"object\":\"model\",\"owned_by\":\"glint\",\"context_length\":131072}]}";
        send_json(client_fd, 200, js.str());
    } else if (method == "GET" && path == "/metrics") {
        std::ostringstream js;
        js << "{\"engine\":\"glint\",\"device\":\"" << json_escape(engine_.device_info().name)
           << "\",\"metal4_mpp\":" << (engine_.device_info().metal4_mpp_active ? "true" : "false") << "}";
        send_json(client_fd, 200, js.str());
    } else {
        send_json(client_fd, 404, "{\"error\":{\"message\":\"not found\"}}");
    }
    ::close(client_fd);
#else
    (void)client_fd;
#endif
}

} // namespace glint

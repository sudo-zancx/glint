#include "glint/metal_engine.hpp"
#include "glint/server.hpp"

#include <iomanip>
#include <iostream>
#include <string>

namespace {

void print_usage() {
    std::cout
        << "glint :: Native Apple Silicon Metal 4 engine for Muse Glimmer 1.5 + DFlash-2\n\n"
        << "Usage:\n"
        << "  glint bench   [--kernels <dir>] [--no-mpp]\n"
        << "  glint inspect <model.gguf> [draft.gguf] [lora.gguf]\n"
        << "  glint run     --model <model.gguf> [--draft <dflash2.gguf>] [--lora <lora.gguf>]\n"
        << "                [--kernels <dir>] [--prompt <text>] [--max-tokens 64] [--temp 0.0]\n"
        << "                [--no-spec] [--parity] [--ctx 65536] [--raw]\n"
        << "  glint serve   --model <model.gguf> [--draft <dflash2.gguf>] [--lora <lora.gguf>]\n"
        << "                [--kernels <dir>] [--port 8089] [--ctx 65536] [--slot-dir <dir>] [--ram-slots 3]\n";
}

int cmd_bench(const std::string& kernel_dir, bool use_mpp) {
    glint::MetalEngine eng;
    std::string err;
    if (!eng.init_metal(kernel_dir, use_mpp, &err)) {
        std::cerr << "[glint] Metal init failed: " << err << "\n";
        return 1;
    }

    const auto& dev = eng.device_info();
    std::cout << "[glint] Device: " << dev.name
              << " | Unified=" << (dev.unified_memory ? "YES" : "NO")
              << " | Metal4-MPP=" << (dev.metal4_mpp_active ? "ACTIVE" : "FALLBACK")
              << " | Shaders=" << std::fixed << std::setprecision(1) << dev.shader_compile_ms << " ms\n";

    glint::KernelBenchReport rpt;
    if (!eng.run_kernel_self_test(rpt, &err)) {
        std::cerr << "[glint] Kernel self-test failed: " << err << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "\n=== Numerical Parity (GPU vs CPU Reference) ===\n"
              << "  Q4_K Metal 4 MPP GEMM (B=16) max_abs_err : " << std::setprecision(6) << rpt.max_abs_err_q4k << "\n"
              << "  Q4_K GEMV + Fused Rank-1 LoRA max_abs_err: " << rpt.max_abs_err_lora << "\n"
              << "  DFlash-2 Dynamic Conv1D max_abs_err      : " << rpt.max_abs_err_conv << "\n"
              << std::setprecision(2)
              << "\n=== Real M5 Max Kernel Throughput (Muse Glimmer 6656 -> 19968 Q4_K) ===\n"
              << "  Q4_K GEMV (B=1) bandwidth                : " << rpt.q4k_gemv_gbps << " GB/s\n"
              << "  Q4_K MPP GEMM (B=16 verify)              : " << rpt.q4k_gemm_b16_ms << " ms (" << rpt.q4k_gemm_b16_tflops << " TFLOPS)\n"
              << "  Q4_K MPP GEMM (B=64 prefill)             : " << rpt.q4k_gemm_b64_ms << " ms (" << rpt.q4k_gemm_b64_tflops << " TFLOPS)\n"
              << "  DFlash-2 Fused Conv1D (B=16, H=6656)     : " << rpt.dflash_conv_us << " us\n"
              << "\n=== Projected Full 52-Layer Muse Glimmer 1.5 (14.61 GiB Q4_K) ===\n"
              << "  52L parallel B=16 verify pass            : " << rpt.est_layer_verify_ms << " ms\n"
              << "  Projected code decode (@12 tok/round)    : " << rpt.est_code_decode_tps << " tok/s\n"
              << "  Projected prefill (T=64 tiles)           : " << rpt.est_prefill_tps << " tok/s\n";
    return 0;
}

int cmd_inspect(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        glint::GgufFile f;
        std::string err;
        if (!f.open(argv[i], &err)) {
            std::cerr << "[glint] Failed to open " << argv[i] << ": " << err << "\n";
            return 1;
        }
        std::string arch = f.get_string("general.architecture", "unknown");
        std::cout << "\n=== " << argv[i] << " (" << std::fixed << std::setprecision(2)
                  << (double(f.file_size()) / (1024.0 * 1024.0 * 1024.0)) << " GiB) ===\n"
                  << "  architecture : " << arch << "\n"
                  << "  tensors      : " << f.tensors().size() << "\n";

        if (arch == "muse-glimmer") {
            auto c = glint::GlimmerConfig::from_gguf(f);
            auto kv40 = glint::KvCacheLayout::build(c, 40960);
            std::cout << "  layers       : " << c.n_layers << " (" << (c.n_layers - c.n_global_layers())
                      << " SWA-" << c.sliding_window << " + " << c.n_global_layers() << " Global)\n"
                      << "  dims         : d_model=" << c.n_embd << ", d_ff=" << c.n_ff
                      << ", Q=" << c.n_head << ", KV=" << c.n_head_kv << " (16:1 GQA)\n"
                      << "  FP16 KV @40k : " << (double(kv40.total_bytes) / (1024.0 * 1024.0))
                      << " MiB (SWA=" << (double(kv40.swa_bytes) / (1024.0 * 1024.0))
                      << " MiB, Global=" << (double(kv40.global_bytes) / (1024.0 * 1024.0)) << " MiB)\n";
        } else if (arch == "dflash") {
            auto d = glint::DFlash2Config::from_gguf(f);
            std::cout << "  draft layers : " << d.n_layers << " | block_size=" << d.block_size
                      << " | conv_k=" << d.conv_kernel_size << " | conv_g=" << d.conv_group_size
                      << " | selector_rank=" << d.selector_rank << " | top_k=" << d.selector_top_k << "\n";
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }
    std::string cmd = argv[1];
    std::string kernel_dir = "src/metal/kernels";
    bool use_mpp = true;

    if (cmd == "bench") {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--kernels" && i + 1 < argc) kernel_dir = argv[++i];
            else if (a == "--no-mpp") use_mpp = false;
        }
        return cmd_bench(kernel_dir, use_mpp);
    }

    if (cmd == "inspect") {
        return cmd_inspect(argc, argv);
    }

    if (cmd == "run") {
        glint::EngineOptions opts;
        opts.kernel_dir = kernel_dir;
        glint::GenerateParams gp;
        gp.max_tokens = 64;
        gp.temperature = 0.0f;
        std::string prompt = "The capital of France is";
        bool raw_prompt = false;
        bool check_parity = false;
        uint32_t repeat_prompt = 1;

        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) opts.model_path = argv[++i];
            else if (a == "--draft" && i + 1 < argc) opts.draft_path = argv[++i];
            else if (a == "--lora" && i + 1 < argc) opts.lora_path = argv[++i];
            else if (a == "--kernels" && i + 1 < argc) opts.kernel_dir = argv[++i];
            else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
            else if (a == "--max-tokens" && i + 1 < argc) gp.max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--temp" && i + 1 < argc) gp.temperature = std::stof(argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) opts.max_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--repeat" && i + 1 < argc) repeat_prompt = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--no-spec") gp.use_speculative = false;
            else if (a == "--no-mpp") opts.use_mpp = false;
            else if (a == "--ignore-eos") gp.ignore_eos = true;
            else if (a == "--raw") raw_prompt = true;
            else if (a == "--parity") check_parity = true;
            else if (a == "--eco") {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    std::string m = argv[++i];
                    if (m == "auto") opts.eco_mode = glint::EcoMode::Auto;
                    else if (m == "off") opts.eco_mode = glint::EcoMode::Off;
                    else opts.eco_mode = glint::EcoMode::On;
                } else {
                    opts.eco_mode = glint::EcoMode::On;
                }
            }
            else if (a == "--duty-pct" && i + 1 < argc) opts.eco_duty_pct = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
        if (opts.model_path.empty()) {
            std::cerr << "[glint] --model <path.gguf> is required\n";
            return 1;
        }

        glint::MetalEngine eng;
        std::string err;
        if (!eng.load(opts, &err)) {
            std::cerr << "[glint] Load failed: " << err << "\n";
            return 1;
        }
        const auto& dev = eng.device_info();
        const auto ps = eng.query_power_status();
        std::cout << "[glint] Loaded on " << dev.name
                  << " | Metal4-MPP=" << (dev.metal4_mpp_active ? "ACTIVE" : "FALLBACK")
                  << " | LoRA=" << (eng.has_lora() ? "ON" : "OFF")
                  << " | DFlash2=" << (eng.has_draft() ? "block16" : "OFF")
                  << " | EcoDuty=" << ps.effective_duty_pct << "% (" << ps.adapter_watts << "W AC, "
                  << ps.battery_pct << "% batt)\n";

        std::string full_prompt;
        if (raw_prompt) {
            for (uint32_t r = 0; r < repeat_prompt; ++r) full_prompt += prompt;
        } else {
            std::string body;
            for (uint32_t r = 0; r < repeat_prompt; ++r) body += prompt;
            glint::ChatMessage um;
            um.role = "user";
            um.content = body;
            full_prompt = eng.tokenizer().format_chat({um}, true, "low");
        }
        auto toks = eng.tokenizer().encode(full_prompt, true);
        std::cout << "[glint] Prompt tokens (" << toks.size() << "):";
        for (size_t i = 0; i < std::min<size_t>(toks.size(), 12); ++i) std::cout << " " << toks[i];
        if (toks.size() > 12) std::cout << " ...";
        std::cout << "\n";

        if (check_parity) {
            std::vector<glint::TokenLogprob> top;
            if (!eng.eval_prompt_top_logprobs(toks, 5, top, &err)) {
                std::cerr << "[glint] Parity eval failed: " << err << "\n";
                return 1;
            }
            std::cout << "[glint] Top-5 next-token logprobs:\n";
            for (const auto& t : top) {
                std::cout << "  id=" << std::setw(6) << t.id
                          << " logprob=" << std::fixed << std::setprecision(4) << t.logprob
                          << " text='" << eng.tokenizer().decode_token(t.id) << "'\n";
            }
            eng.reset_kv_cache();
        }

        glint::GenerateStats st;
        std::cout << "[glint] Output: " << std::flush;
        bool ok = eng.generate(toks, gp, [&](int32_t /*id*/, const std::string& piece) {
            std::cout << piece << std::flush;
            return true;
        }, st, &err);
        std::cout << "\n";
        if (!ok) {
            std::cerr << "[glint] Generate failed: " << err << "\n";
            return 1;
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "[glint] Stats: prompt=" << st.prompt_tokens
                  << " (cached=" << st.cached_tokens << ") in " << st.prefill_ms << " ms ("
                  << st.prefill_tps() << " tok/s) | gen=" << st.generated_tokens
                  << " in " << st.decode_ms << " ms (" << st.decode_tps() << " tok/s)";
        if (st.spec_rounds > 0) {
            std::cout << " | DFlash2 rounds=" << st.spec_rounds
                      << " accept=" << st.spec_accepted << "/" << st.spec_drafted
                      << " (" << (st.spec_accept_rate() * 100.0) << "%, mean_len="
                      << (double(st.spec_accepted + st.spec_rounds) / double(st.spec_rounds)) << ")";
        }
        std::cout << "\n";
        return 0;
    }

    if (cmd == "serve") {
        glint::EngineOptions opts;
        opts.kernel_dir = kernel_dir;
        glint::ServerConfig scfg;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) opts.model_path = argv[++i];
            else if (a == "--draft" && i + 1 < argc) opts.draft_path = argv[++i];
            else if (a == "--lora" && i + 1 < argc) opts.lora_path = argv[++i];
            else if (a == "--kernels" && i + 1 < argc) opts.kernel_dir = argv[++i];
            else if (a == "--slot-dir" && i + 1 < argc) opts.slot_cache_dir = argv[++i];
            else if (a == "--ram-slots" && i + 1 < argc) opts.max_ram_slots = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--host" && i + 1 < argc) scfg.host = argv[++i];
            else if (a == "--port" && i + 1 < argc) scfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
            else if (a == "--ctx" && i + 1 < argc) opts.max_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--alias" && i + 1 < argc) scfg.model_alias = argv[++i];
            else if (a == "--idle-unload" && i + 1 < argc) scfg.idle_unload_sec = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--eco") {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    std::string m = argv[++i];
                    if (m == "auto") opts.eco_mode = glint::EcoMode::Auto;
                    else if (m == "off") opts.eco_mode = glint::EcoMode::Off;
                    else opts.eco_mode = glint::EcoMode::On;
                } else {
                    opts.eco_mode = glint::EcoMode::Auto;
                }
            }
            else if (a == "--duty-pct" && i + 1 < argc) opts.eco_duty_pct = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--prometheus-metrics") scfg.prometheus_metrics = true;
            else if (a == "--no-mpp") opts.use_mpp = false;
        }
        if (opts.model_path.empty()) {
            std::cerr << "[glint] --model <path.gguf> is required\n";
            return 1;
        }
        glint::MetalEngine eng;
        std::string err;
        if (!eng.load(opts, &err)) {
            std::cerr << "[glint] Load failed: " << err << "\n";
            return 1;
        }
        glint::HttpServer srv(eng, scfg);
        if (!srv.run(&err)) {
            std::cerr << "[glint] Server failed: " << err << "\n";
            return 1;
        }
        return 0;
    }

    print_usage();
    return 1;
}

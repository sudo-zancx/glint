#include "glint/dflash2.hpp"
#include "glint/gguf.hpp"
#include "glint/kv_cache.hpp"
#include "glint/metal_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, name) do { \
    if (cond) { \
        std::cout << "  [PASS] " << (name) << "\n"; \
        ++g_passed; \
    } else { \
        std::cerr << "  [FAIL] " << (name) << "\n"; \
        ++g_failed; \
    } \
} while (0)

int main(int argc, char** argv) {
    std::string kernel_dir = (argc > 1) ? argv[1] : "src/metal/kernels";
    std::cout << "=== glint Test Suite ===\n";

    // 1. Hybrid SWA-2048 + Global KV Cache Layout Math (16:1 GQA Muse Glimmer 1.5)
    {
        glint::GlimmerConfig cfg;
        cfg.is_swa_layer.resize(52);
        for (uint32_t i = 0; i < 52; ++i) cfg.is_swa_layer[i] = ((i % 4) != 3);
        auto kv = glint::KvCacheLayout::build(cfg, 40960);

        const double swa_mib = double(kv.swa_bytes) / (1024.0 * 1024.0);
        const double glb_mib = double(kv.global_bytes) / (1024.0 * 1024.0);
        CHECK(cfg.n_global_layers() == 13, "Muse Glimmer has 13 global + 39 SWA layers");
        CHECK(std::fabs(swa_mib - 78.0) < 0.01, "39 SWA-2048 FP16 layers = exactly 78.0 MiB");
        CHECK(std::fabs(glb_mib - 520.0) < 0.01, "13 Global @ 40960 FP16 layers = exactly 520.0 MiB");
        CHECK(kv.total_bytes < 610ull * 1024 * 1024, "Total FP16 KV cache @ 40k ctx < 610 MiB");
    }

    // 2. NVMe Binary KV Slot Save/Load Round-Trip
    {
        glint::GlimmerConfig cfg;
        cfg.n_layers = 4;
        cfg.is_swa_layer = {true, true, true, false};
        auto kv = glint::KvCacheLayout::build(cfg, 4096);
        std::vector<uint8_t> src(kv.total_bytes, 0), dst(kv.total_bytes, 0);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 37) & 0xFF);

        std::string tmp_path = "/tmp/glint_test_slot.glkv";
        std::string err;
        bool ok_s = glint::save_kv_slot_nvme(tmp_path, kv, 3000, src.data(), &err);
        uint32_t seq_out = 0;
        bool ok_l = ok_s && glint::load_kv_slot_nvme(tmp_path, kv, seq_out, dst.data(), &err);
        std::remove(tmp_path.c_str());

        bool match = ok_l && (seq_out == 3000);
        if (match) {
            for (const auto& sl : kv.layers) {
                size_t active_b = size_t(std::min(3000u, sl.capacity_toks)) * sl.bytes_per_tok;
                for (size_t i = 0; i < active_b; ++i) {
                    if (src[sl.k_offset + i] != dst[sl.k_offset + i] ||
                        src[sl.v_offset + i] != dst[sl.v_offset + i]) {
                        match = false;
                        break;
                    }
                }
            }
        }
        CHECK(match, "NVMe KV slot compact save/load bit-exact round-trip");

        // 2b. Hot in-RAM KV slot pack/unpack + RAM-to-NVMe demotion bit-exact round-trip
        std::vector<uint8_t> ram_buf;
        std::vector<uint8_t> dst_ram(kv.total_bytes, 0), dst_demote(kv.total_bytes, 0);
        uint32_t seq_ram = 0, seq_demote = 0;
        bool ok_pack = glint::pack_kv_slot_ram(kv, 3000, src.data(), ram_buf);
        bool ok_unpack = ok_pack && glint::unpack_kv_slot_ram(ram_buf, kv, seq_ram, dst_ram.data(), &err);
        bool ok_demote = ok_unpack && glint::write_ram_slot_to_nvme(tmp_path, ram_buf, &err) &&
                         glint::load_kv_slot_nvme(tmp_path, kv, seq_demote, dst_demote.data(), &err);
        std::remove(tmp_path.c_str());

        bool match_ram = ok_demote && (seq_ram == 3000) && (seq_demote == 3000);
        if (match_ram) {
            for (const auto& sl : kv.layers) {
                size_t active_b = size_t(std::min(3000u, sl.capacity_toks)) * sl.bytes_per_tok;
                for (size_t i = 0; i < active_b; ++i) {
                    if (src[sl.k_offset + i] != dst_ram[sl.k_offset + i] ||
                        src[sl.v_offset + i] != dst_ram[sl.v_offset + i] ||
                        src[sl.k_offset + i] != dst_demote[sl.k_offset + i] ||
                        src[sl.v_offset + i] != dst_demote[sl.v_offset + i]) {
                        match_ram = false;
                        break;
                    }
                }
            }
        }
        CHECK(match_ram, "In-RAM KV slot pack/unpack + NVMe demotion bit-exact round-trip");
    }

    // 3. DFlash-2 Viterbi Lattice Walk & Exact Lossless Speculative Verification
    {
        glint::DFlash2Lattice lat;
        lat.block_size = 4;
        lat.top_k = 2;
        lat.candidates = {10, 0,  100, 101,  200, 201,  300, 301};
        lat.scores.assign(4 * 2 * 2, 0.0f);
        // Position 1: candidate 1 (101) slightly lower than 0 (100), but 101 -> 201 -> 301 has huge transition!
        lat.scores[(1 * 2 + 0) * 2 + 0] = 2.0f;
        lat.scores[(1 * 2 + 0) * 2 + 1] = 1.5f;
        lat.scores[(2 * 2 + 0) * 2 + 0] = 0.5f;
        lat.scores[(2 * 2 + 1) * 2 + 1] = 5.0f;
        lat.scores[(3 * 2 + 1) * 2 + 1] = 5.0f;

        auto viterbi = glint::dflash2_walk_lattice(lat, 10, true);
        CHECK(viterbi.size() == 4 && viterbi[0] == 10 && viterbi[1] == 101 && viterbi[2] == 201 && viterbi[3] == 301,
              "DFlash-2 Viterbi lattice walk finds globally optimal path");

        // Verify block: draft [10, 101, 201, 301], target agrees on 101 & 201, corrects pos 2 -> 999
        const uint32_t V = 1024;
        std::vector<float> logits(4 * V, -10.0f);
        logits[0 * V + 101] = 5.0f;
        logits[1 * V + 201] = 5.0f;
        logits[2 * V + 999] = 5.0f;
        auto vr = glint::dflash2_verify_block(viterbi, logits.data(), V);
        CHECK(vr.accepted_count == 2 && vr.accepted_tokens.size() == 3 && vr.accepted_tokens[2] == 999,
              "DFlash-2 lossless verify accepts prefix + emits exact target correction");
    }

    // 4. Apple Silicon Metal 4 MPP Kernel Compilation, Parity & Live Throughput Self-Test
#if defined(GLINT_HAS_METAL)
    {
        glint::MetalEngine eng;
        std::string err;
        bool init_ok = eng.init_metal(kernel_dir, true, &err);
        CHECK(init_ok, "Metal 4 MPP runtime shader compilation");
        if (init_ok) {
            glint::KernelBenchReport rpt;
            bool ok = eng.run_kernel_self_test(rpt, &err);
            CHECK(ok, "Metal 4 GPU kernel self-test execution");
            CHECK(rpt.max_abs_err_q4k < 1.5e-2f, "Q4_K Metal 4 MPP B=16 GEMM FP16 parity (< 1.5e-2)");
            CHECK(rpt.max_abs_err_swiglu < 1e-3f, "Fused FFN Gate+Up+SwiGLU Metal 4 MPP exact FP16 parity (< 1e-3 rel)");
            CHECK(rpt.max_abs_err_bf16 < 1.5e-2f, "BF16 Metal 4 MPP B=16 GEMM parity (< 1.5e-2)");
            CHECK(rpt.max_abs_err_lora < 1e-3f, "Q4_K GEMV + fused Rank-1 LoRA parity (< 1e-3)");
            CHECK(rpt.max_abs_err_conv < 1e-5f, "DFlash-2 fused dynamic conv1d parity (< 1e-5)");
            CHECK(rpt.max_abs_err_attn < 2e-3f, "FlashAttention-2 + Split-K + sigmoid gate parity (< 2e-3)");
            CHECK(rpt.q4k_gemm_b64_tflops > 1.0, "Metal 4 MPP Q4_K prefill achieves > 1 TFLOPS");
        } else {
            std::cerr << "  Metal init error: " << err << "\n";
        }
    }
#endif

    std::cout << "\nResult: " << g_passed << " passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}

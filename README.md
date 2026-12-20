# glint

**Native Apple Silicon Metal 4 inference engine for Muse Glimmer 1.5 (30B QAT-INT4) + DFlash-2 (`block_size = 16`).**

Built from scratch in clean C++20 and Apple Metal 4 (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`) with zero external dependencies. No CUDA shims, no cross-platform graph overhead, just Apple Unified Memory, Metal 4 Neural Accelerators, and the exact math of Muse Glimmer 1.5.

---

## Why glint

Muse Glimmer 1.5 has an architecture that maps unusually well to Apple Silicon when you stop treating it like a generic transformer:

1. **Super-Fused Apple Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d`):** 100% of linear weights in Muse Glimmer 1.5 are uniform lossless QAT-INT4 (`Q4_K`, 4.5 bits/weight). `glint` unpacks `Q4_K` tiles with coalesced 32-bit nibble loads, register-cached scale headers (`33.3 TFLOPS` on `64x64x64` prefill), and `4 KiB` SRAM `16x32x64` verify tiles (doubling M5 Max core occupancy to hit **87.2 ms** across all 52 layers, 97.3% of the raw hardware kernel floor!):
   - **Fused Q+K+V+Gate** in 1 Metal 4 MPP dispatch (reusing L2-hot `half` activations and saturating all GPU cores even on 2 KV heads).
   - **Fused FFN Gate+Up+SwiGLU** in 1 Metal 4 MPP dispatch with in-register `SiLU(gate) * up -> half`, eliminating intermediate FFN DRAM traffic completely.
   - **Fused Rank-1 LoRA + Post-Norm (`eps=1e-8`) + Residual Add + Next Pre-Norm (`eps=1e-5`) -> `half`** in 1 vectorized `float4` register-cached dispatch, eliminating 104 serial LoRA RMW passes and 2x residual DRAM reads per pass.
2. **Apple Metal 4 MPP GQA-16 FlashAttention-2 + Split-K (16:1 GQA):** Processes all 16 GQA query heads of each token together against shared 32-token K/V tiles in 15.25 KiB SRAM using M5 Neural Accelerators (`Q@K^T` and `P@V` on `matmul2d`), cutting KV DRAM bandwidth by **16x** across both long prefill and Split-K global decode.
3. **Full `block_size = 16` DFlash-2 Speculative Decoding on GPU:** Captures target layer inputs `[2, 14, 26, 38, 50]` directly into `half`, fuses K+V KV injection + 5-layer draft block into 1 command buffer with fused dual-output RMSNorm and fused Conv1D+Residual kernels (`17.4 ms` inject+draft), runs BF16 Metal 4 MPP selector projections + GPU exact top-16 + direct BF16 pairwise lattice scoring, and verifies 16 tokens in one Metal 4 MPP target pass (`87.2 ms`).
4. **Tiny 16:1 GQA Hybrid SWA-2048 + Global KV Cache + NVMe `.glkv` Slot Paging + Zero-RAM Idle Unload:** 39 of 52 layers use a power-of-2 4,096-slot SWA-2048 ring buffer (1-cycle bitmask indexing + up to 2,048-token rollback safety). Compact `.glkv` + `.gldk` session snapshots page multi-agent sessions to and from Apple NVMe SSD in **`~111 ms`** instead of 80-100 s cold re-prefill. Optional `--idle-unload <sec>` (or `POST /unload`) saves the active session to NVMe, frees GPU KV/scratch buffers, and advises macOS to reclaim weight pages (`<90 MiB` RSS while idle, `~140 ms` seamless wakeup).
5. **Drop-In OpenAI HTTP/1.1 + SSE Server:** Zero-dependency C++20 server supporting `/v1/chat/completions` (streaming SSE and non-streaming), Muse Glimmer 1.5 reasoning tags (`to=self` -> `reasoning_content`), native ATEM tool calling (`<atem:function_calls>` -> OpenAI `tool_calls`), `/v1/completions`, `/v1/models`, `/tokenize`, `/health`, `/unload`, and `/metrics` (JSON or Prometheus).

---

## Benchmarks (Apple M5 Max 36 GB, macOS)

### End-to-End Real 52-Layer Muse Glimmer 1.5 (30B Q4_K + Rank-1 LoRA + DFlash-2)

Measured uncontended head-to-head on the same Apple M5 Max 36 GB MacBook Pro (`glint v0.3.0`, `Metal4-MPP=ACTIVE`, LoRA ON):

| Workload / Metric | `llama.cpp 1.2.0` Baseline | `glint v0.3.0` (Measured) |
| --- | --- | --- |
| 20.5k-ctx real C++ codebase decode (`20,506` tok, `DFlash-2` + MPP Split-K FA2) | `5.0 - 17.5 tok/s` (dual-slot) / `31.3 - 35.7` (single peak) | **`64.67 tok/s`** (`mean_len 9.25`, 1.8-2.1x single / 3.7-12.9x dual) |
| Fresh C++20 LRU cache code decode (`DFlash-2`, `block_size=16` vs `n_max=7`) | `31.3 - 35.7 tok/s` (single-slot peak) | **`60.39 tok/s`** (`mean_len 6.42`, 1.7-1.9x faster) |
| 8k-ctx real Metal codebase prefill (`8,063` tok, MPP GQA-16 FA2 + `64x64x64`) | `290 - 370 tok/s` | **`410.93 tok/s`** (`19.6 s`) |
| 20.5k-ctx real C++ codebase prefill (`20,506` tok, MPP GQA-16 FA2) | `290 - 370 tok/s` | **`353.33 tok/s`** (`58.0 s`) |
| 30B dense non-speculative decode (`--no-spec`, LoRA ON) | `~18 - 20 tok/s` | **`20.58 - 21.42 tok/s`** (`3.1x` DFlash-2 speedup @ 20.5k ctx) |
| Multi-session KV slot reload (8,067 cached tok after 20.5k eviction) | `84 - 104 s` (cold eviction) | **`111.5 ms`** (`.glkv` NVMe paging, ~800x faster) |
| Zero-RAM idle unload (`POST /unload` / `--idle-unload`) + wakeup | Always resident (`~17 GiB`) | **`195 ms` unload (`1,158 -> 89 MiB` RSS), `~140 ms` wakeup** |
| Greedy logit parity (`"The capital of France is"` + LoRA) | `-0.4564` (`' Paris'`), 16/16 tokens | **`-0.4465` (`' Paris'`), 16/16 exact token match** |

### Kernel-Level Microbenchmarks (Muse Glimmer `6656 -> 19968` `Q4_K`, Metal Hardware GPU Timers)

| Kernel / Metric | Measured on Apple M5 Max | Parity vs CPU Reference |
| --- | --- | --- |
| `q4k_gemv_f32` (batch=1 + fused Rank-1 LoRA) | **`187.3 - 248.4 GB/s`** | `max_abs_err = 0.000011` |
| `q4k_gemm_b16_n32_f32` (Metal 4 MPP `16x32x64`, 4 KiB SRAM) | **`0.40 ms`** (`87.2 ms` real 52L verify!) | `max_abs_err = 0.009832` (FP16) |
| `q4k_gemm_b64_f32` (Metal 4 MPP `64x64x64`, cached headers) | **`2.04 ms`** (**`33.33 TFLOPS`**) | FP16 exact |
| `q4k_gemm_b16_swiglu_f16` (fused Gate+Up+SwiGLU, `16x32x64`) | 1 dispatch, 4 KiB SRAM, 0 intermediate DRAM | `< 1e-3` rel FP16 exact |
| `dflash2_dynamic_conv1d_f32` (`B=16, H=6656, K=2`) | **`7.1 - 19.2 us`** (`17.4 ms` full 5L draft) | `max_abs_err = 0.000000` |
| `flash_attn_gqa16_mpp_f16` + Split-K MPP (16:1 GQA) | 16x KV reuse on M5 Neural Accelerators | `< 2e-3` vs CPU F32 |
| Hybrid FP16 KV Cache @ 40,960 context | **`598.0 MiB`** base (+2k SWA rollback pad) | Bit-exact NVMe round-trip |

---

## Architecture Layout

```text
glint/
├── CMakeLists.txt
├── include/glint/
│   ├── gguf.hpp            # Zero-copy mmap GGUF v3 reader + BlockQ4K layout
│   ├── model.hpp           # Muse Glimmer 1.5 (52L) & DFlash-2 (5L, block=16) specs
│   ├── kv_cache.hpp        # Hybrid SWA-2048 + Global KV layout & NVMe .glkv paging
│   ├── dflash2.hpp         # Pairwise lattice walk/sampling + lossless verification
│   ├── tokenizer.hpp       # Byte-level BPE + Muse Glimmer chat/ATEM tool template
│   ├── metal_engine.hpp    # Native Apple Metal 4 MPP runtime interface
│   └── server.hpp          # Zero-dependency OpenAI HTTP/1.1 + SSE server
├── src/
│   ├── gguf.cpp
│   ├── kv_cache.cpp
│   ├── dflash2.cpp
│   ├── tokenizer.cpp
│   ├── server.cpp
│   ├── main.cpp
│   └── metal/
│       ├── metal_engine.mm
│       └── kernels/
│           ├── q4k_gemm.metal   # Metal 4 MPP Q4_K/BF16 GEMM, Fused QKVGate & FFN-SwiGLU, LoRA
│           ├── attention.metal  # Fused QK-Norm + NORM/NEOX RoPE + Zero-Barrier Split-K FA2
│           ├── norms_ffn.metal  # RMSNorm (1e-5/1e-8), Fused Post+Pre DualNorm, SwiGLU, Softcap
│           └── dflash2.metal    # Fused Dynamic Conv1D, GPU Top-16, Direct BF16 Lattice Scorer
└── tests/
    └── test_glint.cpp      # 16 unit, KV paging, Viterbi, and Metal 4 GPU parity tests
```

---

## Build & Run (macOS Apple Silicon)

Requires only macOS Command Line Tools + CMake (Metal 4 shaders compile at runtime in ~2 ms via Apple's Metal framework):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# Run all 16 unit + Apple Metal 4 GPU parity tests (<100 MB RAM)
./build/test_glint src/metal/kernels

# Run M5 Max Metal 4 kernel microbenchmarks (<100 MB RAM)
./build/glint bench --kernels src/metal/kernels

# Inspect Muse Glimmer 1.5 + DFlash-2 GGUF metadata and KV footprint
./build/glint inspect Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf

# Run interactive / CLI generation with full DFlash-2 block_size=16
./build/glint run \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf \
  --kernels src/metal/kernels \
  --prompt "Write a clean C++20 thread-safe LRU cache." \
  --max-tokens 512 --ctx 65536

# Serve OpenAI-compatible HTTP/SSE API with NVMe .glkv slot paging + zero-RAM idle unload
./build/glint serve \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf \
  --kernels src/metal/kernels \
  --slot-dir /tmp/glint-slots \
  --idle-unload 180 \
  --port 8089 --ctx 65536 --alias muse-glimmer-1.5
```

## License

MIT

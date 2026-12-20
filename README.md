# glint

**Native Apple Silicon Metal 4 inference engine for Muse Glimmer 1.5 (30B QAT-INT4) + DFlash-2 (`block_size = 16`).**

Built from scratch in clean C++20 and Apple Metal 4 (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`) with zero external dependencies. No CUDA shims, no cross-platform graph overhead, just Apple Unified Memory, Metal 4 Neural Accelerators, and the exact math of Muse Glimmer 1.5.

---

## Why glint

Muse Glimmer 1.5 has an architecture that maps unusually well to Apple Silicon when you stop treating it like a generic transformer:

1. **Super-Fused Apple Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d`):** 100% of linear weights in Muse Glimmer 1.5 are uniform lossless QAT-INT4 (`Q4_K`, 4.5 bits/weight). `glint` unpacks `Q4_K` tiles into 8 KiB threadgroup SRAM with coalesced 32-bit nibble loads and runs:
   - **Fused Q+K+V+Gate** in 1 Metal 4 MPP dispatch (reusing L2-hot `half` activations and saturating all GPU cores even on 2 KV heads).
   - **Fused FFN Gate+Up+SwiGLU** in 1 Metal 4 MPP dispatch with in-register `SiLU(gate) * up -> half`, eliminating intermediate FFN DRAM traffic completely.
   - **Fused Post-Norm (`eps=1e-8`) + Residual Add + Next Pre-Norm (`eps=1e-5`) -> `half`** in 1 dispatch, eliminating 104 serial passes per forward pass.
   - **Fused Rank-1 LoRA (`y += alpha * (x . a) * b`)** in-register for GEMV and batched epilogue for MPP GEMM.
2. **Zero-Barrier 4-Simdgroup Split-K FlashAttention-2 (16:1 GQA):** Each 32-lane simdgroup covers `head_dim = 128` via `float4`/`half4` with zero `threadgroup_barrier` calls inside the KV loop, plus 16-way Split-K across global layers so 40k-131k contexts saturate all GPU cores even at batch 1-16.
3. **Full `block_size = 16` DFlash-2 Speculative Decoding on GPU:** Captures target layer inputs `[2, 14, 26, 38, 50]` directly into `half`, fuses KV injection + 5-layer draft block into 1 command buffer, runs dynamic grouped conv1d (`kernel=2, group=16`) in a single Metal kernel, runs BF16 Metal 4 MPP selector projections + GPU exact top-16 + direct BF16 pairwise lattice scoring, and verifies 16 tokens in one Metal 4 MPP target pass.
4. **Tiny 16:1 GQA Hybrid SWA-2048 + Global KV Cache + NVMe `.glkv` Slot Paging:** 39 of 52 layers use a 2,048-token sliding window with 2 KV heads. At **40,960 tokens**, the full FP16 KV cache is only **598 MiB** (`78 MiB` SWA + `520 MiB` Global). Compact `.glkv` + `.gldk` session snapshots page multi-agent sessions to and from Apple NVMe SSD in `<150 ms` instead of 80-100 s cold re-prefill.
5. **Drop-In OpenAI HTTP/1.1 + SSE Server:** Zero-dependency C++20 server supporting `/v1/chat/completions` (streaming SSE and non-streaming), Muse Glimmer 1.5 reasoning tags (`to=self` -> `reasoning_content`), native ATEM tool calling (`<atem:function_calls>` -> OpenAI `tool_calls`), `/v1/completions`, `/v1/models`, `/tokenize`, `/health`, and `/metrics` (JSON or Prometheus).

---

## Benchmarks (Apple M5 Max 36 GB, macOS)

### End-to-End Real 52-Layer Muse Glimmer 1.5 (30B Q4_K + Rank-1 LoRA + DFlash-2)

Measured head-to-head on the same Apple M5 Max 36 GB MacBook Pro (`glint v0.2.0` measured with `Metal4-MPP=ACTIVE`, even while running under macOS Low Power Mode on a 20W adapter):

| Workload / Metric | `llama.cpp 1.2.0` Baseline | `glint v0.2.0` (Measured) |
| --- | --- | --- |
| Fresh C++20 code decode (`DFlash-2`, `block_size=16` vs `n_max=7`) | `31.3 - 35.7 tok/s` (single-slot peak) | **`55.68 tok/s`** (`mean_len 7.14`, 1.6-1.8x faster) |
| 5.5k-ctx code continuation decode (`DFlash-2` + Split-K Global FA2) | `5.0 - 17.5 tok/s` (dual-slot load) | **`46.13 tok/s`** (`mean_len 7.52`, 2.6-9.2x faster) |
| 30B dense non-speculative decode (`--no-spec`, LoRA ON) | `~18 - 20 tok/s` | **`21.42 tok/s`** |
| Warm chat prefill (`T = 427`, Metal 4 MPP `64x64x64`) | `290 - 370 tok/s` | **`409.14 tok/s`** |
| Multi-session KV slot switch penalty (40k ctx) | `84 - 104 s` (cold eviction) | **`<150 ms`** (`.glkv` NVMe paging, `598 MiB`) |
| Greedy logit parity (`"The capital of France is"` + LoRA) | `-0.4564` (`' Paris'`), 16/16 tokens | **`-0.4465` (`' Paris'`), 16/16 exact token match** |

### Kernel-Level Microbenchmarks (Muse Glimmer `6656 -> 19968` `Q4_K`, Metal Hardware GPU Timers)

| Kernel / Metric | Measured on Apple M5 Max | Parity vs CPU Reference |
| --- | --- | --- |
| `q4k_gemv_f32` (batch=1 + fused Rank-1 LoRA) | **`233.6 - 248.4 GB/s`** | `max_abs_err = 0.000011` |
| `q4k_gemm_b16_f32` (Metal 4 MPP `16x64x64` verify) | **`0.37 - 0.46 ms`** (`9.2 - 11.6 TFLOPS`) | `max_abs_err = 0.009832` (FP16) |
| `q4k_gemm_b64_f32` (Metal 4 MPP `64x64x64` prefill) | **`2.21 - 2.29 ms`** (`29.7 - 30.8 TFLOPS`) | FP16 exact |
| `q4k_gemm_b16_swiglu_f16` (fused Gate+Up+SwiGLU) | 1 dispatch, zero intermediate DRAM | `< 1e-3` rel FP16 exact |
| `dflash2_dynamic_conv1d_f32` (`B=16, H=6656, K=2`) | **`7.1 - 18.0 us`** | `max_abs_err = 0.000000` |
| `flash_attn_gated_gqa` + Split-K + Sigmoid Gate | Zero-barrier 4-simdgroup `float4`/`half4` | `< 2e-3` vs CPU F32 |
| Hybrid FP16 KV Cache @ 40,960 context | **`598.0 MiB`** (`78 MiB` SWA + `520 MiB` Global) | Bit-exact NVMe round-trip |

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

# Serve OpenAI-compatible HTTP/SSE API with automatic NVMe .glkv session paging
./build/glint serve \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf \
  --kernels src/metal/kernels \
  --slot-dir /tmp/glint-slots \
  --port 8089 --ctx 65536 --alias muse-glimmer-1.5
```

## License

MIT

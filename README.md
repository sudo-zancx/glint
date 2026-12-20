# glint

**Native Apple Silicon Metal 4 inference engine for Muse Glimmer 1.5 (30B QAT-INT4) + DFlash-2 (`block_size = 16`).**

Built from scratch in clean C++20 and Apple Metal 4 (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`) with zero external dependencies. No CUDA shims, no cross-platform graph overhead, just Apple Unified Memory, Metal 4 Neural Accelerators, and the exact math of Muse Glimmer 1.5.

---

## Why glint

Muse Glimmer 1.5 has an architecture that maps unusually well to Apple Silicon when you stop treating it like a generic transformer:

1. **Apple Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d`):** 100% of linear weights in Muse Glimmer 1.5 are uniform lossless QAT-INT4 (`Q4_K`, 4.5 bits/weight). `glint` unpacks `Q4_K` tiles directly into 8 KiB threadgroup SRAM with coalesced 32-bit nibble loads and fires Metal 4 `matmul2d` hardware MMA straight on `device half` activations (2.9x faster on M5 Max than manual SIMD loops even at batch-16 verification).
2. **Full `block_size = 16` DFlash-2 Speculative Decoding:** Fuses DFlash-2's dynamic grouped 1D convolution (`kernel=2, group=16`) from 12 separate graph ops into a **single 7.1 us Metal kernel** (exact `0.000000` error vs CPU reference), evaluates the `top_k=16, rank=256` pairwise candidate lattice on GPU, and walks the optimal path with Viterbi DP.
3. **Tiny 16:1 GQA Hybrid SWA-2048 + Global KV Cache:** 39 of 52 layers use a 2,048-token sliding window with only 2 KV heads. At **40,960 tokens**, the entire FP16 KV cache across all 52 layers is only **598 MiB** (`78 MiB` SWA ring buffers + `520 MiB` across the 13 global layers).
4. **NVMe KV Slot Paging:** Compact binary `.glkv` snapshots save and restore only active tokens per layer so multi-session switching loads from Apple NVMe SSD in `<150 ms` instead of 80-100 s cold re-prefill.
5. **Fused Rank-1 LoRA (`y += alpha * (x . a) * b`):** Fuses rank-1 adapters in-register during GEMV (`0.000011` max abs error) instead of adding per-layer adapter matmuls.

---

## Benchmarks (Apple M5 Max 36 GB, macOS)

### Fair Live Baseline (`llama.cpp 1.2.0` on M5 Max 36 GB, 40k context coding workload)

| Metric | `llama.cpp 1.2.0` Live Baseline |
| --- | --- |
| Active coding decode (single-slot peak, `n_max=7`) | `31.3 - 35.7 tok/s` |
| Active coding decode (dual-slot load, KV eviction) | `5.0 - 17.5 tok/s` |
| Prefill (`38k - 41k` context) | `290 - 370 tok/s` |
| DFlash-2 code acceptance (`n_max=7`, capped) | `91.6% - 93.3%` (`mean len 7.53`) |
| Cold 37k-token KV slot eviction penalty | `84 - 104 s` |

### `glint` v0.1 Verified M5 Max Metal 4 MPP Kernels (Muse Glimmer `6656 -> 19968` `Q4_K`)

Measured directly with Apple Metal hardware GPU timers (`GPUEndTime - GPUStartTime`) on Apple M5 Max (compiled with `-O3`, `Metal4-MPP=ACTIVE`, shaders compile in `1.5 ms` at startup):

| Kernel / Metric | Measured on Apple M5 Max | Parity vs CPU Reference |
| --- | --- | --- |
| `q4k_gemv_f32` (batch=1 + fused Rank-1 LoRA) | **`248.4 GB/s`** *(under live 2-slot GPU load)* | `max_abs_err = 0.000011` |
| `q4k_gemm_b16_f32` (Metal 4 MPP `16x64x64` verify) | **`1.18 ms`** (`3.59 TFLOPS`, 2.9x faster than manual SIMD) | `max_abs_err = 0.0098` (FP16) |
| `q4k_gemm_b64_f32` (Metal 4 MPP `64x64x64` prefill) | **`22.39 TFLOPS`** (`3.04 ms` / 256 tokens) | FP16 exact |
| `dflash2_dynamic_conv1d_f32` (`B=16, H=6656, K=2`) | **`7.10 us`** | `max_abs_err = 0.000000` |
| Hybrid FP16 KV Cache @ 40,960 context | **`598.0 MiB`** (`78 MiB` SWA + `520 MiB` Global) | Bit-exact NVMe round-trip |

---

## Architecture Layout

```text
glint/
├── CMakeLists.txt
├── include/glint/
│   ├── gguf.hpp            # Zero-copy mmap GGUF v3 reader + BlockQ4K layout
│   ├── model.hpp           # Muse Glimmer 1.5 (52L) & DFlash-2 (5L, block=16) specs
│   ├── kv_cache.hpp        # Hybrid SWA-2048 + Global KV layout & NVMe slot paging
│   ├── dflash2.hpp         # Pairwise candidate lattice Viterbi walk + lossless verify
│   ├── tokenizer.hpp       # Byte-level BPE + Muse Glimmer chat template
│   ├── metal_engine.hpp    # Native Apple Metal 4 MPP runtime interface
│   └── server.hpp          # Zero-dependency OpenAI-compatible HTTP server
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
│           ├── q4k_gemm.metal   # Metal 4 MPP matmul2d Q4_K GEMM + GEMV + Rank-1 LoRA
│           ├── attention.metal  # Fused QK-Norm + RoPE + SWA/Global 16:1 GQA + Sigmoid Gate
│           ├── norms_ffn.metal  # Fused RMSNorm (1e-5 / 1e-8) + Post-Norm Residual + SwiGLU + Softcap
│           └── dflash2.metal    # Fused DFlash-2 Dynamic Conv1D + Pairwise Lattice Scorer
└── tests/
    └── test_glint.cpp      # 13 unit, KV paging, Viterbi, and Metal 4 GPU parity tests
```

---

## Build & Run (macOS Apple Silicon)

Requires only macOS Command Line Tools + CMake (Metal 4 shaders compile at runtime in ~1.5 ms via Apple's Metal framework):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# Run all 13 unit + Apple Metal 4 GPU parity tests
./build/test_glint src/metal/kernels

# Run M5 Max Metal 4 kernel microbenchmarks (<100 MB RAM)
./build/glint bench --kernels src/metal/kernels

# Inspect Muse Glimmer 1.5 + DFlash-2 GGUF metadata and KV footprint
./build/glint inspect Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

## License

MIT

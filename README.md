# glint

**Native Apple Silicon Metal 4 inference engine for Muse Glimmer 1.5 (30B QAT-INT4) + DFlash-2 (`block_size = 16`).**

Built from scratch in clean C++20 and Apple Metal 4 (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`) with zero external dependencies. No CUDA shims, no cross-platform graph overhead, just Apple Unified Memory, Metal 4 Neural Accelerators, and the exact math of Muse Glimmer 1.5.

---

## Why glint

Muse Glimmer 1.5 has an architecture that maps unusually well to Apple Silicon when you stop treating it like a generic transformer:

1. **Super-Fused Apple Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d`):** 100% of linear weights in Muse Glimmer 1.5 are uniform lossless QAT-INT4 (`Q4_K`, 4.5 bits/weight). `glint` unpacks `Q4_K` tiles with coalesced 32-bit nibble loads, register-cached scale headers (`33.3 TFLOPS` on `64x64x64` prefill at `T=512`), and **1-simdgroup `2 KiB` SRAM `16x16x64` Split-K verify tiles** (zero `threadgroup_barrier`, hitting `245-276 GB/s` across all 40 M5 Max cores to run all 52 layers in **`76.5 ms`**!):
   - **Fused Split-K Q+K+V+Gate (`sk=4`)** in 1 Metal 4 MPP dispatch (`270 GB/s`) + 8 us L2 scatter.
   - **Fused 1-Simdgroup FFN Gate+Up+SwiGLU** in 1 Metal 4 MPP dispatch (`2 KiB` SRAM, zero `threadgroup_barrier`, zero intermediate FFN DRAM traffic).
   - **Fused Split-K (`sk=4`/`sk=6`) L2 Reduction + Rank-1 LoRA + Post-Norm (`eps=1e-8`) + Residual Add + Next Pre-Norm (`eps=1e-5`) -> `half`** in 1 vectorized `float4` register-cached dispatch, eliminating separate Split-K reduction passes, 104 LoRA RMW passes, and 2x residual DRAM reads.
   - **GPU Greedy Argmax (`gpu_argmax_rows_f32`)**: Skips 13 MB logit softcap RMW and 1.2 ms CPU vocab scan during greedy `B=16` verify (`cpu_verify = 0.005 ms`).
2. **Apple Metal 4 MPP GQA-16 FlashAttention-2 (`Bq=4, M=64` Prefill + Split-K Decode):** Processes 4 tokens x 16 GQA heads = **64 queries simultaneously** against shared 32-token K/V tiles in 20.5 KiB SRAM on M5 Neural Accelerators (`64x` KV DRAM bandwidth reduction during prefill!), plus 16x-reuse Split-K MPP FA2 for long-context decode.
3. **Full `block_size = 16` DFlash-2 Speculative Decoding on GPU:** Captures target layer inputs `[2, 14, 26, 38, 50]` directly into `half`, fuses K+V KV injection + 5-layer draft block into 1 command buffer with Split-K 1-simdgroup projections, fused dual-output RMSNorm, and fused Conv1D+Residual kernels (`15.1 ms` inject+draft), runs BF16 Metal 4 MPP selector projections + GPU exact top-16 + direct BF16 pairwise lattice scoring, and verifies 16 tokens in one Metal 4 MPP target pass (`76.5 ms`).
4. **Tiny 16:1 GQA Hybrid SWA-2048 + Global KV Cache + Hot In-RAM Slot Pool + NVMe `.glkv` Paging + Zero-RAM Idle Unload:** 39 of 52 layers use a power-of-2 4,096-slot SWA-2048 ring buffer (1-cycle bitmask indexing + up to 2,048-token rollback safety). Up to 3 active multi-agent sessions stay hot in Apple Unified Memory (`--ram-slots 3`, `~30 ms` memcpy switch, `>92%` RAM hit rate under 2-3 concurrent agents), while older slots spill to compact `.glkv` + `.gldk` NVMe snapshots (`99 ms` reload instead of 80-100 s cold re-prefill). Optional `--idle-unload <sec>` (or `POST /unload`) flushes RAM slots to NVMe, frees GPU KV/scratch buffers, and advises macOS to reclaim weight pages (`~100 MiB` RSS while idle, `<140 ms` seamless wakeup).
5. **Drop-In OpenAI HTTP/1.1 + SSE Server + Power-Aware Apple Silicon Eco Mode:** Zero-dependency C++20 server supporting `/v1/chat/completions` (streaming SSE and non-streaming), Muse Glimmer 1.5 reasoning tags (`to=self` -> `reasoning_content`), native ATEM tool calling (`<atem:function_calls>` -> OpenAI `tool_calls`), `/v1/completions`, `/v1/models`, `/tokenize`, `/health`, `/stats`, `/unload`, `/eco`, and `/metrics` (JSON or Prometheus). Native IOKit power inspection (`--eco auto`) runs at **100% full blast on >=120W adapters**, balances **70%-85% battery-aware duty on 90W-119W USB-C PD chargers** so overnight multi-agent runs stay net-charging, and automatically duty-cycles GPU bursts on 15W-65W chargers (`~30 C` flat thermals, 3x lower power draw).

---

## Benchmarks (Apple M5 Max 36 GB, macOS)

### End-to-End Real 52-Layer Muse Glimmer 1.5 (30B Q4_K + Rank-1 LoRA + DFlash-2)

Measured uncontended head-to-head on the same Apple M5 Max 36 GB MacBook Pro (`glint v0.4.0`, `Metal4-MPP=ACTIVE`, LoRA ON):

| Workload / Metric | `llama.cpp 1.2.0` Baseline | `glint v0.4.0` (Measured) |
| --- | --- | --- |
| Fresh C++20 LRU cache code decode (`DFlash-2`, `block_size=16` vs `n_max=7`) | `31.3 - 35.7 tok/s` (single-slot peak) | **`69.25 tok/s`** (`mean_len 6.42`, **1.9-2.2x faster**) |
| 20.5k-ctx real C++ codebase decode (`20,506` tok, `DFlash-2` + MPP Split-K FA2) | `5.0 - 17.5 tok/s` (dual-slot) / `31.3 - 35.7` (single peak) | **`68.23 tok/s`** (`mean_len 9.25`, **1.9-2.2x single / 3.9-13.6x dual**) |
| 8k-ctx real Metal codebase prefill (`8,063` tok, `Bq=4 M=64` MPP FA2 + `T=512`) | `290 - 370 tok/s` | **`433.32 tok/s`** (`18.6 s`) |
| 20.5k-ctx real C++ codebase prefill (`20,506` tok, `Bq=4 M=64` MPP FA2 + `T=512`) | `290 - 370 tok/s` | **`372.68 tok/s`** (`55.0 s`) |
| 30B dense non-speculative decode (`--no-spec`, LoRA ON) | `~18 - 20 tok/s` | **`20.58 - 21.42 tok/s`** (`3.3x` DFlash-2 speedup @ 20.5k ctx) |
| Multi-session KV slot reload (8,067 cached tok after 20.5k eviction) | `84 - 104 s` (cold eviction) | **`99.3 ms`** (`.glkv` NVMe paging, **~900x faster**) |
| Zero-RAM idle unload (`POST /unload` / `--idle-unload`) + wakeup | Always resident (`~17 GiB`) | **`239 ms` unload (`1,263 -> 101 MiB` RSS), `<140 ms` wakeup** |
| Greedy logit parity (`"The capital of France is"` + LoRA) | `-0.4564` (`' Paris'`), 16/16 tokens | **`-0.4465` (`' Paris'`), 16/16 exact token match** |

### Kernel-Level Microbenchmarks (Muse Glimmer `Q4_K`, Metal Hardware GPU Timers)

| Kernel / Metric | Measured on Apple M5 Max | Parity vs CPU Reference |
| --- | --- | --- |
| `q4k_gemm_b16_n16_sg1_splitk` (`16x16x64`, 1-SG, 2 KiB SRAM) | **`245 - 276 GB/s`** (`76.5 ms` real 52L verify!) | `max_abs_err = 0.009832` (FP16) |
| `q4k_gemm_b16_qkvg_sg1_splitk` (`sk=4`, 1-SG, 2 KiB SRAM) | **`0.121 ms`** (`269.6 GB/s`, `15.34 TFLOPS`) | FP16 exact |
| `q4k_gemm_b64_f32` (Metal 4 MPP `64x64x64`, cached headers) | **`2.04 ms`** (**`33.34 TFLOPS`**) | FP16 exact |
| `q4k_gemv_f32` (batch=1 + fused Rank-1 LoRA) | **`238.7 - 248.4 GB/s`** | `max_abs_err = 0.000011` |
| `dflash2_dynamic_conv1d_f32` (`B=16, H=6656, K=2`) | **`7.1 - 19.2 us`** (`15.1 ms` full 5L draft) | `max_abs_err = 0.000000` |
| `flash_attn_prefill_gqa16_q4_mpp_f16` (`Bq=4, M=64`) + Split-K | 64x prefill / 16x decode KV reuse on MPP | `< 2e-3` vs CPU F32 |
| `gpu_argmax_rows_f32` (greedy `B=16` verify) | **`0.005 ms`** CPU verify (0 softcap RMW) | Bit-exact greedy |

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
    └── test_glint.cpp      # 17 unit, RAM/NVMe KV paging, Viterbi, and Metal 4 GPU parity tests
```

---

## Build & Run (macOS Apple Silicon)

Requires only macOS Command Line Tools + CMake (Metal 4 shaders compile at runtime in ~2 ms via Apple's Metal framework):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# Run all 17 unit + Apple Metal 4 GPU parity tests (<100 MB RAM)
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

# Serve OpenAI-compatible HTTP/SSE API with NVMe .glkv paging + idle unload + power-aware Eco Mode
./build/glint serve \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf \
  --kernels src/metal/kernels \
  --slot-dir /tmp/glint-slots \
  --idle-unload 180 \
  --eco auto --duty-pct 25 \
  --port 8089 --ctx 65536 --alias muse-glimmer-1.5
```

## License

MIT

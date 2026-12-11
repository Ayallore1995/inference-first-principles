# Unit 5: Speculative Decoding & CUDA Kernel-Level Profiling

**Notebook:** [`notebooks/05_speculative_decoding_and_profiling.ipynb`](../notebooks/05_speculative_decoding_and_profiling.ipynb)  
**Benchmark Plot:** [`results/unit5_spec_decode_and_kernels.png`](../results/unit5_spec_decode_and_kernels.png)

## 1. Hypothesis
1. **Speculative Decoding (`5A`):** At `C=1`, single-token decode is memory-bandwidth bound (`~99%` idle Tensor Cores). Drafting `K = 5` candidate tokens cheaply and verifying them in one parallel target forward pass turns a single weight read into multiple emitted tokens with mathematically identical output — breaking past the `672 GB/s` memory wall on predictable workloads (code refactoring), while losing its benefit on high-entropy text or at high concurrency (`C=128`) where the compute factory is already saturated.
2. **CUDA Kernel Profiling (`5B`):** Profiling real GPU kernels with `torch.profiler` (`enforce_eager=True`) should directly expose `GEMV` weight-streaming kernels dominating `C=1` decode (`>90%`), switching to Tensor Core `GEMM` + higher $O(L^2)$ FlashAttention share in `L≈3,000` prefill, and revealing why eager Python kernel dispatch makes **CUDA Graphs** essential for low-latency decode.

## 2. Experimental Setup
- **Hardware:** NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, ~672 GB/s GDDR7, Driver `596.36`, CUDA `13.2`) + AMD X3D CPU (WSL2 Ubuntu).
- **Experiment 5A (`ngram` Prompt-Lookup Speculative Decoding):**
  ```bash
  vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --speculative-config '{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4,"prompt_lookup_min":2}'
  ```
  - Measured true effective decode throughput `(completion_tokens - 1) / (t_last - t_first)` on **Task A (Code Refactoring, `temp=0.0`, `out=200`)** and **Task B (Creative Story, `temp=0.9`, `out=200`)**, scraping live `vllm:spec_decode_*` counters from `/metrics`.
- **Experiment 5B (In-Process CUDA Kernel Profiling):**
  - `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `LLM("Qwen/Qwen2.5-3B-Instruct", gpu_memory_utilization=0.80, max_model_len=4096, enforce_eager=True)` wrapped in `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])`.
  - **Trace 1:** Pure prefill (`L ≈ 3,000` tokens, `max_tokens=1`).
  - **Trace 2:** Pure `C=1` decode (`max_tokens=32`, `ignore_eos=True`).

## 3. Measured Observations

### Experiment 5A: Breaking the `126.9 tok/s` Memory Wall (`Qwen2.5-7B-AWQ`, `ngram K=5`)

| Run (`C=1`) | Eff. Decode | Mean ITL | Draft Steps (`Δ`) | Accepted / Drafted | Tokens / Forward Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plain 7B AWQ Baseline (Unit 4C)** | `126.9 tok/s` | `7.88 ms` | — | — | `1.00` |
| **Task A: Code Edit (`temp=0.0`)** | **`274.2 tok/s` (2.16×)** | **`3.65 ms`** | `99` *(incl. warmup)* | `137 / 495` (**27.7%**) | **`2.38`** (`1 + 1.38`) |
| **Task B: Creative (`temp=0.9`)** | `133.9 tok/s` | `7.47 ms` | `189` (`288 - 99`) | **`10 / 945` (1.06%)** | **`1.05`** (`1 + 0.05`) |

- **2.16× Past Raw Memory Bandwidth:** Emitting `2.38` tokens/pass delivered a `2.16×` speedup on code editing — meaning verifying `6` tokens in parallel cost only `~8.7 ms` vs. `7.88 ms` for 1 token (**+10% step time for +138% more tokens**).
- **Monotonic Depth Decay (`40 → 30 → 25 → 23 → 19`):** Because speculative verification is sequential (rejecting position `i` discards `i+1…4`), accepted tokens per position strictly decay across `pos 0..4`.
- **`ngram` vs. GPU Draft Model Break-Even:** CPU `ngram` lookup takes microseconds, so Task B's `1.06%` acceptance had no slowdown (`133.9 tok/s`). By contrast, a GPU draft model (e.g., `5 × 1.5 ms = 7.5 ms` drafting + `8.5 ms` target verification = `16.0 ms/cycle`) must emit at least $16.0 / 7.88 \approx \mathbf{2.03\text{ tokens/cycle}}$ to break even; at `0.5` accepted tokens (`1.5` tokens/cycle), speed drops to $16.0 / 1.5 = \mathbf{10.67\text{ ms/tok}}$ (`93.8 tok/s` — **26% slower** than plain 7B).

![Unit 5 Speculative Decoding and CUDA Kernel Profiling](../results/unit5_spec_decode_and_kernels.png)

---

### Experiment 5B: Side-by-Side CUDA Kernel Profile (`Qwen2.5-3B` BF16, `enforce_eager=True`)

| Transformer Stage | `TRACE 1`: `L≈3,000` Prefill (`295.3 ms` GPU) | `TRACE 2`: `C=1` Decode ×32 (`315.7 ms` GPU) | Key Hardware Shift |
| :--- | :---: | :---: | :--- |
| **Linear Weights (`QKV`, `O`, `MLP`, `lm_head`)** | **`85.31%`** (`251.9 ms`)<br>`cutlass_80_tensorop_bf16_s16816gemm` (`2,160 µs`/call) | **`95.15%`** (`300.4 ms`)<br>`internal::gemvx::kernel` (`63–70 µs`/call) | **`GEMV` $\rightarrow$ Tensor Core `GEMM`** |
| **Self-Attention (`FlashAttention-2`)** | **`9.37%`** (`27.68 ms`, `768.9 µs`/layer) | **`1.33%`** (`4.21 ms`, `3.77 µs`/layer) | **7× GPU share** ($O(L^2)$ sag from Unit 3A) |
| **Non-Linear Activation (`SiLU`)** | **`3.50%`** (`10.34 ms`, `287.3 µs`/call) | **`0.81%`** (`2.56 ms`, `2.22 µs`/call) | Scales with parallel token count |
| **Fused LayerNorm (`RMSNorm`)** | **`0.82%`** (`2.43 ms`, `33.8 µs`/call) | **`1.10%`** (`3.48 ms`, `1.51 µs`/call) | Negligible in both regimes |
| **Other (`RoPE`, sampling, etc.)** | **`1.00%`** (`2.94 ms`) | **`1.61%`** (`5.06 ms`) | Minor kernels |
| **CPU Dispatch vs. GPU Time** | `301.7 ms` CPU vs. `295.3 ms` GPU (**1.02×**) | **`578.3 ms` CPU** vs. `315.7 ms` GPU (**1.83×**) | **Prefill = GPU-bound; Eager Decode = CPU-bound!** |

**Plain-English Kernel Takeaways:**
1. **`95.15%` Weight Streaming (`GEMV`), `1.33%` Attention at Short Decode:** Almost the entire `9.86 ms/tok` GPU time in `TRACE 2` is spent in `internal::gemvx::kernel` streaming `6.17 GB` of weights from VRAM; FlashAttention (`3.77 µs/layer`) and `SiLU` (`2.22 µs/layer`) are practically invisible.
2. **Amdahl's Law (Always Profile First):** Optimizing `SiLU` (`0.81%`) by `10×` speeds up total decode by only `~0.73%`; real speedups come from attacking the `95%` weight-read wall (quantization, batching, speculative decoding).
3. **Why CUDA Graphs Are Essential for Decode (Not Long Prefill):** In `TRACE 2`, the CPU spent **`101.1 µs`** launching FlashAttention kernels that finished on the GPU in **`3.77 µs`** (`27×` launch overhead), pushing total CPU time to `578.3 ms` vs. `315.7 ms` of GPU math (`1.83×`). Capturing all ~300 decode kernels into **one CUDA Graph** collapses CPU launch overhead to a single call. In `TRACE 1` prefill, each `GEMM` runs for `2,160 µs` vs. `67 µs` CPU launch (<3%), so eager execution is already `98%` GPU-bound (`301.7` vs. `295.3 ms`).

## 4. Engineering Takeaways
1. **Use zero-VRAM `ngram` speculative decoding on edit/RAG/agentic workloads** for free `2×+` `C=1` speedups with negligible downside on misses; avoid speculative decoding once high batch sizes (`C=64–128`) saturate GPU compute.
2. **Keep CUDA Graphs enabled for decode** (never ship `enforce_eager=True` in latency-sensitive serving), and focus optimization effort on the `85–95%` linear GEMM/GEMV budget rather than `~1%` elementwise ops.

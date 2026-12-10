# Unit 4: Quantization & Precision Trade-offs on 12 GB VRAM

**Notebook:** [`notebooks/04_quantization_and_precision.ipynb`](../notebooks/04_quantization_and_precision.ipynb)  
**Benchmark Plot:** [`results/unit4_quantization_tradeoffs.png`](../results/unit4_quantization_tradeoffs.png)

## 1. Hypothesis
1. **Memory-Bandwidth Bound (`C=1` Decode):** Because single-request decode is bounded by streaming model weights across the RTX 5070's `672 GB/s` GDDR7 bus, reducing weight precision from `BF16` (`W16A16`) -> `FP8` (`W8A8`) -> `4-bit AWQ` (`W4A16`) cuts bytes read per token and proportionally accelerates `C=1` decode speed while expanding the PagedAttention KV-cache pool.
2. **Compute-Bound Crossover (`Prefill` & `C=128`):** On Blackwell (`sm_120`), native `FP8` (`W8A8`) executes on dedicated FP8 Tensor Cores (`2×` peak TFLOPs vs. BF16), whereas `4-bit AWQ` (`W4A16`) must dequantize packed 4-bit weights back to FP16 on the fly and multiply on FP16 Tensor Cores — so `FP8` beats `AWQ` in compute-bound prefill and high-concurrency decode.
3. **Capacity Scaling (`7B` on `12 GB`):** Quantizing `Qwen2.5-7B-Instruct` (which needs `~15.2 GB` in BF16 and OOMs on `12 GB`) to `4-bit AWQ` fits comfortably inside `12 GB` VRAM with tens of thousands of KV tokens while outperforming `3B BF16` at `C=1` decode.

## 2. Experimental Setup
- **Hardware:** NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, ~672 GB/s GDDR7 bandwidth, Driver `596.36`, CUDA `13.2`) + AMD X3D CPU (WSL2 Ubuntu).
- **Serving Engine:** `vLLM 0.34.0` with `--gpu-memory-utilization 0.85 --max-model-len 8192` (`block_size=64`):
  - **3B BF16 (`W16A16`):** `vllm serve Qwen/Qwen2.5-3B-Instruct --gpu-memory-utilization 0.85 --max-model-len 8192`
  - **3B FP8 (`W8A8`, online dynamic quant):** `vllm serve Qwen/Qwen2.5-3B-Instruct --quantization fp8 --gpu-memory-utilization 0.85 --max-model-len 8192`
  - **3B AWQ (`W4A16`, `awq_marlin`):** `vllm serve Qwen/Qwen2.5-3B-Instruct-AWQ --gpu-memory-utilization 0.85 --max-model-len 8192`
  - **7B AWQ (`W4A16`, `awq_marlin`):** `vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --gpu-memory-utilization 0.85 --max-model-len 8192`
- **Workload:** `C=1` streaming probes at `L ≈ 163`, `1,057`, and `4,128` tokens (unique `uuid` prefix to bypass APC, `max_tokens=64`, `ignore_eos=True`), plus a `C=128` concurrency probe (`max_tokens=128`, `ignore_eos=True`) via `src/runner.py`.

## 3. Measured Observations

### Master Comparison (`RTX 5070 12 GB`, `util = 0.85`)

| Model & Precision | KV Pool (`tok` / `blocks`) | `C=1` Decode ITL (`p50`) | `C=1` Decode Speed | `L ≈ 4k` Prefill | `C=128` Batched Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-3B BF16** (`W16A16`) | `75,776` (`1,184`) | 10.25 ms | 97.5 tok/s | 9,588 tok/s | ~8,300 tok/s |
| **Qwen2.5-3B FP8** (`W8A8`) | `151,552` (`2,368`) | 6.58 ms | 152.0 tok/s | **15,029 tok/s** | **10,495.8 tok/s** (`1.43s`) |
| **Qwen2.5-3B AWQ** (`W4A16`) | **`186,368`** (`2,912`) | **4.52 ms** | **221.4 tok/s** | 9,322 tok/s | 7,258.2 tok/s (`2.14s`) |
| **Qwen2.5-7B AWQ** (`W4A16`) | `50,176` (`784`) | 7.88 ms | 126.9 tok/s | 4,458 tok/s | 3,735.7 tok/s (`4.20s`) |

![Unit 4 Quantization and Precision Trade-offs](../results/unit4_quantization_tradeoffs.png)

### Detailed `C=1` Prompt-Length Scaling

| Configuration | `L ≈ 163` TTFT / Prefill / ITL | `L ≈ 1,057` TTFT / Prefill / ITL | `L ≈ 4,128` TTFT / Prefill / ITL |
| :--- | :--- | :--- | :--- |
| **3B BF16** | `L=161`: 23.5 ms (6,849 tok/s) / 10.25 ms | `L=1057`: 105.6 ms (10,011 tok/s) / 10.29 ms | `L=4125`: 430.2 ms (9,588 tok/s) / 10.44 ms |
| **3B FP8** | `L=163`: 19.1 ms (8,531 tok/s) / 6.58 ms | `L=1057`: 71.1 ms (14,874 tok/s) / 6.64 ms | `L=4128`: 274.7 ms (15,029 tok/s) / 6.77 ms |
| **3B AWQ** | `L=164`: 24.4 ms (6,730 tok/s) / 4.52 ms | `L=1060`: 111.1 ms (9,545 tok/s) / 4.52 ms | `L=4131`: 443.1 ms (9,322 tok/s) / 4.67 ms |
| **7B AWQ** | `L=163`: 44.9 ms (3,627 tok/s) / 7.88 ms | `L=1057`: 235.6 ms (4,487 tok/s) / 7.91 ms | `L=4129`: 926.2 ms (4,458 tok/s) / 8.27 ms |

### First-Principles Physics Checks
1. **Why `C=1` Decode Accelerates (`10.25 → 6.58 → 4.52 ms`):**
   - **3B BF16 (`6.17 GB`):** $6.17\text{ GB} / 672\text{ GB/s} \approx 9.2\text{ ms} + 1.0\text{ ms overhead} \approx \mathbf{10.25\text{ ms}}$.
   - **3B FP8 (`~3.4 GB`, keeping ~622 MB BF16 `embed_tokens`/`lm_head`):** $3.4 / 672 \approx 5.05\text{ ms} + 1.5\text{ ms} \approx \mathbf{6.58\text{ ms}}$ (**1.56× faster**).
   - **3B AWQ (`~2.0 GB`):** $2.0 / 672 \approx 3.0\text{ ms} + 1.5\text{ ms} \approx \mathbf{4.52\text{ ms}}$ (**2.27× faster**).
   - **7B AWQ's "Missing `1.09 GB`" (`7.88 ms` measured vs. `9.6 ms` naive):** Although 7B AWQ stores two ~1.09 GB FP16 vocabulary tables (`embed_tokens` and `lm_head`), `C=1` decode only performs a single-row lookup (`~7 KB`) in `embed_tokens`, streaming only `lm_head` (`1.09 GB`) + quantized body (`~3.3 GB`) $\approx \mathbf{4.35\text{ GB}}$ per token:
     $$\frac{4.35\text{ GB}}{672\text{ GB/s}} + 1.5\text{ ms} \approx \mathbf{7.97\text{ ms}}\quad (\text{measured: }\mathbf{7.88\text{ ms}} = 126.9\text{ tok/s})$$

2. **The `W8A8` vs. `W4A16` Compute Crossover:**
   - **3B FP8 vs. 3B AWQ:** In compute-bound regimes, FP8's native `sm_120` FP8 Tensor Cores beat 4-bit AWQ by **+61%** on `L ≈ 4k` prefill (`15,029` vs. `9,322 tok/s`) and **+45%** at `C=128` decode (`10,495.8` vs. `7,258.2 tok/s`).
   - **AWQ dequantization tax at `C=128`:** `3B AWQ` drops **13% below** `3B BF16` (`7,258` vs. `~8,300 tok/s`) because unpacking 4-bit weights to FP16 adds instruction overhead without Tensor Core speedup.
   - **Amdahl's Law at `C=128` for FP8:** FP8 lifts `C=128` decode by **1.26×** (`8,300 → 10,496 tok/s`, not `2×`) because BF16 KV-cache attention, the BF16 `lm_head`, and sampling do not scale with FP8 GEMMs.

3. **KV-Cache Capacity & GQA Bandwidth Verification:**
   - **3B (`36 KiB/tok`):** Shrinking weights freed `~2.73 GB` in FP8, doubling KV capacity **literally 2.00×** (`75,776 → 151,552` tokens), while AWQ expanded it **2.46×** (`186,368` tokens). Quantizing the KV cache itself (`--kv-cache-dtype fp8`) doubles token capacity further (`~303k` tokens on 3B FP8) with negligible `C=1` ITL impact at short `L` (`0.003 GB / 672 GB/s ≈ 0.004 ms`).
   - **7B (`28` layers × `4` GQA KV heads × `128` dim × `2 (K,V)` × `2 B` = `56 KiB/tok`):** `50,176` tokens (`2.68 GiB`) fit inside 12 GB alongside 7B AWQ weights (`7B BF16` would need `~15.2 GB` and OOM). Growing context from `L=163 → 4,129` (`+3,966` tokens = `+0.227 GB` KV traffic) shifted ITL by **`+0.39 ms`** (`7.88 → 8.27 ms`), matching theory ($0.227 / 672 = \mathbf{+0.34\text{ ms}}$).

## 4. Engineering Takeaways & 12 GB Deployment Matrix

| Target Workload on 12 GB GPU | Optimal Choice | Why |
| :--- | :--- | :--- |
| **Single-user local coding / chat (`C = 1–2`)** | **`Qwen2.5-7B-AWQ` (`W4A16`)** | Highest model intelligence inside 12 GB while still streaming at **126.9 tok/s** (`+30%` faster than 3B BF16) with `50k` KV headroom. |
| **High-concurrency API (`C = 64–128`, batch summarization)** | **`Qwen2.5-3B-FP8` (`W8A8`)** | Blackwell native FP8 Tensor Cores deliver peak prefill (**15,029 tok/s**) and batched decode (**10,496 tok/s**) with `151.6k` KV tokens. |
| **Extreme `C=1` speed / maximum context pool** | **`Qwen2.5-3B-AWQ` (`W4A16`)** | Fastest single-stream latency (**4.52 ms / 221.4 tok/s**) and largest KV capacity (**186.4k** tokens). |

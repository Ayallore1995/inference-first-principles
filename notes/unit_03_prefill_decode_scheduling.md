# Unit 3: Prefill vs. Decode Dynamics, Chunked Prefill & Automatic Prefix Caching

**Notebook:** [`notebooks/03_prefill_decode_and_scheduling.ipynb`](../notebooks/03_prefill_decode_and_scheduling.ipynb)  
**Benchmark Plots:**  
- [`results/unit3_prefill_vs_decode_roofline.png`](../results/unit3_prefill_vs_decode_roofline.png)  
- [`results/unit3_chunked_prefill_and_apc.png`](../results/unit3_chunked_prefill_and_apc.png)

## 1. Hypothesis
1. **Prefill vs. Decode Roofline (`C=1`):** Prefill processes all prompt tokens in parallel by stacking them into one activation matrix (`GEMM`), reading model weights once per layer and rapidly saturating GPU compute (`TFLOPs`). By contrast, single-request autoregressive decode remains memory-bandwidth bound (`GEMV`), so Inter-Token Latency (`ITL`) is dominated by streaming the ~6.17 GB of BF16 weights and grows only slightly with KV-cache length (`L`).
2. **Head-of-Line Blocking & Chunked Prefill:** Because a transformer step runs synchronously layer-by-layer before any token in the batch is sampled, injecting long prefills into active decode streams stalls every streaming user's `ITL`. Capping per-iteration tokens via `--max-num-batched-tokens` trades a modest increase in prefill `TTFT` (from extra weight-read passes across smaller chunks) for bounded, smooth decode `ITL`.
3. **Automatic Prefix Caching (APC):** Reusing SHA-256-hashed PagedAttention KV blocks across requests sharing a static prefix cuts warm `TTFT` down to the cost of prefilling only the trailing suffix. Because causal attention makes every token's $K,V$ vectors depend on all preceding tokens, modifying even a single token at position `0` invalidates the entire downstream hash chain.

## 2. Experimental Setup
- **Hardware:** NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, ~672 GB/s GDDR7 bandwidth, Driver `596.36`, CUDA `13.2`) + AMD X3D CPU (WSL2 Ubuntu).
- **Serving Engine:** `vLLM 0.34.0` serving `Qwen/Qwen2.5-3B-Instruct` with `--gpu-memory-utilization 0.85 --max-model-len 8192`.
  - **Experiment 3A:** Default server (`--max-num-batched-tokens` default `2048`), `C=1` streaming probes (`max_tokens=64`, `ignore_eos=True`) with unique per-request `uuid` prefixes to bypass APC.
  - **Experiment 3B:** `16` concurrent streaming victims (`max_tokens=160`) collided at `t = 0.6s` with `4` concurrent ~6,000-word unique-prefix bullies (`max_tokens=16`), swept across `--max-num-batched-tokens` = `512`, `2048`, and `8192`.
  - **Experiment 3C:** Default APC enabled (`enable_prefix_caching=True`, `block_size=64`, `num_gpu_blocks=1184`, `kv_cache_size_tokens=75776`, `prefix_caching_hash_algo=sha256`), probing a shared ~6,000-word prefix followed by a 1-token timestamp edit at line 1, with Prometheus `vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total` scraped from `/metrics`.

## 3. Measured Observations

### Experiment 3A: Single-Request (`C=1`) Prefill vs. Decode Scaling

| Prompt Length (`L`, tok) | TTFT (ms) | Prefill Throughput (tok/s) | Decode ITL `p50` (ms) | Decode ITL `p99` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 161 | 23.5 | 6,849 | 10.25 | 10.39 |
| 549 | 63.9 | 8,589 | 10.25 | 10.41 |
| 1,057 | 105.6 | **10,011** | 10.29 | 10.40 |
| 2,083 | 215.5 | 9,667 | 10.31 | 10.57 |
| 4,125 | 430.2 | 9,588 | 10.44 | 10.59 |
| 6,179 | 667.8 | 9,252 | 10.65 | 10.81 |

![Unit 3A Prefill vs Decode Roofline](../results/unit3_prefill_vs_decode_roofline.png)

**First-Principles Physics Check (`3A`):**
- **Compute Roofline & $O(L^2)$ Sag:** Between `L = 161` and `L = 1,057`, tokens grow **6.6×** while TTFT grows only **4.5×** (`23.5 → 105.6 ms`), climbing out of the fixed ~10 ms weight-read floor to a **10,011 tok/s** compute ceiling. From `L = 1,057 → 6,179`, throughput tapers gently by ~7.6% (`10,011 → 9,252 tok/s`) as $O(L^2)$ attention FLOPs and chunk boundaries begin to show.
- **GQA KV-Cache Bandwidth Math:** `Qwen/Qwen2.5-3B-Instruct` uses `36` layers, `2` GQA KV heads, `head_dim = 128`, `2` tensors ($K, V$), and `2` bytes (BF16):
  $$\text{KV per token} = 36 \times 2 \times 128 \times 2 \times 2\text{ B} = 36{,}864\text{ B} = 36\text{ KiB/token}$$
  Growing the prompt from `161` to `6,179` (`+6,018` tokens) adds $6{,}018 \times 36\text{ KiB} \approx 216.6\text{ MiB}$ (`~0.22 GB`) per decode step. At `672 GB/s`:
  $$\Delta\text{ITL}_{\text{theory}} = \frac{0.22\text{ GB}}{672\text{ GB/s}} \approx \mathbf{+0.33\text{ ms}} \quad\text{vs.}\quad \Delta\text{ITL}_{\text{measured}} = 10.65 - 10.25 = \mathbf{+0.40\text{ ms}}$$
  Because `6.17 GB` of model weights dwarfs `0.22 GB` of KV cache at `C=1`, single-request decode ITL stays nearly flat. *(By contrast, at `C=32` with 6k context each, $32 \times 0.22\text{ GB} = 7.04\text{ GB}$ of KV cache overtakes the weights and exceeds 12 GB VRAM.)*

---

### Experiment 3B: Prefill-Decode Interference & Chunked Prefill Sweep

| `--max-num-batched-tokens` | Victim ITL `p50` | Victim ITL `p95` | Victim ITL `p99` | Victim ITL `MAX` | Bully Avg TTFT | Bully TTFTs (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`512`** (tight chunks) | 12.0 ms | 63.7 ms | **65.3 ms** | **67.9 ms** | 1,849.9 ms | `[762.5, 1484.4, 2211.3, 2941.5]` |
| **`2048`** (vLLM default) | 11.2 ms | 211.4 ms | 236.2 ms | **239.3 ms** | **1,653.6 ms** | `[678.7, 1328.1, 1983.2, 2624.5]` |
| **`8192`** (mega-batch) | 11.2 ms | 14.9 ms | **826.5 ms** | **849.8 ms** | 1,762.9 ms | `[666.2, 1493.4, 2339.9, 2552.0]` |

- **12.5× Tail-ITL Reduction (`512` vs. `8192`):** Dropping the token budget from `8192` to `512` cuts worst-case victim decode stalls from **849.8 ms** (nearly a full second when Bully #1 + part of Bully #2 pack into a single ~8,192-token step) down to **67.9 ms** (**3.5×** lower than the `2048` default of **239.3 ms**).
- **Why Bully TTFT Rose at `512` (`1,653.6 → 1,849.9 ms`):** Chunking splits the ~24,700 combined bully tokens into ~48 forward passes at `512` instead of ~12 at `2048`. Those **36 extra full weight reads** cost:
  $$\frac{36 \times 6.17\text{ GB}}{672\text{ GB/s}} \approx \mathbf{+330\text{ ms}}$$
  which closely matches the **+317 ms** shift on Bully #4 (`2,624.5 → 2,941.5 ms`).

---

### Experiment 3C: Automatic Prefix Caching & Causal Chain-Hash Busting

| Request | Condition | Prompt Length (`L`) | TTFT (ms) | Cumulative Queries | Cumulative Hits |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Req 1 | Cold miss (unique prefix) | 6,074 | **686.6** | — | — |
| Req 2 | Warm hit (new suffix) | 6,073 | **34.8** | — | — |
| Req 3 | Warm hit (new suffix) | 6,073 | **32.7** | — | — |
| Req 4 | Warm hit (new suffix) | 6,074 | **34.2** | 24,294 | 18,048 |
| Bust 1 | `Time=18:00:00` prepended | 6,052 | **643.4** | — | — |
| Bust 2 | `Time=18:00:01` prepended | 6,052 | **640.4** | 36,398 | 18,048 (`+0`) |

![Unit 3B & 3C Chunked Prefill and APC](../results/unit3_chunked_prefill_and_apc.png)

- **~20× TTFT Speedup & Exact Block Accounting:** Across Requests 2–4, `18,048` of `24,294` queried tokens hit cache: $\frac{18{,}048}{3} = \mathbf{6{,}016\text{ tokens/req}} = \mathbf{94 \times 64\text{-token SHA-256 blocks}}$ (**99.1%** cache hit per warm request), leaving only the trailing ~57 suffix tokens to prefill (`32.7–34.8 ms`).
- **1-Token Bust (`0.0%` Hit):** Prepending a changing 1-token timestamp at position `0` queried `+12,104` tokens (`24,294 → 36,398`) with **`+0` cache hits**, snapping TTFT straight back to **640.4–643.4 ms**.
- **Shared-Prefix VRAM Compression:** When `32` concurrent requests share that 6,000-token prefix, PagedAttention reference-counts the same `94` physical blocks — compressing KV footprint **32×** from `7.04 GB` down to **`0.22 GB`**. *(Note: plain PagedAttention decode still re-reads those shared blocks per sequence unless Cascade Attention / shared-prefix kernels fuse the query batch.)*

## 4. Engineering Takeaways
1. **Tune `--max-num-batched-tokens` for your SLA:** `512` protects interactive streaming smoothness (`MAX ITL < 68 ms`) under heavy mixed traffic; `2048` favors prefill TTFT while still bounding stalls below ~240 ms.
2. **Keep prefixes strictly static-first:** Place system prompts, tool schemas, and RAG context at position `0`, and append dynamic metadata (timestamps, user IDs, queries) at the **end** of the prompt so SHA-256 block chain hashes stay intact.

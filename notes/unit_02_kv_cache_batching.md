# Unit 2: KV Cache Scaling & PagedAttention

**Notebook:** [`notebooks/02_kv_cache_and_batching.ipynb`](../notebooks/02_kv_cache_and_batching.ipynb)  
**Benchmark Plot:** [`results/unit2_kv_cache_saturation.png`](../results/unit2_kv_cache_saturation.png)

## 1. Hypothesis
Caching Key ($K$) and Value ($V$) tensors eliminates $O(N^2)$ attention recomputation during autoregressive decode, trading compute for VRAM capacity. Because total KV cache memory scales linearly with both active batch size and sequence length ($B \times L$), driving high concurrency with long contexts on a 12 GB GPU should exhaust PagedAttention KV-cache blocks **before** GPU compute saturates, forcing the scheduler to throttle active sequences, queue incoming requests, and preempt running work.

## 2. Experimental Setup
- **Hardware:** NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, Driver `596.36`, CUDA `13.2`) + AMD X3D CPU (WSL2 Ubuntu).
- **Server Launch Command:**
  ```bash
  vllm serve Qwen/Qwen2.5-3B-Instruct --gpu-memory-utilization 0.75 --max-model-len 8192
  ```
- **Workload:** Long prompt (~2,500–3,000 tokens via repeated prompt block) + `max_tokens = 512`, `temperature = 0`, `extra_body={"ignore_eos": True}`, swept across `C = 32, 64, 128`.
- **Telemetry:** Threaded Prometheus scraper (`src/metrics.py`, `MetricsMonitor(interval=0.2)`) polling `http://localhost:8000/metrics` for:
  - `vllm:kv_cache_usage_perc`
  - `vllm:num_requests_running`
  - `vllm:num_requests_waiting`
  - `vllm:num_preemptions_total`

## 3. Measured Observations

### Long-Context Concurrency Sweep (`max_tokens = 512`, `ignore_eos = True`)

| Concurrency (`C`) | Aggregate Throughput (tok/s) | Avg Latency (s) | Peak KV Cache | Peak Running | Peak Waiting | Preemptions (`delta`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1,830.8 | 8.92 | 39.40% | 32 | 0 | 0 |
| 64 | 2,746.0 | 11.85 | 72.77% | 64 | 0 | 0 |
| 128 | 3,016.0 | 19.37 | 100.00% | 128 | 37 | 49 |

![Unit 2 KV Cache Saturation and Scheduler Dynamics](../results/unit2_kv_cache_saturation.png)

### Time-Series Dynamics at `C = 128`
1. **Discrete Stair-Step Block Allocations (`t = 0s -> 12s`):** `vllm:kv_cache_usage_perc` does not rise as a smooth diagonal; it climbs in distinct flat plateaus (~21% -> ~36% -> ~51% -> ~65% -> ~80% -> ~95% -> **~98–100%** around `t ≈ 12s`). This signature reflects PagedAttention allocating fixed-size KV blocks in lockstep as the synchronized batch crosses token-block boundaries.
2. **KV Block Exhaustion, Throttling & Preemptions (`t ≈ 12s -> 18s`):** Once KV-cache capacity hits ~100%, vLLM can no longer allocate new decode blocks for all `128` concurrent sequences. `vllm:num_requests_running` throttles down from `128` (`128 -> ~121 -> ~103 -> ~91`), while `vllm:num_requests_waiting` climbs to **~20–38 queued requests** (peaking at `37`, with `49` total preemptions). Aggregate throughput caps at **~3,016 tok/s** — well below the **~8,300 tok/s** compute ceiling established in Unit 1 — proving VRAM KV-cache capacity became the primary bottleneck.
3. **Block Reclamation & Queue Drain (`t ≈ 18s -> 22s`):** Once the leading wave finishes all `512` decode tokens, vLLM immediately returns their KV blocks to the shared pool. Waiting requests are admitted and completed (`Waiting -> 0`), and `vllm:kv_cache_usage_perc` drops sharply back toward baseline (~10–15%).

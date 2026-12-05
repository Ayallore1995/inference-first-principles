# Unit 1: The Memory Wall & Compute Saturation

**Notebook:** [`notebooks/01_memory_wall_and_saturation.ipynb`](../notebooks/01_memory_wall_and_saturation.ipynb)  
**Benchmark Plot:** [`results/unit1_long_prompt_sweep.png`](../results/unit1_long_prompt_sweep.png)

## 1. Hypothesis
Single-stream autoregressive LLM decode is **memory-bandwidth bound (`GEMV`)**: generating a single output token requires streaming the entire model's weights from VRAM for only a handful of floating-point operations per weight.

Increasing request concurrency amortizes each weight read across batched sequences (turning `GEMV` into `GEMM`), raising arithmetic intensity and scaling aggregate token throughput nearly linearly until GPU compute or memory capacity saturates. Past that saturation knee, total throughput should flatten while per-request latency grows linearly with queue/batch size.

## 2. Experimental Setup
- **Hardware:** NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, Driver `596.36`, CUDA `13.2`) + AMD X3D CPU (WSL2 Ubuntu).
- **Serving Stack:** `vLLM 0.34.0` serving `Qwen/Qwen2.5-3B-Instruct` on `http://localhost:8000/v1` (`--max-model-len 8192`).
- **Load Generator:** Concurrent OpenAI-compatible client (`src/runner.py`, `ThreadPoolExecutor`) sweeping concurrency from `C = 1` up to `C = 512` at `max_tokens = 128` and `max_tokens = 256` with `temperature = 0`.
- **Controlled Decode Length:** All final runs enforce `extra_body={"ignore_eos": True}` so every request decodes the exact target token count.

## 3. Measured Observations

### Short-Prompt Compute Saturation (`max_tokens = 256`, `ignore_eos = True`)

| Concurrency (`C`) | Aggregate Throughput (tok/s) | Avg Request Latency (s) | Regime |
| ---: | ---: | ---: | --- |
| 8 | 735.4 | 2.78 | Memory-bandwidth bound (`GEMV -> GEMM`) |
| 16 | 1,442.9 | 2.82 | Linear batching scaling |
| 32 | 2,696.0 | 3.00 | Linear batching scaling |
| 64 | 5,014.0 | 3.21 | Approaching compute knee |
| 128 | 7,997.5 | 4.00 | Saturation knee |
| 256 | 8,371.2 | 7.58 | Compute-saturated plateau |
| 512 | 8,357.8 | 11.37 | Compute-saturated plateau (latency-bound) |

### Single-Stream Baseline & Longer-Prompt Sweep (`60x` repeated block, `max_tokens = 256`, `ignore_eos = True`)

| Concurrency (`C`) | Aggregate Throughput (tok/s) | Avg Request Latency (s) | Avg Output Tokens |
| ---: | ---: | ---: | ---: |
| 1 | 95.3 | 2.69 | 256 |
| 8 | 713.8 | 2.86 | 256 |
| 16 | 1,375.6 | 2.96 | 256 |
| 32 | 2,470.7 | 3.29 | 256 |
| 64 | 4,343.4 | 3.72 | 256 |
| 128 | 6,341.4 | 5.07 | 256 |

![Unit 1 Throughput and Latency vs Concurrency](../results/unit1_long_prompt_sweep.png)

### Key Findings
1. **Single-Stream Memory Wall (`C = 1`):** End-to-end wall throughput sits at **~95–100 tok/s**, reflecting the cost of streaming model parameters from 12 GB VRAM once per generated token.
2. **Saturation Knee (`C ≈ 128–256`):** Aggregate throughput plateaus at **~8,300 tok/s** across both `max_tokens = 128` and `max_tokens = 256` sweeps (~85x single-stream throughput).
3. **Latency Inflation Beyond the Knee:** Once saturated at ~8,300 tok/s, adding further concurrency yields zero additional throughput while average per-request latency climbs linearly/steeply (~5.6s at `max_tokens = 128`; ~11.4–11.5s at `max_tokens = 256`).
4. **Data Hygiene Finding (`ignore_eos=True`):** Earlier runs with deterministic short prompts and default EOS stopping showed artificial mid-batch latency dips around `C = 16` because sequences terminated early at variable lengths. Setting `extra_body={"ignore_eos": True}` eliminated early-EOS artifacts and produced clean, monotonic scaling curves.

# inference-first-principles

Empirical, first-principles benchmarks of LLM inference bottlenecks on consumer GPU hardware using **vLLM** and **Qwen2.5-3B-Instruct**.

Rather than relying on synthetic calculators, each unit tests a concrete hardware or systems hypothesis against a live vLLM server and its Prometheus `/metrics` telemetry.

## Hardware & Runtime Environment

| Component | Specification |
| --- | --- |
| **Host OS** | Windows 11 + WSL2 Ubuntu (`3.0.5.0`) |
| **CPU** | AMD X3D desktop CPU |
| **GPU** | NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`) |
| **Driver / CUDA** | NVIDIA Driver `596.36` / CUDA `13.2` |
| **Serving Stack** | `vLLM 0.34.0` (`torch 2.14.0+cu132`, Python `3.12.16` via `uv`) |
| **Model** | `Qwen/Qwen2.5-3B-Instruct` (`http://localhost:8000/v1`, `/metrics`) |
| **Client / Analysis** | JupyterLab (`localhost:8888`), `openai`, `requests`, `matplotlib` |

## Benchmark Summary

| Unit | Focus | Key Measured Result (RTX 5070, 12 GB) | Notebook | Notes |
| --- | --- | --- | --- | --- |
| **Unit 1** | Memory Wall & Compute Saturation | Single-stream decode (`C=1`) hits **~95–100 tok/s** (bandwidth-bound `GEMV`). Batching scales throughput to a **~8,300 tok/s** compute saturation plateau at `C ≈ 128–256`, beyond which per-request latency rises steeply (~5.6s at `128` tok; ~11.4–11.5s at `256` tok). | [01_memory_wall_and_saturation.ipynb](notebooks/01_memory_wall_and_saturation.ipynb) | [unit_01_memory_wall.md](notes/unit_01_memory_wall.md) |
| **Unit 2** | KV Cache Scaling & PagedAttention | With `--gpu-memory-utilization 0.75 --max-model-len 8192` and ~2.5k–3k-token prompts + `512` decode tokens at `C=128`, KV-cache usage climbs in discrete PagedAttention plateaus to **100%** at `t ≈ 12s`, triggering queueing (**peak 37 waiting**, **49 preemptions**) and capping throughput at **~3,016 tok/s** well before compute saturates. | [02_kv_cache_and_batching.ipynb](notebooks/02_kv_cache_and_batching.ipynb) | [unit_02_kv_cache_batching.md](notes/unit_02_kv_cache_batching.md) |

![Unit 2 KV Cache Saturation & Queue Dynamics](results/unit2_kv_cache_saturation.png)

## Repository Structure

```text
inference-first-principles/
├── .gitignore
├── README.md
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── metrics.py          # Prometheus /metrics scraper & threaded MetricsMonitor
│   └── runner.py           # Concurrent OpenAI-compatible load probe with BadRequestError guard
├── notebooks/
│   ├── 01_memory_wall_and_saturation.ipynb
│   └── 02_kv_cache_and_batching.ipynb
├── notes/
│   ├── unit_01_memory_wall.md
│   └── unit_02_kv_cache_batching.md
└── results/
    ├── .gitkeep
    ├── unit1_long_prompt_sweep.png
    └── unit2_kv_cache_saturation.png
```

## Quickstart (WSL2 Ubuntu)

### 1. Environment Setup
```bash
# Install uv if not already available
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

# Create Python 3.12 virtualenv and install vLLM + client dependencies
uv venv ~/.vllm --python 3.12
source ~/.vllm/bin/activate
uv pip install vllm --torch-backend=auto
uv pip install -e ".[dev]"
```

### 2. Launch vLLM Server
In Terminal 1:
```bash
source ~/.vllm/bin/activate

# Unit 1 (Compute saturation sweeps)
vllm serve Qwen/Qwen2.5-3B-Instruct --gpu-memory-utilization 0.85 --max-model-len 8192

# Unit 2 (Tighter KV-cache pool for PagedAttention saturation study)
vllm serve Qwen/Qwen2.5-3B-Instruct --gpu-memory-utilization 0.75 --max-model-len 8192
```

Verify endpoints are up:
```bash
curl -s http://localhost:8000/v1/models
curl -s http://localhost:8000/metrics | grep -E "vllm:(kv_cache_usage_perc|num_requests_|num_preemptions_total)"
```

### 3. Launch JupyterLab
In Terminal 2:
```bash
source ~/.vllm/bin/activate
jupyter lab
```
Open `http://localhost:8888` and run the notebooks inside `notebooks/`.

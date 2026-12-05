"""Concurrent OpenAI-compatible load probe for vLLM benchmarking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Iterable

from openai import APIConnectionError, APIError, BadRequestError, OpenAI

from src.metrics import METRICS_URL, MetricsMonitor

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


@dataclass
class RequestResult:
    """Outcome of a single completion request."""

    latency_s: float
    completion_tokens: int
    prompt_tokens: int = 0
    ok: bool = True
    error: str | None = None


@dataclass
class SweepResult:
    """Aggregate benchmark results for one concurrency level."""

    concurrency: int
    total_time_s: float
    total_tokens: int
    throughput_tok_s: float
    avg_latency_s: float
    avg_output_tokens: float
    succeeded: int
    failed: int
    errors: list[str] = field(default_factory=list)
    metrics_samples: list[dict[str, float]] = field(default_factory=list)
    metrics_summary: str = ""


def make_client(
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = "unused",
) -> OpenAI:
    """Create an OpenAI-compatible client targeting a local vLLM server."""
    return OpenAI(base_url=base_url, api_key=api_key)


def send_completion(
    client: OpenAI,
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 256,
    temperature: float = 0.0,
    ignore_eos: bool = True,
) -> RequestResult:
    """Send one completion request, guarding against BadRequestError (e.g. context overflow)."""
    t0 = time.perf_counter()
    extra_body = {"ignore_eos": True} if ignore_eos else None
    try:
        resp = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        dt = time.perf_counter() - t0
        out_toks = resp.usage.completion_tokens if resp.usage else max_tokens
        in_toks = resp.usage.prompt_tokens if resp.usage else 0
        return RequestResult(
            latency_s=dt,
            completion_tokens=out_toks,
            prompt_tokens=in_toks,
            ok=True,
        )
    except BadRequestError as exc:
        dt = time.perf_counter() - t0
        return RequestResult(
            latency_s=dt,
            completion_tokens=0,
            ok=False,
            error=f"BadRequestError (likely exceeds --max-model-len): {exc}",
        )
    except (APIConnectionError, APIError) as exc:
        dt = time.perf_counter() - t0
        return RequestResult(
            latency_s=dt,
            completion_tokens=0,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_concurrency_probe(
    concurrency: int,
    prompt: str,
    *,
    client: OpenAI | None = None,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 256,
    temperature: float = 0.0,
    ignore_eos: bool = True,
    monitor: MetricsMonitor | None = None,
) -> SweepResult:
    """Launch ``concurrency`` parallel requests and return aggregate throughput and latency."""
    active_client = client or make_client(base_url=base_url)

    def _worker(_: int) -> RequestResult:
        return send_completion(
            active_client,
            prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_eos=ignore_eos,
        )

    if monitor is not None:
        monitor.start()

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(_worker, range(concurrency)))
    total_time = time.perf_counter() - t_start

    samples: list[dict[str, float]] = []
    metrics_summary = ""
    if monitor is not None:
        samples = list(monitor.stop())
        metrics_summary = monitor.summary()

    ok_results = [r for r in results if r.ok]
    err_results = [r for r in results if not r.ok]

    total_toks = sum(r.completion_tokens for r in ok_results)
    avg_lat = (
        sum(r.latency_s for r in ok_results) / len(ok_results)
        if ok_results
        else 0.0
    )
    avg_out = total_toks / len(ok_results) if ok_results else 0.0
    tps = total_toks / total_time if total_time > 0 else 0.0

    return SweepResult(
        concurrency=concurrency,
        total_time_s=total_time,
        total_tokens=total_toks,
        throughput_tok_s=tps,
        avg_latency_s=avg_lat,
        avg_output_tokens=avg_out,
        succeeded=len(ok_results),
        failed=len(err_results),
        errors=[r.error for r in err_results if r.error],
        metrics_samples=samples,
        metrics_summary=metrics_summary,
    )


def run_concurrency_sweep(
    concurrencies: Iterable[int],
    prompt: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 256,
    temperature: float = 0.0,
    ignore_eos: bool = True,
    monitor_interval: float | None = None,
    metrics_url: str = METRICS_URL,
    verbose: bool = True,
) -> list[SweepResult]:
    """Run ``run_concurrency_probe`` across a sequence of concurrency levels."""
    client = make_client(base_url=base_url)
    monitor = (
        MetricsMonitor(interval=monitor_interval, url=metrics_url)
        if monitor_interval is not None
        else None
    )

    sweep_results: list[SweepResult] = []
    for c in concurrencies:
        res = run_concurrency_probe(
            c,
            prompt,
            client=client,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_eos=ignore_eos,
            monitor=monitor,
        )
        sweep_results.append(res)
        if verbose:
            line = (
                f"C={res.concurrency:3d}: tok/s={res.throughput_tok_s:7.1f} | "
                f"avg_lat={res.avg_latency_s:5.2f}s | avg_out_toks={res.avg_output_tokens:.0f}"
            )
            if res.metrics_summary:
                line += f" | {res.metrics_summary}"
            if res.failed:
                line += f" | FAILED={res.failed} ({res.errors[0]})"
            print(line)
    return sweep_results

"""Concurrent OpenAI-compatible load probe for vLLM benchmarking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import statistics
import time
from typing import Iterable
import uuid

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


@dataclass
class StreamResult:
    """TTFT and per-token ITL statistics for a single streaming completion."""

    ttft_ms: float
    itls_ms: list[float]
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    itl_max_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ok: bool = True
    error: str | None = None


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


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Return the nearest-rank quantile ``q`` in ``[0, 1]`` from a sorted list."""
    if not sorted_vals:
        return 0.0
    idx = min(int(q * (len(sorted_vals) - 1)), len(sorted_vals) - 1)
    return sorted_vals[idx]


def send_streaming_completion(
    client: OpenAI,
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 64,
    temperature: float = 0.0,
    ignore_eos: bool = True,
) -> StreamResult:
    """Stream one completion request and measure TTFT and per-token ITL."""
    t0 = time.perf_counter()
    extra_body = {"ignore_eos": True} if ignore_eos else None
    tok_times: list[float] = []
    prompt_toks = 0
    completion_toks = 0
    try:
        stream = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=extra_body,
        )
        for chunk in stream:
            if chunk.usage:
                prompt_toks = chunk.usage.prompt_tokens
                completion_toks = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].text:
                tok_times.append(time.perf_counter())

        if not tok_times:
            return StreamResult(
                ttft_ms=0.0,
                itls_ms=[],
                itl_p50_ms=0.0,
                itl_p95_ms=0.0,
                itl_p99_ms=0.0,
                itl_max_ms=0.0,
                prompt_tokens=prompt_toks,
                completion_tokens=completion_toks,
                ok=False,
                error="No streamed tokens received.",
            )

        ttft_ms = (tok_times[0] - t0) * 1000.0
        itls_ms = [(b - a) * 1000.0 for a, b in zip(tok_times, tok_times[1:])]
        sorted_itls = sorted(itls_ms)
        return StreamResult(
            ttft_ms=ttft_ms,
            itls_ms=itls_ms,
            itl_p50_ms=statistics.median(sorted_itls) if sorted_itls else 0.0,
            itl_p95_ms=_percentile(sorted_itls, 0.95),
            itl_p99_ms=_percentile(sorted_itls, 0.99),
            itl_max_ms=sorted_itls[-1] if sorted_itls else 0.0,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks or len(tok_times),
            ok=True,
        )
    except BadRequestError as exc:
        return StreamResult(
            ttft_ms=0.0,
            itls_ms=[],
            itl_p50_ms=0.0,
            itl_p95_ms=0.0,
            itl_p99_ms=0.0,
            itl_max_ms=0.0,
            ok=False,
            error=f"BadRequestError (likely exceeds --max-model-len): {exc}",
        )
    except (APIConnectionError, APIError) as exc:
        return StreamResult(
            ttft_ms=0.0,
            itls_ms=[],
            itl_p50_ms=0.0,
            itl_p95_ms=0.0,
            itl_p99_ms=0.0,
            itl_max_ms=0.0,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_interference_probe(
    n_victims: int = 16,
    n_bullies: int = 4,
    bully_words: int = 6000,
    victim_max_tokens: int = 160,
    bully_max_tokens: int = 16,
    delay_s: float = 0.6,
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
) -> tuple[list[list[tuple[float, float]]], list[float], dict[str, float]]:
    """Collide long prefill bullies into active decode victims to measure ITL spikes."""
    client = make_client(base_url=base_url)
    t_start = time.perf_counter()

    def _victim(_: int) -> list[tuple[float, float]]:
        prompt = f"[v={uuid.uuid4().hex}] Write a detailed essay on GPU memory hierarchy:"
        stream = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=victim_max_tokens,
            temperature=0.0,
            stream=True,
            extra_body={"ignore_eos": True},
        )
        times: list[float] = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].text:
                times.append(time.perf_counter())
        return [(b - t_start, (b - a) * 1000.0) for a, b in zip(times, times[1:])]

    def _bully(_: int) -> float:
        time.sleep(delay_s)
        t0 = time.perf_counter()
        prompt = f"[b={uuid.uuid4().hex}] " + ("inference " * bully_words) + "Summary:"
        stream = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=bully_max_tokens,
            temperature=0.0,
            stream=True,
            extra_body={"ignore_eos": True},
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].text:
                return (time.perf_counter() - t0) * 1000.0
        return -1.0

    with ThreadPoolExecutor(max_workers=n_victims + n_bullies) as executor:
        victim_futs = [executor.submit(_victim, i) for i in range(n_victims)]
        bully_futs = [executor.submit(_bully, i) for i in range(n_bullies)]
        victim_traces = [f.result() for f in victim_futs]
        bully_ttfts = [f.result() for f in bully_futs]

    sorted_itls = sorted(itl for trace in victim_traces for _, itl in trace)
    valid_ttfts = [t for t in bully_ttfts if t >= 0.0]
    summary = {
        "victim_itl_p50_ms": statistics.median(sorted_itls) if sorted_itls else 0.0,
        "victim_itl_p95_ms": _percentile(sorted_itls, 0.95),
        "victim_itl_p99_ms": _percentile(sorted_itls, 0.99),
        "victim_itl_max_ms": sorted_itls[-1] if sorted_itls else 0.0,
        "bully_ttft_avg_ms": statistics.mean(valid_ttfts) if valid_ttfts else 0.0,
    }
    return victim_traces, bully_ttfts, summary

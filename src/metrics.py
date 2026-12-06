"""Prometheus /metrics scraper and threaded sampler for vLLM."""

from __future__ import annotations

import re
import threading
import time
from typing import Any

import requests

METRICS_URL = "http://localhost:8000/metrics"

METRIC_PATTERNS: dict[str, str] = {
    "kv_cache": r"^vllm:kv_cache_usage_perc(?:\{.*?\})?\s+([0-9.eE+-]+)",
    "running": r"^vllm:num_requests_running(?:\{.*?\})?\s+([0-9.eE+-]+)",
    "waiting": r"^vllm:num_requests_waiting(?:\{.*?\})?\s+([0-9.eE+-]+)",
    "preemptions": r"^vllm:num_preemptions_total(?:\{.*?\})?\s+([0-9.eE+-]+)",
    "prefix_cache_queries": r"^vllm:prefix_cache_queries_total(?:\{.*?\})?\s+([0-9.eE+-]+)",
    "prefix_cache_hits": r"^vllm:prefix_cache_hits_total(?:\{.*?\})?\s+([0-9.eE+-]+)",
}


def read_metrics(url: str = METRICS_URL, timeout: float = 2.0) -> dict[str, float]:
    """Fetch and parse key vLLM Prometheus gauges/counters from ``/metrics``.

    Tracks:
    - ``vllm:kv_cache_usage_perc`` (returned as fraction in ``[0.0, 1.0]``)
    - ``vllm:num_requests_running``
    - ``vllm:num_requests_waiting``
    - ``vllm:num_preemptions_total``
    - ``vllm:prefix_cache_queries_total``
    - ``vllm:prefix_cache_hits_total``
    """
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    text = resp.text
    snap: dict[str, float] = {}
    for name, pattern in METRIC_PATTERNS.items():
        match = re.search(pattern, text, re.M)
        snap[name] = float(match.group(1)) if match else 0.0
    return snap


def read_prefix_cache_stats(
    url: str = METRICS_URL,
    timeout: float = 2.0,
) -> dict[str, float]:
    """Fetch cumulative prefix-cache queries, hits, and hit rate from ``/metrics``."""
    snap = read_metrics(url=url, timeout=timeout)
    queries = snap["prefix_cache_queries"]
    hits = snap["prefix_cache_hits"]
    return {
        "queries": queries,
        "hits": hits,
        "hit_rate": hits / queries if queries > 0 else 0.0,
    }


class MetricsMonitor:
    """Background thread that periodically scrapes vLLM Prometheus metrics."""

    def __init__(self, interval: float = 0.25, url: str = METRICS_URL) -> None:
        self.interval = interval
        self.url = url
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop.is_set():
            try:
                sample = read_metrics(self.url)
                sample["t"] = round(time.perf_counter() - t0, 2)
                self.samples.append(sample)
            except Exception:
                # Ignore transient scrape hiccups while the server is under heavy load
                pass
            time.sleep(self.interval)

    def start(self) -> None:
        """Reset recorded samples and start background polling."""
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, float]]:
        """Stop background polling and return collected samples."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.samples

    def __enter__(self) -> MetricsMonitor:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def summary_dict(self) -> dict[str, float]:
        """Compute peak usage and preemption delta across collected samples."""
        if not self.samples:
            return {
                "peak_kv": 0.0,
                "peak_running": 0.0,
                "peak_waiting": 0.0,
                "delta_preemptions": 0.0,
            }
        return {
            "peak_kv": max(s["kv_cache"] for s in self.samples),
            "peak_running": max(s["running"] for s in self.samples),
            "peak_waiting": max(s["waiting"] for s in self.samples),
            "delta_preemptions": self.samples[-1]["preemptions"] - self.samples[0]["preemptions"],
        }

    def summary(self) -> str:
        """Format a single-line summary of the most recent monitoring window."""
        if not self.samples:
            return "No samples collected."
        stats = self.summary_dict()
        return (
            f"peak_kv={stats['peak_kv']:.2%} | "
            f"peak_running={stats['peak_running']:.0f} | "
            f"peak_waiting={stats['peak_waiting']:.0f} | "
            f"delta_preemptions={stats['delta_preemptions']:.0f}"
        )

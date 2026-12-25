"""Inference latency, throughput, model size and memory footprint."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Callable, Sequence

from waste_detection.models import load_detector


@dataclass(frozen=True)
class LatencyStats:
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float

    @property
    def fps(self) -> float:
        return 0.0 if self.mean_ms == 0 else 1000.0 / self.mean_ms


@dataclass(frozen=True)
class EfficiencyResult:
    device: str
    latency: LatencyStats
    params_m: float
    gflops: float
    weights_mb: float
    peak_memory_mb: float | None


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (pos - lower)


def measure_latency(
    fn: Callable[[], object],
    warmup: int,
    runs: int,
    synchronize: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
) -> LatencyStats:
    """Time ``runs`` calls of ``fn`` after ``warmup`` untimed calls."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    for _ in range(warmup):
        fn()
    synchronize()

    timings_ms: list[float] = []
    for _ in range(runs):
        start = clock()
        fn()
        synchronize()
        timings_ms.append((clock() - start) * 1000)

    return LatencyStats(
        mean_ms=statistics.fmean(timings_ms),
        std_ms=statistics.pstdev(timings_ms),
        p50_ms=percentile(timings_ms, 50),
        p95_ms=percentile(timings_ms, 95),
    )


def count_parameters(module) -> int:
    return sum(p.numel() for p in module.parameters())


def benchmark_model(
    weights: Path,
    family: str,
    images: Sequence[Path],
    imgsz: int,
    device: str,
    warmup: int,
    runs: int,
) -> EfficiencyResult:
    """End-to-end (pre-process + forward + post-process) latency on real test images."""
    import cv2
    import torch
    from ultralytics.utils.torch_utils import get_flops

    if not images:
        raise ValueError("benchmark needs at least one image")

    model = load_detector(weights, family)
    frames = cycle([cv2.imread(str(p)) for p in images])
    use_cuda = device.startswith("cuda")
    target = 0 if use_cuda else "cpu"

    def infer() -> None:
        model.predict(next(frames), imgsz=imgsz, device=target, verbose=False)

    synchronize = torch.cuda.synchronize if use_cuda else (lambda: None)
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    latency = measure_latency(infer, warmup=warmup, runs=runs, synchronize=synchronize)
    peak_memory_mb = torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None

    return EfficiencyResult(
        device=device,
        latency=latency,
        params_m=count_parameters(model.model) / 1e6,
        gflops=float(get_flops(model.model, imgsz)),
        weights_mb=Path(weights).stat().st_size / 2**20,
        peak_memory_mb=peak_memory_mb,
    )

"""Test-set evaluation, latency/memory benchmarking, and qualitative prediction export."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch

from waste_detection.config import BenchmarkConfig, ExperimentConfig, ModelSpec
from waste_detection.models import best_weights_path, count_parameters_millions, load_detector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QualityMetrics:
    model: str
    family: str
    params_M: float
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float


@dataclass(frozen=True)
class SpeedMetrics:
    model: str
    device: str
    latency_ms: float
    fps: float
    peak_gpu_MB: float


def evaluate_model_quality(
    cfg: ExperimentConfig,
    spec: ModelSpec,
    *,
    weights: Path | None = None,
    device: str | None = None,
    split: str = "test",
) -> QualityMetrics:
    """Evaluate a trained model on ``split`` and return detection metrics."""
    runs_dir = cfg.paths.runs_dir.resolve()
    ckpt = weights or best_weights_path(runs_dir, spec)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found for {spec.name}: {ckpt}")

    eval_device = device if device is not None else cfg.training.device
    detector = load_detector(spec.family, ckpt)
    metrics = detector.val(
        data=str(cfg.paths.data_yaml.resolve()),
        split=split,
        imgsz=cfg.training.imgsz,
        device=eval_device,
        project=str(runs_dir),
        name=f"{spec.name}_{split}",
        exist_ok=True,
    )
    return QualityMetrics(
        model=spec.name,
        family=spec.family,
        params_M=round(count_parameters_millions(detector), 2),
        mAP50=round(float(metrics.box.map50), 4),
        mAP50_95=round(float(metrics.box.map), 4),
        precision=round(float(metrics.box.mp), 4),
        recall=round(float(metrics.box.mr), 4),
    )


def measure_inference_speed(
    detector: Any,
    image_paths: Sequence[str],
    bench: BenchmarkConfig,
    device_label: str,
) -> SpeedMetrics:
    """Measure end-to-end ``predict`` latency (ms), FPS, and peak GPU memory (MB)."""
    if not image_paths:
        raise ValueError("image_paths must not be empty")

    is_cuda = device_label == "cuda"
    ultralytics_device = "0" if is_cuda else "cpu"
    runs = bench.runs if is_cuda else bench.cpu_runs

    for i in range(bench.warmup):
        detector.predict(
            image_paths[i % len(image_paths)],
            imgsz=bench.imgsz,
            device=ultralytics_device,
            verbose=False,
        )

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    elapsed: list[float] = []
    for i in range(runs):
        t0 = time.perf_counter()
        detector.predict(
            image_paths[i % len(image_paths)],
            imgsz=bench.imgsz,
            device=ultralytics_device,
            verbose=False,
        )
        if is_cuda:
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - t0)

    mean_ms = 1000.0 * sum(elapsed) / len(elapsed)
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if is_cuda else float("nan")

    return SpeedMetrics(
        model="",
        device=device_label,
        latency_ms=round(mean_ms, 2),
        fps=round(fps, 2),
        peak_gpu_MB=round(peak_mb, 1) if is_cuda else float("nan"),
    )


def export_qualitative_predictions(
    cfg: ExperimentConfig,
    spec: ModelSpec,
    *,
    weights: Path | None = None,
    device: str | None = None,
) -> Path:
    """Save annotated prediction images for visual inspection."""
    runs_dir = cfg.paths.runs_dir.resolve()
    ckpt = weights or best_weights_path(runs_dir, spec)
    test_dir = cfg.paths.processed_dir / "images" / "test"
    images = [str(p) for p in sorted(test_dir.glob("*.jpg"))[: cfg.qualitative.num_images]]
    if not images:
        raise FileNotFoundError(f"No test images found in {test_dir}")

    out_dir = cfg.paths.reports_dir / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = load_detector(spec.family, ckpt)
    detector.predict(
        images,
        imgsz=cfg.training.imgsz,
        conf=cfg.qualitative.conf,
        device=device if device is not None else cfg.training.device,
        save=True,
        project=str(out_dir.resolve()),
        name=spec.name,
        exist_ok=True,
        verbose=False,
    )
    return out_dir / spec.name


def evaluate_all(
    cfg: ExperimentConfig,
    model_names: list[str] | None = None,
    *,
    device: str | None = None,
    skip_qualitative: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run quality evaluation and speed benchmarks for all selected models and save CSVs."""
    selected = cfg.training.select(model_names)
    test_dir = cfg.paths.processed_dir / "images" / "test"
    test_images = [str(p) for p in sorted(test_dir.glob("*.jpg"))[: cfg.benchmark.num_images]]

    quality_rows: list[dict[str, Any]] = []
    speed_rows: list[dict[str, Any]] = []

    for spec in selected:
        q = evaluate_model_quality(cfg, spec, device=device)
        quality_rows.append(asdict(q))

        ckpt = best_weights_path(cfg.paths.runs_dir.resolve(), spec)
        detector = load_detector(spec.family, ckpt)
        for dev in cfg.benchmark.devices:
            if dev == "cuda" and not torch.cuda.is_available():
                logger.warning("Skipping %s CUDA benchmark: no GPU available", spec.name)
                continue
            s = measure_inference_speed(detector, test_images, cfg.benchmark, dev)
            row = asdict(s)
            row["model"] = spec.name
            speed_rows.append(row)

        if not skip_qualitative:
            export_qualitative_predictions(cfg, spec, device=device)

    results_dir = cfg.paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    quality_df = pd.DataFrame(quality_rows)
    speed_df = pd.DataFrame(speed_rows)
    quality_df.to_csv(results_dir / "quality.csv", index=False)
    speed_df.to_csv(results_dir / "speed.csv", index=False)
    return quality_df, speed_df

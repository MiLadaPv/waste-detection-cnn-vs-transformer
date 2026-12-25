"""Pipeline stages. Each stage reads its inputs from disk so stages can be re-run independently."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from waste_detection.config import ExperimentConfig, ModelSpec
from waste_detection.data.prepare import prepare_taco
from waste_detection.evaluation.accuracy import evaluate_accuracy
from waste_detection.evaluation.efficiency import benchmark_model
from waste_detection.reporting.qualitative import prediction_grid
from waste_detection.reporting.report import build_report
from waste_detection.reporting.results_store import ResultsStore
from waste_detection.training import best_weights_path, train_model

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def evenly_spaced(items: Sequence[Path], count: int) -> list[Path]:
    """Pick ``count`` items spread across the sequence (deterministic, covers the whole split)."""
    if count >= len(items):
        return list(items)
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def split_images(cfg: ExperimentConfig, split: str) -> list[Path]:
    folder = cfg.paths.processed_dir / "images" / split
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def trained_weights(cfg: ExperimentConfig, spec: ModelSpec) -> Path:
    weights = best_weights_path(cfg.paths.runs_dir, spec.name)
    if not weights.exists():
        raise FileNotFoundError(f"No trained weights for {spec.name} at {weights}; run the 'train' stage first")
    return weights


def _require_dataset(cfg: ExperimentConfig) -> None:
    if not cfg.paths.data_yaml.exists():
        raise FileNotFoundError(f"{cfg.paths.data_yaml} not found; run the 'prepare' stage first")


def stage_prepare(cfg: ExperimentConfig, skip_download: bool = False) -> None:
    stats = prepare_taco(cfg, skip_download=skip_download)
    if stats.skipped_images:
        logger.warning("Skipped %d images missing on disk", len(stats.skipped_images))


def stage_train(cfg: ExperimentConfig, models: Sequence[ModelSpec]) -> None:
    _require_dataset(cfg)
    for spec in models:
        train_model(spec, cfg.paths.data_yaml, cfg.training, cfg.paths.runs_dir, cfg.seed)


def stage_evaluate(cfg: ExperimentConfig, models: Sequence[ModelSpec]) -> None:
    _require_dataset(cfg)
    store = ResultsStore(cfg.paths.results_dir)
    for spec in models:
        result = evaluate_accuracy(
            trained_weights(cfg, spec), spec.family, cfg.paths.data_yaml, cfg.training.imgsz, cfg.training.device
        )
        store.save_accuracy(spec.name, spec.family, result)
        logger.info("%s: mAP50=%.3f mAP50-95=%.3f", spec.name, result.map50, result.map50_95)


def stage_benchmark(cfg: ExperimentConfig, models: Sequence[ModelSpec], devices: Sequence[str]) -> None:
    _require_dataset(cfg)
    bench = cfg.benchmark
    images = evenly_spaced(split_images(cfg, "test"), bench.num_images)
    store = ResultsStore(cfg.paths.results_dir)
    for spec in models:
        for device in devices:
            runs = bench.runs if device.startswith("cuda") else bench.cpu_runs
            result = benchmark_model(
                trained_weights(cfg, spec), spec.family, images, bench.imgsz, device, bench.warmup, runs
            )
            store.save_efficiency(spec.name, spec.family, result)
            logger.info("%s on %s: %.1f ms (%.1f FPS)", spec.name, device, result.latency.mean_ms, result.latency.fps)


def stage_qualitative(cfg: ExperimentConfig, models: Sequence[ModelSpec]) -> Path:
    _require_dataset(cfg)
    images = evenly_spaced(split_images(cfg, "test"), cfg.qualitative.num_images)
    return prediction_grid(
        [(spec, trained_weights(cfg, spec)) for spec in models],
        images,
        cfg.paths.data_yaml,
        cfg.training.imgsz,
        cfg.qualitative.conf,
        cfg.training.device,
        cfg.paths.reports_dir / "qualitative_predictions.png",
    )


def stage_report(cfg: ExperimentConfig) -> None:
    build_report(ResultsStore(cfg.paths.results_dir), cfg.paths.reports_dir, cfg.benchmark.devices)

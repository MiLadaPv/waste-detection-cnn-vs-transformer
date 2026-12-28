"""Training runner for configured CNN and Transformer waste detectors."""

from __future__ import annotations

import logging
from pathlib import Path

from waste_detection.config import ExperimentConfig, ModelSpec
from waste_detection.models import (
    best_weights_path,
    last_weights_path,
    load_detector,
    training_complete_marker,
)

logger = logging.getLogger(__name__)


def train_model(
    cfg: ExperimentConfig,
    spec: ModelSpec,
    *,
    epochs: int | None = None,
    device: str | None = None,
    batch: int | None = None,
    force: bool = False,
) -> Path:
    """Train a single model on the prepared dataset and return the path to ``best.pt``.

    A finished run is reused unless ``force`` is set. An interrupted run is resumed
    from ``last.pt`` so a Colab disconnect does not restart the model from scratch.
    """
    data_yaml = cfg.paths.data_yaml.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run 'prepare' first.")

    runs_dir = cfg.paths.runs_dir.resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)

    best = best_weights_path(runs_dir, spec)
    marker = training_complete_marker(runs_dir, spec)
    last = last_weights_path(runs_dir, spec)
    if not force and marker.exists() and best.exists():
        logger.info("Skipping %s: training already finished (%s)", spec.name, best)
        return best

    train_epochs = epochs if epochs is not None else cfg.training.epochs
    train_device = device if device is not None else cfg.training.device
    train_batch = batch if batch is not None else spec.batch
    resume = (not force) and last.exists()

    logger.info(
        "Training %s (%s) | epochs=%d batch=%d imgsz=%d device=%s resume=%s",
        spec.name,
        spec.family,
        train_epochs,
        train_batch,
        cfg.training.imgsz,
        train_device,
        resume,
    )

    detector = load_detector(spec.family, last if resume else spec.weights)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": train_epochs,
        "imgsz": cfg.training.imgsz,
        "batch": train_batch,
        "patience": cfg.training.patience,
        "device": train_device,
        "workers": cfg.training.workers,
        "seed": cfg.seed,
        "project": str(runs_dir),
        "name": spec.name,
        "exist_ok": True,
    }
    if resume:
        train_kwargs["resume"] = True
    detector.train(**train_kwargs)

    if not best.exists():
        raise FileNotFoundError(f"Training finished but checkpoint is missing: {best}")
    marker.write_text("ok\n", encoding="utf-8")
    return best


def train_all(
    cfg: ExperimentConfig,
    model_names: list[str] | None = None,
    *,
    epochs: int | None = None,
    device: str | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Train all selected models and return a mapping ``model_name -> best.pt``."""
    selected = cfg.training.select(model_names)
    return {
        spec.name: train_model(cfg, spec, epochs=epochs, device=device, force=force)
        for spec in selected
    }

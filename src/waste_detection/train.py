"""Training runner for configured CNN and Transformer waste detectors."""

from __future__ import annotations

import logging
from pathlib import Path

from waste_detection.config import ExperimentConfig, ModelSpec
from waste_detection.models import best_weights_path, load_detector

logger = logging.getLogger(__name__)


def train_model(
    cfg: ExperimentConfig,
    spec: ModelSpec,
    *,
    epochs: int | None = None,
    device: str | None = None,
    batch: int | None = None,
) -> Path:
    """Train a single model on the prepared dataset and return the path to ``best.pt``."""
    data_yaml = cfg.paths.data_yaml.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run 'prepare' first.")

    runs_dir = cfg.paths.runs_dir.resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)

    train_epochs = epochs if epochs is not None else cfg.training.epochs
    train_device = device if device is not None else cfg.training.device
    train_batch = batch if batch is not None else spec.batch

    logger.info(
        "Training %s (%s) | epochs=%d batch=%d imgsz=%d device=%s",
        spec.name,
        spec.family,
        train_epochs,
        train_batch,
        cfg.training.imgsz,
        train_device,
    )

    detector = load_detector(spec.family, spec.weights)
    detector.train(
        data=str(data_yaml),
        epochs=train_epochs,
        imgsz=cfg.training.imgsz,
        batch=train_batch,
        patience=cfg.training.patience,
        device=train_device,
        workers=cfg.training.workers,
        seed=cfg.seed,
        project=str(runs_dir),
        name=spec.name,
        exist_ok=True,
    )
    return best_weights_path(runs_dir, spec)


def train_all(
    cfg: ExperimentConfig,
    model_names: list[str] | None = None,
    *,
    epochs: int | None = None,
    device: str | None = None,
) -> dict[str, Path]:
    """Train all selected models and return a mapping ``model_name -> best.pt``."""
    selected = cfg.training.select(model_names)
    return {
        spec.name: train_model(cfg, spec, epochs=epochs, device=device)
        for spec in selected
    }

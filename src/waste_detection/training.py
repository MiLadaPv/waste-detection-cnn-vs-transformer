"""Training of every configured detector under an identical budget."""

from __future__ import annotations

import logging
from pathlib import Path

from waste_detection.config import ModelSpec, TrainingConfig
from waste_detection.models import load_detector

logger = logging.getLogger(__name__)


def best_weights_path(runs_dir: Path, model_name: str) -> Path:
    return Path(runs_dir) / model_name / "weights" / "best.pt"


def train_model(
    spec: ModelSpec, data_yaml: Path, cfg: TrainingConfig, runs_dir: Path, seed: int
) -> Path:
    """Fine-tune one COCO-pretrained detector and return the path to its best checkpoint."""
    logger.info("Training %s (%s) for %d epochs", spec.name, spec.family, cfg.epochs)
    model = load_detector(spec.weights, spec.family)
    model.train(
        data=str(data_yaml),
        epochs=cfg.epochs,
        patience=cfg.patience,
        imgsz=cfg.imgsz,
        batch=spec.batch,
        device=cfg.device,
        workers=cfg.workers,
        seed=seed,
        # RT-DETR's deformable attention has no deterministic CUDA backward pass.
        deterministic=spec.family == "cnn",
        project=str(Path(runs_dir).resolve()),
        name=spec.name,
        exist_ok=True,
        plots=True,
    )
    weights = best_weights_path(runs_dir, spec.name)
    if not weights.exists():
        raise FileNotFoundError(f"Training finished but {weights} was not produced")
    return weights

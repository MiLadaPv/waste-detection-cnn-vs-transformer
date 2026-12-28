"""Model factory and inspection helpers for Ultralytics CNN and Transformer detectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import RTDETR, YOLO

from waste_detection.config import ModelSpec

_MODEL_CLASSES = {
    "cnn": YOLO,
    "transformer": RTDETR,
}


def load_detector(family: str, weights: str | Path) -> Any:
    """Instantiate an Ultralytics detector for ``family`` (``'cnn'`` or ``'transformer'``)."""
    if family not in _MODEL_CLASSES:
        raise ValueError(f"Unsupported model family '{family}', expected one of {tuple(_MODEL_CLASSES)}")
    return _MODEL_CLASSES[family](str(weights))


def count_parameters_millions(detector: Any) -> float:
    """Return total parameter count of the underlying PyTorch module in millions."""
    return sum(p.numel() for p in detector.model.parameters()) / 1e6


def best_weights_path(runs_dir: Path, spec: ModelSpec) -> Path:
    """Return the expected path to ``best.pt`` for a trained model."""
    return runs_dir / spec.name / "weights" / "best.pt"


def last_weights_path(runs_dir: Path, spec: ModelSpec) -> Path:
    """Return the expected path to ``last.pt`` used to resume interrupted training."""
    return runs_dir / spec.name / "weights" / "last.pt"


def training_complete_marker(runs_dir: Path, spec: ModelSpec) -> Path:
    """Return the marker written only after a training run finishes normally."""
    return runs_dir / spec.name / "TRAINING_COMPLETE"

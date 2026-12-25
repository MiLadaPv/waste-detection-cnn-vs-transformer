"""Detection accuracy on a held-out split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from waste_detection.models import load_detector


@dataclass(frozen=True)
class AccuracyResult:
    map50: float
    map50_95: float
    precision: float
    recall: float
    per_class_map50_95: Mapping[str, float]

    @property
    def f1(self) -> float:
        denom = self.precision + self.recall
        return 0.0 if denom == 0 else 2 * self.precision * self.recall / denom


def per_class_scores(
    class_indices: Sequence[int], scores: Sequence[float], names: Mapping[int, str]
) -> dict[str, float]:
    """Pair Ultralytics per-class scores with class names (classes absent from the split are skipped)."""
    return {names[int(i)]: float(s) for i, s in zip(class_indices, scores)}


def accuracy_from_metrics(metrics: Any) -> AccuracyResult:
    """Extract box metrics from an Ultralytics ``DetMetrics`` object."""
    box = metrics.box
    return AccuracyResult(
        map50=float(box.map50),
        map50_95=float(box.map),
        precision=float(box.mp),
        recall=float(box.mr),
        per_class_map50_95=per_class_scores(box.ap_class_index, box.maps[box.ap_class_index], metrics.names),
    )


def evaluate_accuracy(
    weights: Path, family: str, data_yaml: Path, imgsz: int, device: str, split: str = "test"
) -> AccuracyResult:
    model = load_detector(weights, family)
    metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, device=device, plots=False, verbose=False)
    return accuracy_from_metrics(metrics)

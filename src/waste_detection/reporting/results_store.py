"""JSON persistence of per-model results so each pipeline stage can run independently."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from waste_detection.evaluation.accuracy import AccuracyResult
from waste_detection.evaluation.efficiency import EfficiencyResult

ACCURACY_KEY = "accuracy"
EFFICIENCY_KEY = "efficiency"


class ResultsStore:
    """One JSON file per model: ``{"model": ..., "family": ..., "accuracy": {...}, "efficiency": {device: {...}}}``."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def _path(self, model_name: str) -> Path:
        return self.directory / f"{model_name}.json"

    def load(self, model_name: str) -> dict[str, Any]:
        path = self._path(model_name)
        if not path.exists():
            return {"model": model_name}
        return json.loads(path.read_text(encoding="utf-8"))

    def _save(self, record: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(record["model"]).write_text(json.dumps(record, indent=2), encoding="utf-8")

    def save_accuracy(self, model_name: str, family: str, result: AccuracyResult) -> None:
        record = self.load(model_name)
        record["family"] = family
        record[ACCURACY_KEY] = {**asdict(result), "f1": result.f1}
        self._save(record)

    def save_efficiency(self, model_name: str, family: str, result: EfficiencyResult) -> None:
        record = self.load(model_name)
        record["family"] = family
        payload = asdict(result)
        payload["latency"]["fps"] = result.latency.fps
        record.setdefault(EFFICIENCY_KEY, {})[result.device] = payload
        self._save(record)

    def load_all(self) -> list[dict[str, Any]]:
        if not self.directory.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.directory.glob("*.json"))]

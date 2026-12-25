"""Flatten stored results into comparison tables."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from waste_detection.reporting.results_store import ACCURACY_KEY, EFFICIENCY_KEY

SUMMARY_COLUMNS = [
    "model",
    "family",
    "mAP50",
    "mAP50-95",
    "precision",
    "recall",
    "F1",
    "params_M",
    "GFLOPs",
    "weights_MB",
]


def _efficiency_columns(efficiency: Mapping[str, Any]) -> dict[str, Any]:
    columns: dict[str, Any] = {}
    for device, result in sorted(efficiency.items()):
        latency = result["latency"]
        columns[f"latency_{device}_ms"] = latency["mean_ms"]
        columns[f"p95_{device}_ms"] = latency["p95_ms"]
        columns[f"FPS_{device}"] = latency["fps"]
        if result.get("peak_memory_mb") is not None:
            columns[f"peak_mem_{device}_MB"] = result["peak_memory_mb"]
    return columns


def _model_constants(efficiency: Mapping[str, Any]) -> dict[str, Any]:
    if not efficiency:
        return {}
    any_result = next(iter(efficiency.values()))
    return {
        "params_M": any_result["params_m"],
        "GFLOPs": any_result["gflops"],
        "weights_MB": any_result["weights_mb"],
    }


def summary_table(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per model with accuracy, size and per-device speed columns."""
    rows = []
    for record in records:
        accuracy = record.get(ACCURACY_KEY, {})
        efficiency = record.get(EFFICIENCY_KEY, {})
        rows.append(
            {
                "model": record["model"],
                "family": record.get("family"),
                "mAP50": accuracy.get("map50"),
                "mAP50-95": accuracy.get("map50_95"),
                "precision": accuracy.get("precision"),
                "recall": accuracy.get("recall"),
                "F1": accuracy.get("f1"),
                **_model_constants(efficiency),
                **_efficiency_columns(efficiency),
            }
        )
    table = pd.DataFrame(rows)
    ordered = [c for c in SUMMARY_COLUMNS if c in table.columns]
    rest = sorted(c for c in table.columns if c not in ordered)
    return table[ordered + rest]


def per_class_table(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Classes as rows, models as columns, values are mAP50-95."""
    data = {
        record["model"]: record[ACCURACY_KEY]["per_class_map50_95"]
        for record in records
        if ACCURACY_KEY in record
    }
    return pd.DataFrame(data)

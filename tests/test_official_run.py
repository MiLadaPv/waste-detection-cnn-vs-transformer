"""Checks that the published official-run artifacts match the report numbers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "reports" / "official_run"
RESULTS = ROOT / "reports" / "results"
MODELS = ("yolov8s", "yolov8m", "rtdetr-l")
EXPECTED_BATCH = {"yolov8s": 16, "yolov8m": 16, "rtdetr-l": 8}
EXPECTED_MAP50_95 = {"yolov8s": 0.2864, "yolov8m": 0.2891, "rtdetr-l": 0.3545}
EXPECTED_TRAIN_SECONDS = {"yolov8s": 1006.15, "yolov8m": 2238.20, "rtdetr-l": 4530.19}


def test_official_logs_have_sixty_epochs() -> None:
    for model in MODELS:
        log = pd.read_csv(OFFICIAL / "runs" / model / "results.csv")
        assert list(log["epoch"].astype(int)) == list(range(1, 61))
        assert round(float(log.iloc[-1]["time"]), 2) == EXPECTED_TRAIN_SECONDS[model]


def test_official_args_match_experiment_budget() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "taco.yaml").read_text(encoding="utf-8"))
    for model in MODELS:
        args = yaml.safe_load((OFFICIAL / "runs" / model / "args.yaml").read_text(encoding="utf-8"))
        assert args["seed"] == cfg["seed"] == 42
        assert args["imgsz"] == cfg["training"]["imgsz"] == 640
        assert args["epochs"] == cfg["training"]["epochs"] == 60
        assert args["patience"] == cfg["training"]["patience"] == 20
        assert args["batch"] == EXPECTED_BATCH[model]
        assert args["model"] == f"{model}.pt"


def test_published_test_metrics_match_quality_table() -> None:
    quality = pd.read_csv(RESULTS / "quality.csv")
    for model, expected in EXPECTED_MAP50_95.items():
        value = float(quality.loc[quality["model"] == model, "mAP50_95"].iloc[0])
        assert value == expected


def test_per_class_mean_matches_aggregate_map() -> None:
    quality = pd.read_csv(RESULTS / "quality.csv")
    per_class = pd.read_csv(RESULTS / "per_class.csv")
    assert int(per_class["objects"].sum()) == 521
    for model, column in (
        ("yolov8s", "yolov8s_map50_95"),
        ("yolov8m", "yolov8m_map50_95"),
        ("rtdetr-l", "rtdetr_l_map50_95"),
    ):
        mean_ap = float(per_class[column].mean())
        aggregate = float(quality.loc[quality["model"] == model, "mAP50_95"].iloc[0])
        assert abs(mean_ap - aggregate) < 5e-5


def test_official_run_hashes_match_copied_files() -> None:
    recorded = {}
    for line in (OFFICIAL / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        recorded[relative] = digest
    assert recorded
    for relative, digest in recorded.items():
        path = OFFICIAL / relative
        assert path.is_file(), relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest

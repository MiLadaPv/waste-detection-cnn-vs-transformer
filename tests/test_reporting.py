from __future__ import annotations

import pytest

from waste_detection.evaluation.accuracy import AccuracyResult
from waste_detection.evaluation.efficiency import EfficiencyResult, LatencyStats
from waste_detection.reporting.report import build_report
from waste_detection.reporting.results_store import ResultsStore
from waste_detection.reporting.tables import per_class_table, summary_table


def _efficiency(device: str, mean_ms: float, peak: float | None) -> EfficiencyResult:
    return EfficiencyResult(
        device=device,
        latency=LatencyStats(mean_ms=mean_ms, std_ms=1.0, p50_ms=mean_ms, p95_ms=mean_ms + 2),
        params_m=11.1,
        gflops=28.6,
        weights_mb=21.5,
        peak_memory_mb=peak,
    )


@pytest.fixture
def store(tmp_path):
    store = ResultsStore(tmp_path / "results")
    store.save_accuracy("yolov8s", "cnn", AccuracyResult(0.5, 0.3, 0.6, 0.4, {"Bottle": 0.4, "Can": 0.2}))
    store.save_efficiency("yolov8s", "cnn", _efficiency("cuda", 8.0, 512.0))
    store.save_efficiency("yolov8s", "cnn", _efficiency("cpu", 90.0, None))
    store.save_accuracy("rtdetr-l", "transformer", AccuracyResult(0.55, 0.33, 0.62, 0.45, {"Bottle": 0.45}))
    store.save_efficiency("rtdetr-l", "transformer", _efficiency("cuda", 15.0, 1400.0))
    return store


def test_store_merges_stages_into_one_record(store):
    record = store.load("yolov8s")

    assert record["family"] == "cnn"
    assert set(record["efficiency"]) == {"cuda", "cpu"}
    assert record["efficiency"]["cuda"]["latency"]["fps"] == pytest.approx(125.0)
    assert record["accuracy"]["f1"] == pytest.approx(0.48)


def test_load_unknown_model_returns_stub(tmp_path):
    assert ResultsStore(tmp_path).load("nope") == {"model": "nope"}


def test_summary_table(store):
    table = summary_table(store.load_all()).set_index("model")

    assert table.loc["yolov8s", "FPS_cuda"] == pytest.approx(125.0)
    assert table.loc["rtdetr-l", "mAP50-95"] == pytest.approx(0.33)
    assert list(table.columns[:2]) == ["family", "mAP50"]


def test_per_class_table_aligns_missing_classes(store):
    table = per_class_table(store.load_all())

    assert table.loc["Bottle", "rtdetr-l"] == pytest.approx(0.45)
    assert table["rtdetr-l"].isna().sum() == 1


def test_build_report_writes_tables_and_plots(store, tmp_path):
    reports_dir = tmp_path / "reports"

    artifacts = build_report(store, reports_dir, devices=("cuda", "cpu"))

    names = {p.name for p in artifacts.files}
    assert {"summary.csv", "summary.md", "per_class.csv", "accuracy_vs_latency_cuda.png", "per_class_map.png"} <= names
    assert all(p.exists() for p in artifacts.files)


def test_build_report_without_results(tmp_path):
    assert build_report(ResultsStore(tmp_path / "empty"), tmp_path / "r", ("cuda",)).files == []

"""Unit tests for comparison report and trade-off plot generation."""

from pathlib import Path

import pandas as pd

from waste_detection.report import build_comparison_table, generate_report


def test_generate_report_creates_summary_and_plots(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    results_dir.mkdir(parents=True)

    quality = pd.DataFrame(
        [
            {"model": "yolov8s", "family": "cnn", "params_M": 11.1, "mAP50": 0.41, "mAP50_95": 0.28, "precision": 0.55, "recall": 0.39},
            {"model": "rtdetr-l", "family": "transformer", "params_M": 32.0, "mAP50": 0.45, "mAP50_95": 0.31, "precision": 0.58, "recall": 0.43},
        ]
    )
    speed = pd.DataFrame(
        [
            {"model": "yolov8s", "device": "cuda", "latency_ms": 5.2, "fps": 192.3, "peak_gpu_MB": 420.0},
            {"model": "rtdetr-l", "device": "cuda", "latency_ms": 14.8, "fps": 67.6, "peak_gpu_MB": 980.0},
        ]
    )
    quality.to_csv(results_dir / "quality.csv", index=False)
    speed.to_csv(results_dir / "speed.csv", index=False)

    merged = build_comparison_table(quality, speed)
    assert len(merged) == 2
    assert set(merged["model"]) == {"yolov8s", "rtdetr-l"}

    summary_path = generate_report(results_dir, figures_dir=figures_dir)
    assert summary_path.exists()
    assert (results_dir / "comparison.csv").exists()
    assert (figures_dir / "map_vs_params.png").exists()
    assert (figures_dir / "map_vs_fps_cuda.png").exists()
    assert "yolov8s" in summary_path.read_text(encoding="utf-8")

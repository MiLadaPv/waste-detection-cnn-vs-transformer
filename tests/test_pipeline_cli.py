from __future__ import annotations

from pathlib import Path

import pytest

from waste_detection.cli import build_parser
from waste_detection.pipeline import evenly_spaced
from waste_detection.reporting.qualitative import label_path_for


def test_evenly_spaced_covers_sequence():
    items = [Path(str(i)) for i in range(10)]

    assert evenly_spaced(items, 5) == [Path(str(i)) for i in (0, 2, 4, 6, 8)]
    assert evenly_spaced(items, 50) == items


def test_label_path_for_image():
    image = Path("data/images/processed/images/test/batch_1_000001.jpg")

    assert label_path_for(image) == Path("data/images/processed/labels/test/batch_1_000001.txt")


def test_cli_parses_models_and_devices():
    args = build_parser().parse_args(["benchmark", "--models", "yolov8s", "rtdetr-l", "--devices", "cpu"])

    assert args.stage == "benchmark"
    assert args.models == ["yolov8s", "rtdetr-l"]
    assert args.devices == ["cpu"]


def test_cli_rejects_unknown_stage():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["deploy"])

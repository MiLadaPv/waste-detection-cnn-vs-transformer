from __future__ import annotations

import json

import pytest
import yaml
from PIL import Image

from waste_detection.data.coco import build_class_mapping
from waste_detection.data.yolo_export import export_yolo_dataset, flat_name


@pytest.fixture
def exported(tiny_coco, tmp_path):
    coco, image_root = tiny_coco
    mapping = build_class_mapping(
        coco["categories"], coco["annotations"], top_k=2, other_name="Other", merge_into_other=["Unlabeled litter"]
    )
    out_dir = tmp_path / "yolo"
    stats = export_yolo_dataset(
        coco, image_root, out_dir, mapping, splits={"train": [0, 1], "test": [2]}, max_image_side=100
    )
    return out_dir, stats


def test_flat_name():
    assert flat_name("batch_1/000006.jpg") == "batch_1_000006.jpg"


def test_layout_and_data_yaml(exported):
    out_dir, _ = exported
    data = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))

    assert data["names"] == {0: "Bottle", 1: "Can", 2: "Other"}
    assert (out_dir / "images" / "train" / "batch_1_000000.jpg").exists()
    assert (out_dir / "labels" / "test" / "batch_1_000002.txt").exists()


def test_images_are_resized(exported):
    out_dir, _ = exported
    with Image.open(out_dir / "images" / "train" / "batch_1_000000.jpg") as image:
        assert max(image.size) == 100


def test_labels_are_normalized_and_mapped(exported):
    out_dir, _ = exported
    lines = (out_dir / "labels" / "train" / "batch_1_000000.txt").read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2
    for line in lines:
        cls, *coords = line.split()
        assert cls == "0"
        assert all(0.0 <= float(v) <= 1.0 for v in coords)


def test_stats_and_manifest(exported):
    out_dir, stats = exported

    assert stats.images == {"train": 2, "test": 1}
    assert stats.boxes == {"train": 4, "test": 0}
    assert stats.dropped_boxes == 1
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["splits"]["test"] == ["batch_1/000002.jpg"]


def test_missing_source_image_is_skipped(tiny_coco, tmp_path):
    coco, image_root = tiny_coco
    (image_root / "batch_1" / "000001.jpg").unlink()
    mapping = build_class_mapping(coco["categories"], coco["annotations"], top_k=2, other_name="Other")

    stats = export_yolo_dataset(coco, image_root, tmp_path / "out", mapping, {"train": [0, 1]}, max_image_side=100)

    assert stats.skipped_images == ["batch_1/000001.jpg"]
    assert stats.images["train"] == 1

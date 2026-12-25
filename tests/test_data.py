"""Unit tests for COCO conversion, deterministic splitting, image alignment, and YOLO export."""

from pathlib import Path

import pytest
import yaml
from PIL import Image

from waste_detection.config import SplitRatios
from waste_detection.data.coco import build_class_mapping, coco_bbox_to_yolo
from waste_detection.data.images import load_aligned_image, resize_max_side
from waste_detection.data.split import split_items
from waste_detection.data.yolo_export import export_yolo_dataset, flat_name


def test_build_class_mapping_top_k_and_merge() -> None:
    categories = [
        {"id": 0, "name": "Clear plastic bottle", "supercategory": "Bottle"},
        {"id": 1, "name": "Glass bottle", "supercategory": "Bottle"},
        {"id": 2, "name": "Drink can", "supercategory": "Can"},
        {"id": 3, "name": "Unlabeled", "supercategory": "Unlabeled litter"},
        {"id": 4, "name": "Battery", "supercategory": "Battery"},
    ]
    annotations = [
        {"category_id": 0},
        {"category_id": 1},
        {"category_id": 1},
        {"category_id": 2},
        {"category_id": 2},
        {"category_id": 3},
        {"category_id": 3},
        {"category_id": 3},
        {"category_id": 3},
        {"category_id": 4},
    ]
    mapping = build_class_mapping(
        categories,
        annotations,
        top_k=2,
        other_name="Other",
        merge_into_other=("Unlabeled litter",),
    )
    assert mapping.names == ("Bottle", "Can", "Other")
    assert mapping.class_of(0) == 0
    assert mapping.class_of(1) == 0
    assert mapping.class_of(2) == 1
    assert mapping.class_of(3) == 2
    assert mapping.class_of(4) == 2


def test_coco_bbox_to_yolo_normal_clip_and_drop() -> None:
    box = coco_bbox_to_yolo([100.0, 50.0, 200.0, 100.0], image_width=1000, image_height=500)
    assert box == pytest.approx((0.2, 0.2, 0.2, 0.2))

    clipped = coco_bbox_to_yolo([-10.0, 450.0, 50.0, 100.0], image_width=100, image_height=500)
    assert clipped == pytest.approx((0.2, 0.95, 0.4, 0.1))

    assert coco_bbox_to_yolo([10.0, 10.0, 0.5, 20.0], image_width=100, image_height=100) is None
    assert coco_bbox_to_yolo([150.0, 10.0, 20.0, 20.0], image_width=100, image_height=100) is None


def test_split_items_deterministic_and_order_independent() -> None:
    ratios = SplitRatios(train=0.8, val=0.1, test=0.1)
    s1 = split_items(list(range(100)), ratios, seed=42)
    s2 = split_items(list(reversed(range(100))), ratios, seed=42)
    assert s1 == s2
    assert len(s1["train"]) == 80
    assert len(s1["val"]) == 10
    assert len(s1["test"]) == 10
    all_ids = set(s1["train"]) | set(s1["val"]) | set(s1["test"])
    assert all_ids == set(range(100))


def test_resize_max_side_and_aligned_image(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (400, 200), color=(120, 40, 200)).save(img_path)

    loaded = load_aligned_image(img_path, expected_size=(400, 200))
    assert loaded.size == (400, 200)

    resized, scale = resize_max_side(loaded, max_side=200)
    assert resized.size == (200, 100)
    assert scale == pytest.approx(0.5)

    unchanged, scale2 = resize_max_side(loaded, max_side=1280)
    assert unchanged.size == (400, 200)
    assert scale2 == 1.0


def test_export_yolo_dataset_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    (raw_dir / "batch_1").mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (200, 100), color=(i * 50, 100, 150)).save(raw_dir / "batch_1" / f"{i}.jpg")

    coco = {
        "images": [
            {"id": i, "width": 200, "height": 100, "file_name": f"batch_1/{i}.jpg"}
            for i in range(3)
        ],
        "categories": [{"id": 0, "name": "Bottle", "supercategory": "Bottle"}],
        "annotations": [
            {"id": 10, "image_id": 0, "category_id": 0, "bbox": [20.0, 10.0, 40.0, 20.0]},
            {"id": 11, "image_id": 1, "category_id": 0, "bbox": [0.0, 0.0, 0.2, 10.0]},
        ],
    }
    mapping = build_class_mapping(coco["categories"], coco["annotations"], top_k=1, other_name="Other")
    splits = {"train": [0], "val": [1], "test": [2]}

    out_dir = tmp_path / "processed"
    stats = export_yolo_dataset(coco, raw_dir, out_dir, mapping, splits, max_image_side=1280)

    assert stats.images == {"train": 1, "val": 1, "test": 1}
    assert stats.boxes == {"train": 1, "val": 0, "test": 0}
    assert stats.dropped_boxes == 1
    assert flat_name("batch_1/0.jpg") == "batch_1_0.jpg"

    data_yaml = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"] == {0: "Bottle", 1: "Other"}
    assert (out_dir / "images" / "train" / "batch_1_0.jpg").exists()
    label_text = (out_dir / "labels" / "train" / "batch_1_0.txt").read_text(encoding="utf-8").strip()
    assert label_text.startswith("0 0.200000 0.200000 0.200000 0.200000")

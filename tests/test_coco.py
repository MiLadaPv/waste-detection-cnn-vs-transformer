from __future__ import annotations

import pytest

from waste_detection.data.coco import build_class_mapping, coco_bbox_to_yolo, group_annotations_by_image


def test_mapping_groups_by_supercategory_and_merges_excluded(tiny_coco):
    coco, _ = tiny_coco
    mapping = build_class_mapping(
        coco["categories"], coco["annotations"], top_k=1, other_name="Other", merge_into_other=["Unlabeled litter"]
    )

    assert mapping.names == ("Bottle", "Other")
    assert mapping.class_of(0) == mapping.class_of(1) == 0
    assert mapping.class_of(2) == mapping.class_of(3) == 1


def test_mapping_is_deterministic_on_ties():
    categories = [{"id": 0, "name": "b", "supercategory": "B"}, {"id": 1, "name": "a", "supercategory": "A"}]
    annotations = [{"category_id": 0}, {"category_id": 1}]

    mapping = build_class_mapping(categories, annotations, top_k=1, other_name="Other")

    assert mapping.names == ("A", "Other")


def test_mapping_rejects_non_positive_top_k(tiny_coco):
    coco, _ = tiny_coco
    with pytest.raises(ValueError):
        build_class_mapping(coco["categories"], coco["annotations"], top_k=0, other_name="Other")


def test_bbox_conversion_normalizes_center_format():
    assert coco_bbox_to_yolo([10, 20, 40, 60], 100, 200) == pytest.approx((0.3, 0.25, 0.4, 0.3))


def test_bbox_is_clipped_to_image():
    xc, yc, w, h = coco_bbox_to_yolo([-10, -10, 30, 30], 100, 100)

    assert (xc, yc, w, h) == pytest.approx((0.1, 0.1, 0.2, 0.2))


def test_degenerate_bbox_is_dropped():
    assert coco_bbox_to_yolo([5, 5, 0.3, 10], 100, 100) is None
    assert coco_bbox_to_yolo([150, 150, 10, 10], 100, 100) is None


def test_group_annotations_by_image(tiny_coco):
    coco, _ = tiny_coco
    grouped = group_annotations_by_image(coco["annotations"])

    assert {k: len(v) for k, v in grouped.items()} == {0: 2, 1: 2, 2: 1}

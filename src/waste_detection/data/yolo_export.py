"""Export a COCO detection dataset into the Ultralytics YOLO directory layout."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from waste_detection.data.coco import ClassMapping, coco_bbox_to_yolo, group_annotations_by_image
from waste_detection.data.images import load_aligned_image, resize_max_side

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"


@dataclass
class ExportStats:
    images: dict[str, int] = field(default_factory=dict)
    boxes: dict[str, int] = field(default_factory=dict)
    skipped_images: list[str] = field(default_factory=list)
    dropped_boxes: int = 0


def flat_name(file_name: str) -> str:
    """``batch_1/000006.jpg`` -> ``batch_1_000006.jpg`` so all splits share one flat folder."""
    return Path(file_name).as_posix().replace("/", "_")


def yolo_label_lines(
    annotations: Sequence[Mapping[str, Any]],
    mapping: ClassMapping,
    image_width: int,
    image_height: int,
) -> tuple[list[str], int]:
    """Return YOLO label lines and the number of degenerate boxes that were dropped."""
    lines: list[str] = []
    dropped = 0
    for ann in annotations:
        box = coco_bbox_to_yolo(ann["bbox"], image_width, image_height)
        if box is None:
            dropped += 1
            continue
        cls = mapping.class_of(ann["category_id"])
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in box))
    return lines, dropped


def write_data_yaml(out_dir: Path, class_names: Sequence[str]) -> Path:
    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    path = out_dir / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def export_yolo_dataset(
    coco: Mapping[str, Any],
    image_root: Path,
    out_dir: Path,
    mapping: ClassMapping,
    splits: Mapping[str, Sequence[int]],
    max_image_side: int,
) -> ExportStats:
    """Write resized images, YOLO labels, ``data.yaml`` and a split manifest into ``out_dir``.

    Normalized YOLO coordinates are scale invariant, so labels are computed against the
    annotated image size and stay valid after resizing.
    """
    images_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_image = group_annotations_by_image(coco["annotations"])
    stats = ExportStats()
    manifest: dict[str, list[str]] = {}

    for split, image_ids in splits.items():
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        stats.images[split] = 0
        stats.boxes[split] = 0
        manifest[split] = []

        for image_id in image_ids:
            info = images_by_id[image_id]
            src = image_root / info["file_name"]
            if not src.exists():
                stats.skipped_images.append(info["file_name"])
                continue

            name = flat_name(info["file_name"])
            dst = img_dir / Path(name).with_suffix(".jpg").name
            if not dst.exists():
                image = load_aligned_image(src, (info["width"], info["height"]))
                image, _ = resize_max_side(image, max_image_side)
                image.save(dst, quality=95)

            lines, dropped = yolo_label_lines(
                anns_by_image.get(image_id, []), mapping, info["width"], info["height"]
            )
            (lbl_dir / dst.with_suffix(".txt").name).write_text("\n".join(lines), encoding="utf-8")

            stats.images[split] += 1
            stats.boxes[split] += len(lines)
            stats.dropped_boxes += dropped
            manifest[split].append(info["file_name"])

    write_data_yaml(out_dir, mapping.names)
    (out_dir / MANIFEST_FILENAME).write_text(
        json.dumps({"classes": list(mapping.names), "splits": manifest}, indent=2),
        encoding="utf-8",
    )
    logger.info("Export finished: images=%s boxes=%s", stats.images, stats.boxes)
    return stats

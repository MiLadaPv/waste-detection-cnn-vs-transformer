"""Helpers for COCO-style detection annotations."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

YoloBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class ClassMapping:
    """Maps original COCO category ids onto a compact list of training classes."""

    names: tuple[str, ...]
    category_to_class: Mapping[int, int]

    def class_of(self, category_id: int) -> int:
        return self.category_to_class[category_id]


def load_coco(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def build_class_mapping(
    categories: Sequence[Mapping[str, Any]],
    annotations: Iterable[Mapping[str, Any]],
    top_k: int,
    other_name: str,
    merge_into_other: Iterable[str] = (),
) -> ClassMapping:
    """Keep the ``top_k`` most frequent supercategories and merge the rest into ``other_name``.

    Ties are broken alphabetically so the mapping is deterministic.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    excluded = set(merge_into_other)
    supercategory = {c["id"]: c.get("supercategory") or c["name"] for c in categories}
    counts = Counter(supercategory[a["category_id"]] for a in annotations)

    ranked = sorted(
        (name for name in counts if name not in excluded),
        key=lambda name: (-counts[name], name),
    )
    kept = ranked[:top_k]
    names = tuple(kept) + (other_name,)
    other_index = len(kept)
    index_of = {name: i for i, name in enumerate(kept)}

    category_to_class = {
        cat_id: index_of.get(sup, other_index) for cat_id, sup in supercategory.items()
    }
    return ClassMapping(names=names, category_to_class=category_to_class)


def coco_bbox_to_yolo(
    bbox: Sequence[float], image_width: int, image_height: int, min_size_px: float = 1.0
) -> YoloBox | None:
    """Convert ``[x, y, w, h]`` in pixels to normalized ``(xc, yc, w, h)``.

    The box is clipped to the image; boxes smaller than ``min_size_px`` after clipping are dropped.
    """
    x, y, w, h = bbox
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(image_width), x + w), min(float(image_height), y + h)
    clipped_w, clipped_h = x2 - x1, y2 - y1
    if clipped_w < min_size_px or clipped_h < min_size_px:
        return None
    return (
        (x1 + clipped_w / 2) / image_width,
        (y1 + clipped_h / 2) / image_height,
        clipped_w / image_width,
        clipped_h / image_height,
    )


def group_annotations_by_image(
    annotations: Iterable[Mapping[str, Any]],
) -> dict[int, list[Mapping[str, Any]]]:
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for ann in annotations:
        grouped[ann["image_id"]].append(ann)
    return dict(grouped)

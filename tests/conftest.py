from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config_path() -> Path:
    return PROJECT_ROOT / "configs" / "taco.yaml"


@pytest.fixture
def tiny_coco(tmp_path: Path) -> tuple[dict, Path]:
    """Three images, four categories in three supercategories, COCO-style."""
    image_root = tmp_path / "raw"
    images = []
    for image_id, (w, h) in enumerate([(200, 100), (120, 160), (80, 80)]):
        file_name = f"batch_1/{image_id:06d}.jpg"
        path = image_root / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (w, h), color=(image_id * 40, 100, 150)).save(path)
        images.append({"id": image_id, "width": w, "height": h, "file_name": file_name})

    categories = [
        {"id": 0, "name": "Clear bottle", "supercategory": "Bottle"},
        {"id": 1, "name": "Glass bottle", "supercategory": "Bottle"},
        {"id": 2, "name": "Drink can", "supercategory": "Can"},
        {"id": 3, "name": "Unlabeled litter", "supercategory": "Unlabeled litter"},
    ]
    annotations = [
        {"id": 0, "image_id": 0, "category_id": 0, "bbox": [10, 10, 50, 40]},
        {"id": 1, "image_id": 0, "category_id": 1, "bbox": [100, 20, 60, 60]},
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 0, 30, 30]},
        {"id": 3, "image_id": 1, "category_id": 3, "bbox": [50, 50, 20, 20]},
        {"id": 4, "image_id": 2, "category_id": 3, "bbox": [70, 70, 0.2, 0.2]},
    ]
    return {"images": images, "categories": categories, "annotations": annotations}, image_root

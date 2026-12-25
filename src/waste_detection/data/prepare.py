"""End-to-end dataset preparation: download TACO and export it as a YOLO dataset."""

from __future__ import annotations

import logging
from pathlib import Path

from waste_detection.config import ExperimentConfig
from waste_detection.data.coco import build_class_mapping, load_coco
from waste_detection.data.split import split_items
from waste_detection.data.taco import download_annotations, download_images
from waste_detection.data.yolo_export import ExportStats, export_yolo_dataset

logger = logging.getLogger(__name__)


def prepare_taco(cfg: ExperimentConfig, skip_download: bool = False) -> ExportStats:
    ds, paths = cfg.dataset, cfg.paths
    raw_dir = Path(paths.raw_dir)

    annotations_path = download_annotations(ds.annotations_url, raw_dir)
    coco = load_coco(annotations_path)

    if not skip_download:
        failed = download_images(coco["images"], raw_dir, ds.download_workers)
        if failed:
            logger.warning("%d images could not be downloaded and will be skipped", len(failed))

    mapping = build_class_mapping(
        coco["categories"],
        coco["annotations"],
        top_k=ds.top_k_classes,
        other_name=ds.other_class_name,
        merge_into_other=ds.merge_into_other,
    )
    logger.info("Classes: %s", list(mapping.names))

    splits = split_items([img["id"] for img in coco["images"]], ds.split, cfg.seed)
    return export_yolo_dataset(
        coco,
        image_root=raw_dir,
        out_dir=Path(paths.processed_dir),
        mapping=mapping,
        splits=splits,
        max_image_side=ds.max_image_side,
    )

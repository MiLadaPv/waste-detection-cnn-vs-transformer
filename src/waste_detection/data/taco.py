"""Download of the TACO dataset (annotations from GitHub, images from the TACO image server)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

logger = logging.getLogger(__name__)

ANNOTATIONS_FILENAME = "annotations.json"
_TIMEOUT_S = 60
_RETRIES = 3


def download_file(url: str, dest: Path, session: requests.Session | None = None) -> Path:
    """Download ``url`` to ``dest`` atomically, skipping files that already exist."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    http = session or requests
    last_error: Exception | None = None
    for _ in range(_RETRIES):
        try:
            response = http.get(url, timeout=_TIMEOUT_S)
            response.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(response.content)
            tmp.replace(dest)
            return dest
        except requests.RequestException as exc:
            last_error = exc
    raise RuntimeError(f"Failed to download {url}") from last_error


def download_annotations(url: str, raw_dir: Path) -> Path:
    return download_file(url, raw_dir / ANNOTATIONS_FILENAME)


def image_url(image: Mapping[str, Any]) -> str:
    return image["flickr_url"]


def download_images(images: Iterable[Mapping[str, Any]], raw_dir: Path, workers: int) -> list[str]:
    """Download all images in parallel. Returns file names that failed to download."""
    images = list(images)
    failed: list[str] = []
    with requests.Session() as session, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_file, image_url(img), raw_dir / img["file_name"], session): img
            for img in images
        }
        for done, future in enumerate(as_completed(futures), start=1):
            image = futures[future]
            try:
                future.result()
            except RuntimeError as exc:
                logger.warning("%s", exc)
                failed.append(image["file_name"])
            if done % 100 == 0 or done == len(images):
                logger.info("Downloaded %d/%d images", done, len(images))
    return failed

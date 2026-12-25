from __future__ import annotations

import pytest
from PIL import Image

from waste_detection.data.images import load_aligned_image, resize_max_side

EXIF_ORIENTATION_TAG = 0x0112
ROTATE_90_CW = 6


def _save_with_orientation(path, size, orientation):
    image = Image.new("RGB", size)
    exif = image.getexif()
    exif[EXIF_ORIENTATION_TAG] = orientation
    image.save(path, exif=exif)


def test_exif_rotated_image_matches_transposed_annotation(tmp_path):
    path = tmp_path / "rotated.jpg"
    _save_with_orientation(path, (40, 20), ROTATE_90_CW)

    assert load_aligned_image(path, (20, 40)).size == (20, 40)


def test_raw_orientation_used_when_annotation_matches_raw(tmp_path):
    path = tmp_path / "rotated.jpg"
    _save_with_orientation(path, (40, 20), ROTATE_90_CW)

    assert load_aligned_image(path, (40, 20)).size == (40, 20)


def test_size_mismatch_raises(tmp_path):
    path = tmp_path / "plain.jpg"
    Image.new("RGB", (30, 30)).save(path)

    with pytest.raises(ValueError):
        load_aligned_image(path, (10, 10))


def test_resize_keeps_aspect_ratio():
    resized, scale = resize_max_side(Image.new("RGB", (2000, 1000)), 1000)

    assert resized.size == (1000, 500)
    assert scale == pytest.approx(0.5)


def test_small_image_is_not_upscaled():
    image = Image.new("RGB", (100, 50))
    resized, scale = resize_max_side(image, 1000)

    assert resized is image and scale == 1.0

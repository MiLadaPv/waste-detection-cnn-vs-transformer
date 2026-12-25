"""Image loading that keeps pixels aligned with their annotations."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def load_aligned_image(path: str | Path, expected_size: tuple[int, int]) -> Image.Image:
    """Open an image in the orientation that matches the annotated ``(width, height)``.

    TACO photos come from phones and may carry an EXIF rotation flag. Annotations refer to one
    specific orientation, so we pick whichever of the raw / EXIF-transposed images matches it.
    """
    with Image.open(path) as raw:
        raw.load()
    candidates = (ImageOps.exif_transpose(raw), raw)
    for image in candidates:
        if image.size == tuple(expected_size):
            return image.convert("RGB")
    raise ValueError(
        f"{path}: size {raw.size} does not match annotated size {tuple(expected_size)}"
    )


def resize_max_side(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    """Downscale so the longest side is at most ``max_side``. Returns the image and scale factor."""
    longest = max(image.size)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS), scale

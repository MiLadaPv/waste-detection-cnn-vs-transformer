"""Deterministic train/val/test splitting."""

from __future__ import annotations

import random
from typing import Hashable, Sequence, TypeVar

from waste_detection.config import SplitRatios

T = TypeVar("T", bound=Hashable)

SPLIT_NAMES = ("train", "val", "test")


def split_items(items: Sequence[T], ratios: SplitRatios, seed: int) -> dict[str, list[T]]:
    """Shuffle ``items`` with ``seed`` and cut them into train/val/test by ``ratios``.

    Items are sorted before shuffling so the result does not depend on input order.
    """
    ordered = sorted(items)
    random.Random(seed).shuffle(ordered)

    n_total = len(ordered)
    n_train = round(n_total * ratios.train)
    n_val = round(n_total * ratios.val)
    n_val = min(n_val, n_total - n_train)

    return {
        "train": ordered[:n_train],
        "val": ordered[n_train : n_train + n_val],
        "test": ordered[n_train + n_val :],
    }

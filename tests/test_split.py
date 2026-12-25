from __future__ import annotations

from waste_detection.config import SplitRatios
from waste_detection.data.split import split_items

RATIOS = SplitRatios(train=0.8, val=0.1, test=0.1)


def test_split_sizes_and_disjointness():
    splits = split_items(list(range(100)), RATIOS, seed=0)

    assert [len(splits[s]) for s in ("train", "val", "test")] == [80, 10, 10]
    assert set().union(*splits.values()) == set(range(100))
    assert not set(splits["train"]) & set(splits["test"])


def test_split_is_reproducible_and_order_independent():
    a = split_items(list(range(50)), RATIOS, seed=42)
    b = split_items(list(reversed(range(50))), RATIOS, seed=42)

    assert a == b


def test_different_seed_changes_split():
    assert split_items(list(range(50)), RATIOS, seed=1) != split_items(list(range(50)), RATIOS, seed=2)


def test_tiny_input_does_not_overflow():
    splits = split_items([1, 2], SplitRatios(train=0.5, val=0.5, test=0.0), seed=0)

    assert sum(len(v) for v in splits.values()) == 2

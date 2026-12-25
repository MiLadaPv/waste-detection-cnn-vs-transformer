"""Unit tests for typed experiment configuration."""

from pathlib import Path

import pytest

from waste_detection.config import ModelSpec, SplitRatios, load_config


def test_load_taco_config() -> None:
    cfg = load_config(Path("configs/taco.yaml"))
    assert cfg.seed == 42
    assert cfg.dataset.name == "taco"
    assert cfg.dataset.top_k_classes == 9
    assert [m.name for m in cfg.training.models] == ["yolov8s", "yolov8m", "rtdetr-l"]
    assert cfg.paths.data_yaml == Path("data/processed/taco/data.yaml")


@pytest.mark.parametrize("path", sorted(Path("configs").glob("*.yaml")), ids=lambda p: p.name)
def test_all_configs_load(path: Path) -> None:
    cfg = load_config(path)
    families = {m.family for m in cfg.training.models}
    assert families == {"cnn", "transformer"}


def test_split_ratios_validation() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitRatios(train=0.5, val=0.3, test=0.1)
    with pytest.raises(ValueError, match="non-negative"):
        SplitRatios(train=1.1, val=-0.1, test=0.0)


def test_model_spec_and_selection() -> None:
    with pytest.raises(ValueError, match="Unknown model family"):
        ModelSpec(name="bad", weights="bad.pt", family="rnn", batch=8)

    cfg = load_config(Path("configs/taco.yaml"))
    subset = cfg.training.select(["yolov8s", "rtdetr-l"])
    assert [m.name for m in subset] == ["yolov8s", "rtdetr-l"]

    with pytest.raises(ValueError, match="Unknown models"):
        cfg.training.select(["nonexistent"])

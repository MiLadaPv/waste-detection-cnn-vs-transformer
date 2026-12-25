"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

MODEL_FAMILIES = ("cnn", "transformer")


@dataclass(frozen=True)
class SplitRatios:
    train: float
    val: float
    test: float

    def __post_init__(self) -> None:
        ratios = (self.train, self.val, self.test)
        if any(r < 0 for r in ratios):
            raise ValueError(f"Split ratios must be non-negative, got {ratios}")
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios):.4f}")


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    processed_dir: Path
    runs_dir: Path
    reports_dir: Path

    @property
    def data_yaml(self) -> Path:
        return self.processed_dir / "data.yaml"

    @property
    def results_dir(self) -> Path:
        return self.reports_dir / "results"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    annotations_url: str
    top_k_classes: int
    other_class_name: str
    merge_into_other: tuple[str, ...]
    max_image_side: int
    download_workers: int
    split: SplitRatios


@dataclass(frozen=True)
class ModelSpec:
    name: str
    weights: str
    family: str
    batch: int

    def __post_init__(self) -> None:
        if self.family not in MODEL_FAMILIES:
            raise ValueError(f"Unknown model family '{self.family}', expected one of {MODEL_FAMILIES}")


@dataclass(frozen=True)
class TrainingConfig:
    imgsz: int
    epochs: int
    patience: int
    device: str
    workers: int
    models: tuple[ModelSpec, ...]

    def select(self, names: list[str] | None) -> tuple[ModelSpec, ...]:
        if not names:
            return self.models
        known = {m.name: m for m in self.models}
        missing = [n for n in names if n not in known]
        if missing:
            raise ValueError(f"Unknown models {missing}; configured: {list(known)}")
        return tuple(known[n] for n in names)


@dataclass(frozen=True)
class BenchmarkConfig:
    imgsz: int
    warmup: int
    runs: int
    cpu_runs: int
    devices: tuple[str, ...]
    num_images: int


@dataclass(frozen=True)
class QualitativeConfig:
    num_images: int
    conf: float


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    paths: PathsConfig
    dataset: DatasetConfig
    training: TrainingConfig
    benchmark: BenchmarkConfig
    qualitative: QualitativeConfig


def _paths(raw: Mapping[str, Any]) -> PathsConfig:
    return PathsConfig(**{key: Path(value) for key, value in raw.items()})


def _dataset(raw: Mapping[str, Any]) -> DatasetConfig:
    return DatasetConfig(
        name=raw["name"],
        annotations_url=raw["annotations_url"],
        top_k_classes=int(raw["top_k_classes"]),
        other_class_name=raw["other_class_name"],
        merge_into_other=tuple(raw.get("merge_into_other", ())),
        max_image_side=int(raw["max_image_side"]),
        download_workers=int(raw["download_workers"]),
        split=SplitRatios(**raw["split"]),
    )


def _training(raw: Mapping[str, Any]) -> TrainingConfig:
    return TrainingConfig(
        imgsz=int(raw["imgsz"]),
        epochs=int(raw["epochs"]),
        patience=int(raw["patience"]),
        device=str(raw["device"]),
        workers=int(raw["workers"]),
        models=tuple(ModelSpec(**m) for m in raw["models"]),
    )


def _benchmark(raw: Mapping[str, Any]) -> BenchmarkConfig:
    return BenchmarkConfig(
        imgsz=int(raw["imgsz"]),
        warmup=int(raw["warmup"]),
        runs=int(raw["runs"]),
        cpu_runs=int(raw["cpu_runs"]),
        devices=tuple(raw["devices"]),
        num_images=int(raw["num_images"]),
    )


def config_from_dict(raw: Mapping[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        seed=int(raw["seed"]),
        paths=_paths(raw["paths"]),
        dataset=_dataset(raw["dataset"]),
        training=_training(raw["training"]),
        benchmark=_benchmark(raw["benchmark"]),
        qualitative=QualitativeConfig(**raw["qualitative"]),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh))

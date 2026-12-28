"""Training reuse and resume decisions, without launching Ultralytics."""

from __future__ import annotations

from pathlib import Path

from waste_detection.config import load_config
from waste_detection.models import best_weights_path, last_weights_path, training_complete_marker
from waste_detection.train import train_model


class _FakeDetector:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def train(self, **kwargs) -> None:
        self.calls.append(kwargs)
        run_dir = Path(kwargs["project"]) / kwargs["name"] / "weights"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "best.pt").write_bytes(b"best")
        (run_dir / "last.pt").write_bytes(b"last")


def _cfg(tmp_path: Path):
    cfg = load_config(Path("configs/taco.yaml"))
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "data.yaml").write_text("path: .\n", encoding="utf-8")
    object.__setattr__(cfg.paths, "processed_dir", processed)
    object.__setattr__(cfg.paths, "runs_dir", tmp_path / "runs")
    return cfg


def test_finished_training_is_reused(tmp_path: Path, monkeypatch) -> None:
    cfg = _cfg(tmp_path)
    spec = cfg.training.models[0]
    best = best_weights_path(cfg.paths.runs_dir, spec)
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    training_complete_marker(cfg.paths.runs_dir, spec).write_text("ok\n", encoding="utf-8")

    def _fail(*_args, **_kwargs):
        raise AssertionError("finished training must not start again")

    monkeypatch.setattr("waste_detection.train.load_detector", _fail)
    assert train_model(cfg, spec) == best


def test_interrupted_training_resumes_from_last_checkpoint(tmp_path: Path, monkeypatch) -> None:
    cfg = _cfg(tmp_path)
    spec = cfg.training.models[0]
    last = last_weights_path(cfg.paths.runs_dir, spec)
    last.parent.mkdir(parents=True)
    last.write_bytes(b"last")
    fake = _FakeDetector()
    loaded: list[str] = []

    def _load(family: str, weights):
        loaded.append(str(weights))
        return fake

    monkeypatch.setattr("waste_detection.train.load_detector", _load)
    best = train_model(cfg, spec, device="cpu")

    assert loaded == [str(last)]
    assert fake.calls[0]["resume"] is True
    assert best.exists()
    assert training_complete_marker(cfg.paths.runs_dir, spec).exists()
